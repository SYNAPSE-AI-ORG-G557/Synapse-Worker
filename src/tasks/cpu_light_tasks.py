# FILE: src/tasks/cpu_light_tasks.py

import asyncio
import uuid
from src.worker import app, ResilientTask
from src.schemas.job import JobCreate, JobStateEnum
from src.schemas.websocket import WSClarificationRequest
from redis.exceptions import ConnectionError as RedisConnectionError, TimeoutError as RedisTimeoutError
from sqlalchemy.exc import OperationalError

from src.db.session_manager import get_db_session
from src.core.redis_client import get_redis_context
from src.services.real.db_service import RealDatabaseService
from src.services.real.redis_service import RealRedisService
from src.services.main_service import ml_service_context

# NOTE: Cross-task imports are now done inside the functions to prevent circular dependencies.

# ==============================================================================
#  Async Core Logic Functions
# ==============================================================================

async def async_route_input_task(job_id: str, user_id: str, job_in_dict: dict, conversation_id: str):
    job_uuid = uuid.UUID(job_id)
    job_in = JobCreate.model_validate(job_in_dict)
    
    # Import inside the function
    from src.tasks.cpu_heavy_tasks import async_compress_text_task

    async with get_redis_context() as redis_client, get_db_session() as session:
        db_service = RealDatabaseService(session)
        redis_service = RealRedisService(redis_client)
        
        print(f"[{job_id}][{user_id}] Routing input...")
        await db_service.update_job_status(job_uuid, JobStateEnum.PROCESSING)
        await redis_service.publish_job_update(job_uuid, {"status": JobStateEnum.PROCESSING.value, "user_id": user_id})

    if job_in.input_type == "text":
        print(f"[{job_id}][{user_id}] -> Chaining to Compression task.")
        await async_compress_text_task(job_id, user_id, conversation_id, job_in.input_data)

async def async_determine_intent_task(job_id: str, user_id: str, conversation_id: str, compressed_text: str, original_text: str):
    # Imports inside the function
    from src.tasks.cpu_heavy_tasks import async_find_memory_task, async_save_memory_task
    from src.tasks.gpu_heavy_tasks import async_synthesize_info_task
    
    async with ml_service_context() as ml_service:
        print(f"[{job_id}][{user_id}] Determining intent for: '{compressed_text[:50]}...'")
        nlu_result = await ml_service.determine_intent_and_entities(compressed_text)
        intent_set = set(nlu_result['labels'])
        detected_intents_list = list(intent_set)

        print(f"[{job_id}][{user_id}] Detected Intents: {intent_set}")

        if "store_info" in intent_set:
            await async_save_memory_task(job_id, user_id, conversation_id, original_text)
        elif "retrieve_info" in intent_set:
            await async_find_memory_task(job_id, user_id, conversation_id, compressed_text, original_text, detected_intents_list)
        else:
            await async_synthesize_info_task(job_id, user_id, conversation_id, original_text, detected_intents_list, context=[])

async def async_evaluate_synthesis_task(job_id: str, user_id: str, conversation_id: str, llm_response: str, user_query: str):
    print(f"[{job_id}][{user_id}] Evaluating LLM response for clarity...")
    
    is_ambiguous = False
    if "?" in llm_response:
        query_words = set(user_query.lower().replace("?", "").split())
        response_words = set(llm_response.lower().split())
        if not query_words.issubset(response_words):
            is_ambiguous = True

    if not is_ambiguous:
        print(f"[{job_id}][{user_id}] Response is clear. Finalizing job.")
        await async_finalize_job_task(job_id, user_id, conversation_id, llm_response)
        return

    print(f"[{job_id}][{user_id}] Response is ambiguous. Pausing workflow for clarification.")
    async with get_redis_context() as redis_client, get_db_session() as session:
        db_service = RealDatabaseService(session)
        redis_service = RealRedisService(redis_client)
        job_uuid = uuid.UUID(job_id)
        await db_service.update_job_status(job_uuid, JobStateEnum.AWAITING_CLARIFICATION)

        clarification_request = WSClarificationRequest(job_id=job_uuid, query_text=llm_response, options=["Yes, that's what I meant.", "No, something else."])
        await redis_service.store_clarification_request(str(job_uuid), clarification_request)

        await redis_service.publish_job_update(
            job_uuid,
            {"status": JobStateEnum.AWAITING_CLARIFICATION.value, "clarification_request": clarification_request.model_dump(mode='json'), "user_id": user_id}
        )
        
    print(f"[{job_id}][{user_id}] Workflow paused. Awaiting user response.")

async def async_resume_with_clarification_task(job_id: str, user_id: str, user_response: str):
    # Import inside the function
    from src.tasks.gpu_heavy_tasks import async_synthesize_info_task
    
    print(f"[{job_id}][{user_id}] Resuming workflow with user response: '{user_response}'")
    original_query = ""
    async with get_redis_context() as redis_client, get_db_session() as session:
        db_service = RealDatabaseService(session)
        redis_service = RealRedisService(redis_client)
        
        job_uuid = uuid.UUID(job_id)
        clarification_request = await redis_service.get_clarification_request(job_uuid)
        if not clarification_request:
            print(f"Warning: No pending clarification found for job {job_id}. Cannot resume.")
            return

        await db_service.update_job_status(job_uuid, JobStateEnum.PROCESSING)
        original_query = clarification_request.query_text
    
    await async_synthesize_info_task(
        job_id=job_id, user_id=user_id, conversation_id="unknown_conversation",
        user_query=original_query, detected_intents=[],
        context=[f"Regarding '{original_query}', the user clarified: '{user_response}'"],
        is_clarification_request=True
    )

async def async_finalize_job_task(job_id_str: str, user_id_str: str, conversation_id_str: str, final_response: str):
    job_id = uuid.UUID(job_id_str)
    user_id = uuid.UUID(user_id_str)
    conversation_id = uuid.UUID(conversation_id_str)
    
    async with get_redis_context() as redis_client, get_db_session() as session:
        db_service = RealDatabaseService(session)
        redis_service = RealRedisService(redis_client)
        
        await db_service.add_chat_message(user_id=user_id, conversation_id=conversation_id, role="assistant", content=final_response, job_id=job_id)
        await redis_service.add_message_to_history(conversation_id=str(conversation_id), message={"role": "assistant", "content": final_response})
        await db_service.update_job_status(job_id, JobStateEnum.COMPLETED, result={"response": final_response})
        await redis_service.publish_job_update(job_id, {"status": JobStateEnum.COMPLETED.value, "result": final_response, "user_id": str(user_id)})
    
    print(f"[{job_id}][{user_id}] -> Job complete and response saved.")


# ==============================================================================
# Celery Task Definitions (Synchronous Wrappers for STARTING tasks)
# ==============================================================================

@app.task(name="route_input_task", base=ResilientTask)
def route_input_task(job_id: str, user_id: str, job_in_dict: dict, conversation_id: str):
    # ❌ BUG: asyncio.run() creates and destroys a new event loop every time.
    # asyncio.run(async_route_input_task(job_id, user_id, job_in_dict, conversation_id))

    # ✅ FIX: Use the worker's persistent event loop to avoid loop conflicts.
    asyncio.get_event_loop().run_until_complete(
        async_route_input_task(job_id, user_id, job_in_dict, conversation_id)
    )

@app.task(name="resume_with_clarification_task", base=ResilientTask)
def resume_with_clarification_task(job_id: str, user_id: str, user_response: str):
    # ✅ FIX: Apply the same fix here for consistency and safety.
    asyncio.get_event_loop().run_until_complete(
        async_resume_with_clarification_task(job_id, user_id, user_response)
    )