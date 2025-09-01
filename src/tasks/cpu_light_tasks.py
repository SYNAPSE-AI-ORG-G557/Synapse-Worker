import asyncio
import uuid
from src.worker import app
from src.services.main_service import get_ml_service
from src.schemas.job import JobCreate, JobStateEnum
from src.schemas.websocket import WSClarificationRequest
from src.services.factory import db_service_provider, redis_service_provider
from src.worker import app, ResilientTask
# 🔹 UPDATED: Specific exceptions for services used in these tasks
from redis.exceptions import ConnectionError as RedisConnectionError, TimeoutError as RedisTimeoutError
from sqlalchemy.exc import OperationalError


# 🔹 UPDATED: Retries for DB and Redis operations
@app.task(
    name="route_input_task",
    base=ResilientTask,
    autoretry_for=(OperationalError, RedisConnectionError, RedisTimeoutError),
    retry_kwargs={'max_retries': 3},
    retry_backoff=True
)
def route_input_task(job_id: str, user_id: str, job_in_dict: dict, conversation_id: str):
    # ... function body ...
    """First task: updates status, notifies user, routes job."""
    async def _run():
        job_uuid = uuid.UUID(job_id)
        job_in = JobCreate.model_validate(job_in_dict)
        from src.tasks.cpu_heavy_tasks import compress_text_task
        async with db_service_provider() as db_service, redis_service_provider() as redis_service:
            print(f"[{job_id}][{user_id}] Routing input...")
            await db_service.update_job_status(job_uuid, JobStateEnum.PROCESSING)
            await redis_service.publish_job_update(
                job_uuid, 
                {"status": JobStateEnum.PROCESSING.value, "user_id": user_id}
            )
            if job_in.input_type == "text":
                print(f"[{job_id}][{user_id}] -> Chaining to Compression task.")
                # Pass conversation_id to the next task
                compress_text_task.s(job_id, user_id, conversation_id, job_in.input_data).apply_async(queue='cpu_heavy')
# ...
    asyncio.run(_run())


# 🔹 UPDATED: This task is CPU-bound (local NLU model) and needs no network retry logic.
@app.task(name="determine_intent_task",base=ResilientTask)
# Add conversation_id to the signature
def determine_intent_task(job_id: str, user_id: str, conversation_id: str, compressed_text: str, original_text: str):
    """NLU and routing task that handles multi-label intents."""
    async def _run():
        from src.tasks.cpu_heavy_tasks import find_memory_task, save_memory_task
        from src.tasks.gpu_heavy_tasks import synthesize_info_task
        ml_service = get_ml_service()
        print(f"[{job_id}][{user_id}] Determining intent for: '{compressed_text[:50]}...'")
        nlu_result = await ml_service.determine_intent_and_entities(compressed_text)
        intent_set = set(nlu_result['labels'])
        detected_intents_list = list(intent_set) # Convert set to list for Celery

        print(f"[{job_id}][{user_id}] Detected Intents: {intent_set} with top score {nlu_result['scores']:.2f}")

        if "store_info" in intent_set:
            # Pass conversation_id for consistency
            save_memory_task.s(job_id, user_id, conversation_id, original_text).apply_async(queue='cpu_heavy')
        elif "retrieve_info" in intent_set:
            # Pass both conversation_id and the detected intents
            find_memory_task.s(job_id, user_id, conversation_id, compressed_text, original_text, detected_intents_list).apply_async(queue='cpu_heavy')
        else:
            # Pass conversation_id and the detected intents
            synthesize_info_task.s(job_id, user_id, conversation_id, original_text, detected_intents_list, context=[]).apply_async(queue='cpu_heavy')
    asyncio.run(_run())

# 🔹 UPDATED: Retries for DB and Redis operations
@app.task(
    name="evaluate_synthesis_task",
    base=ResilientTask,
    autoretry_for=(OperationalError, RedisConnectionError, RedisTimeoutError),
    retry_kwargs={'max_retries': 3},
    retry_backoff=True
)
def evaluate_synthesis_task(job_id: str, user_id: str, llm_response: str, user_query: str):
    """
    Analyzes the LLM's response to decide if clarification is needed.
    """
    async def _run():
        from src.worker import app as celery_app
        print(f"[{job_id}][{user_id}] Evaluating LLM response for clarity...")

        # --- CORRECTED AMBIGUITY LOGIC ---
        is_ambiguous = False
        if "?" in llm_response:
            # A simple heuristic: if the response has a '?' but doesn't contain the
            # core words of the original question, it's likely asking for clarification
            # rather than just being conversational.
            query_words = set(user_query.lower().replace("?", "").split())
            response_words = set(llm_response.lower().split())
            if not query_words.issubset(response_words):
                is_ambiguous = True
        # --- END OF CORRECTION ---

        if not is_ambiguous:
            print(f"[{job_id}][{user_id}] Response is clear. Finalizing job.")
            celery_app.send_task('finalize_job_task', args=[job_id, user_id, llm_response], queue='cpu_light')
            return

        print(f"[{job_id}][{user_id}] Response is ambiguous. Pausing workflow for clarification.")
        async with db_service_provider() as db_service, redis_service_provider() as redis_service:
            job_uuid = uuid.UUID(job_id)
            await db_service.update_job_status(job_uuid, JobStateEnum.AWAITING_CLARIFICATION)

            clarification_request = WSClarificationRequest(
                job_id=job_uuid,
                query_text=llm_response,
                options=["Yes, that's what I meant.", "No, something else."]
            )
            await redis_service.store_clarification_request(job_uuid, clarification_request)

            await redis_service.publish_job_update(
                job_uuid,
                {
                    "status": JobStateEnum.AWAITING_CLARIFICATION.value,
                    "clarification_request": clarification_request.model_dump(mode='json'),
                    "user_id": user_id
                }
            )
        print(f"[{job_id}][{user_id}] Workflow paused. Awaiting user response.")

    asyncio.run(_run())
# 🔹 UPDATED: Retries for DB and Redis operations
@app.task(
    name="resume_with_clarification_task",
    base=ResilientTask,
    autoretry_for=(OperationalError, RedisConnectionError, RedisTimeoutError),
    retry_kwargs={'max_retries': 3},
    retry_backoff=True
)
def resume_with_clarification_task(job_id: str, user_id: str, user_response: str):
    """Resumes a paused workflow after receiving clarification from the user."""
    async def _run():
        from src.tasks.gpu_heavy_tasks import synthesize_info_task
        print(f"[{job_id}][{user_id}] Resuming workflow with user response: '{user_response}'")
        async with db_service_provider() as db_service, redis_service_provider() as redis_service:
            job_uuid = uuid.UUID(job_id)
            clarification_request = await redis_service.get_clarification_request(job_uuid)
            if not clarification_request:
                print(f"Warning: No pending clarification found for job {job_id}. Cannot resume.")
                return
            await db_service.update_job_status(job_uuid, JobStateEnum.PROCESSING)
            original_query = clarification_request.query_text
            clarified_context = [f"Regarding the previous question '{original_query}', the user clarified: '{user_response}'"]
            print(f"[{job_id}][{user_id}] Re-running synthesis with new context.")
            synthesize_info_task.s(
                job_id,
                user_id,
                original_query,
                context=clarified_context
            ).apply_async(queue='cpu_heavy')
    asyncio.run(_run())


# 🔹 UPDATED: Retries for DB and Redis operations
@app.task(
    name="finalize_job_task",
    base=ResilientTask,
    autoretry_for=(OperationalError, RedisConnectionError, RedisTimeoutError),
    retry_kwargs={'max_retries': 3},
    retry_backoff=True
)
def finalize_job_task(job_id: str, user_id: str, final_response: str):
    """Final task: updates DB with completed status and result."""
    async def _run():
        job_uuid = uuid.UUID(job_id)
        async with db_service_provider() as db_service, redis_service_provider() as redis_service:
            print(f"[{job_id}] Finalizing job...")
            await db_service.update_job_status(
                job_uuid,
                JobStateEnum.COMPLETED,
                result={"response": final_response}
            )
            await redis_service.publish_job_update(
                job_uuid,
                {
                    "status": JobStateEnum.COMPLETED.value, 
                    "result": final_response,
                    "user_id": user_id
                }
            )
            print(f"[{job_id}][{user_id}] -> Job complete.")
    asyncio.run(_run())