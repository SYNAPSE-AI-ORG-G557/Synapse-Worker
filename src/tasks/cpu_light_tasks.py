# FILE: src/tasks/cpu_light_tasks.py
import asyncio
import uuid
import re
import json
from typing import Optional, List, Dict, Any

from src.worker import app, ResilientTask
from src.schemas.job import JobCreate, JobStateEnum
from src.schemas.websocket import WSClarificationRequest
from src.db.session_manager import get_db_session
from src.core.redis_client import get_redis_context
from src.services.real.db_service import RealDatabaseService
from src.services.real.redis_service import RealRedisService
from src.services.main_service import ml_service_context
from src.worker import app as celery_app
import structlog

log = structlog.get_logger(__name__)

# ==============================================================================
#  Async Core Logic Functions
# ==============================================================================

async def async_route_input_task(job_id: str, user_id: str, job_in_dict: dict, conversation_id: str, is_personalization_enabled: bool):
    job_uuid = uuid.UUID(job_id)
    job_in = JobCreate.model_validate(job_in_dict)
    
    async with get_redis_context() as redis_client, get_db_session() as session:
        db_service = RealDatabaseService(session)
        redis_service = RealRedisService(redis_client)
        
        log.info("Routing input...", job_id=job_id, user_id=user_id)
        await db_service.update_job_status(job_uuid, JobStateEnum.PROCESSING)
        await redis_service.publish_job_update(job_uuid, {"status": JobStateEnum.PROCESSING.value, "user_id": user_id})

    if is_personalization_enabled:
        log.info("Personalization is enabled. Routing to Compression task.", job_id=job_id)
        celery_app.send_task('compress_text_task', kwargs={
            'job_id': job_id, 'user_id': user_id, 'conversation_id': conversation_id, 'text': job_in.input_data
        })
    else:
        log.info("Personalization is disabled. Routing directly to LLM.", job_id=job_id)
        celery_app.send_task('direct_llm_task', kwargs={
            'job_id': job_id, 'user_id': user_id, 'conversation_id': conversation_id, 'user_query': job_in.input_data
        })

async def async_direct_llm_task(job_id: str, user_id: str, conversation_id: str, user_query: str):
    """
    Handles the non-personalized path. Bypasses RAG and directly calls the synthesis task.
    """
    log.info("Direct LLM Path: Bypassing RAG and calling synthesis.", job_id=job_id)
    celery_app.send_task('synthesize_info_task', kwargs={
        'job_id': job_id,
        'user_id': user_id,
        'conversation_id': conversation_id,
        'user_query': user_query,
        'detected_intents': [],
        'context': [], # No RAG context
        'was_info_stored': False,
        'is_clarification_request': False,
        'conflicting_data': None
    })

def _decompose_query(text: str) -> List[str]:
    pattern = r'([.!?])'
    sentences = re.split(pattern, text)
    sentences = ["".join(i) for i in zip(sentences[0::2], sentences[1::2])]
    final_queries = []
    conjunction_pattern = r'\s+(?:and then|and also|and|then|also|after that)\s+'
    for sentence in sentences:
        sub_queries = re.split(conjunction_pattern, sentence, flags=re.IGNORECASE)
        final_queries.extend([q.strip() for q in sub_queries if q.strip()])
    return final_queries if final_queries else [text]

def _detect_conflicts(query: str, context: List[str]) -> Optional[str]:
    """
    Analyzes retrieved context to find obvious conflicts.
    Returns a string describing the conflict if found, otherwise None.
    """
    if "lead engineer" in query.lower():
        names_found = set()
        patterns = [
            re.compile(r"lead engineer for Project Phoenix is ([A-Z][a-z]+)"),
            re.compile(r"([A-Z][a-z]+) is now the lead engineer for Project Phoenix")
        ]
        
        for doc in context:
            for pattern in patterns:
                match = pattern.search(doc)
                if match:
                    names_found.add(match.group(1))

        if len(names_found) > 1:
            sorted_names = sorted(list(names_found))
            return f"Conflicting lead engineer names found: {', '.join(sorted_names)}."
            
    return None

async def _verify_retrievable_context(query: str, user_id: str) -> List[str]:
    """
    Performs a high-precision, low-cost check for context even if the intent seems conversational.
    Returns a list of relevant memory contents if found, otherwise an empty list.
    """
    log.info("Performing a targeted memory verification.", query=query[:50])
    async with ml_service_context() as ml_service, get_db_session() as session:
        query_vector = await ml_service.generate_embedding(query)
        retrieved_memories = await ml_service.query_memories(
            session=session,
            user_id=user_id,
            query_embedding=query_vector,
            top_k=3,
        )
        return [mem.content for mem in retrieved_memories if mem] if retrieved_memories else []

# ✅ ADDED: The missing async_determine_intent_task function
async def async_determine_intent_task(job_id: str, user_id: str, conversation_id: str, compressed_text: str, original_text: str):
    log.info("Triage: Analyzing query complexity.", job_id=job_id)
    COMPLEXITY_THRESHOLD_WORDS = 30
    word_count = len(original_text.split())

    if word_count > COMPLEXITY_THRESHOLD_WORDS:
        log.info(f"Query is complex ({word_count} words). Routing to LLM Planner.", job_id=job_id)
        celery_app.send_task('generate_llm_plan_task', kwargs={ 'job_id': job_id, 'user_id': user_id, 'conversation_id': conversation_id, 'user_query': original_text })
    else:
        log.info(f"Query is simple ({word_count} words). Routing to Decomposition.", job_id=job_id)
        celery_app.send_task('execute_decomposition_plan_task', kwargs={ 'job_id': job_id, 'user_id': user_id, 'conversation_id': conversation_id, 'user_query': original_text })

async def async_execute_decomposition_plan_task(job_id: str, user_id: str, conversation_id: str, user_query: str):
    log.info("Fast Path: Decomposing and executing simple plan.", job_id=job_id)
    sub_queries = _decompose_query(user_query)
    
    async with ml_service_context() as ml_service:
        execution_plan = []
        for part in sub_queries:
            nlu_result = await ml_service.determine_intent_and_entities(part)
            execution_plan.append({ "query_part": part, "intent": nlu_result['labels'][0] })

    retrieval_queries = [step['query_part'] for step in execution_plan if step['intent'] == 'retrieve_info']
    storage_texts = [step['query_part'] for step in execution_plan if step['intent'] == 'store_info']
    rag_context = []
    was_info_stored = False

    # NEW LOGIC: Smart fallback for conversational queries
    if not retrieval_queries and not storage_texts:
        log.info("Classifier returned a non-retrieval intent. Checking memory for a close match.", job_id=job_id)
        retrieved_context_on_fallback = await _verify_retrievable_context(user_query, user_id)
        if retrieved_context_on_fallback:
            log.info("Memory verification successful! Overriding intent to 'retrieve_info'.", job_id=job_id)
            rag_context = retrieved_context_on_fallback
            execution_plan[0]['intent'] = 'retrieve_info'
            retrieval_queries.append(user_query)
    
    async with ml_service_context() as ml_service, get_db_session() as session:
        if storage_texts:
            log.info("Fast Path: Storing info.", job_id=job_id, count=len(storage_texts))
            was_info_stored = True
            for text in storage_texts:
                embedding = await ml_service.generate_embedding(text)
                await ml_service.add_memory(session=session, user_id=user_id, conversation_id=conversation_id, content=text, embedding=embedding)
        
        if retrieval_queries:
            log.info("Fast Path: Retrieving info.", job_id=job_id, count=len(retrieval_queries))
            combined_query = "\n".join(retrieval_queries)
            query_vector = await ml_service.generate_embedding(combined_query)
            retrieved_memories = await ml_service.query_memories(session=session, user_id=user_id, query_embedding=query_vector, top_k=5)
            rag_context.extend([mem.content for mem in retrieved_memories if mem] if retrieved_memories else [])

    conflict_summary = _detect_conflicts(user_query, rag_context)

    log.info("Fast Path: All context gathered. Chaining to synthesis.", job_id=job_id)
    celery_app.send_task('synthesize_info_task', kwargs={
        'job_id': job_id, 'user_id': user_id, 'conversation_id': conversation_id,
        'user_query': user_query, 'detected_intents': [step['intent'] for step in execution_plan],
        'context': rag_context, 'was_info_stored': was_info_stored,
        'conflicting_data': conflict_summary
    })

async def async_resume_with_clarification_task(job_id: str, user_id: str, user_response: str):
    log.info("DETECTIVE LOG: Worker successfully received and started resume_with_clarification_task.", job_id=job_id)
    
    log.info("Resuming workflow with clarification.", job_id=job_id, user_response=user_response)
    
    if "no" in user_response.lower():
        log.warn("User chose not to proceed with plan.", job_id=job_id)
        await async_finalize_job_task(job_id, user_id, "00000000-0000-0000-0000-000000000000", "Okay, cancelling the rest of the plan.")
        return

    async with get_redis_context() as redis_client:
        redis_service = RealRedisService(redis_client)
        job_state = await redis_service.get_job_state(uuid.UUID(job_id))
        
        pending_plan = job_state.get('pending_plan') if job_state else None
        conversation_id = job_state.get('conversation_id') if job_state else None

        if not conversation_id:
            log.error("Could not find conversation_id in job state. Cannot proceed.", job_id=job_id)
            await async_finalize_job_task(job_id, user_id, "00000000-0000-0000-0000-000000000000", "I'm sorry, a critical error occurred and I lost the context of our conversation.")
            return

    if pending_plan:
        remaining_text = " and ".join([step['query'] for step in pending_plan])
        log.info("Proceeding with remaining plan.", job_id=job_id, remaining_text=remaining_text)
        celery_app.send_task('determine_intent_task', kwargs={
            'job_id': job_id, 'user_id': user_id, 
            'conversation_id': conversation_id,
            'compressed_text': remaining_text, 'original_text': remaining_text
        })
    else:
        log.warn("No pending plan found. Resuming with standard logic.", job_id=job_id)
        async with get_redis_context() as redis_client, get_db_session() as session:
            db_service = RealDatabaseService(session)
            redis_service = RealRedisService(redis_client)
            job_uuid = uuid.UUID(job_id)
            clarification_request = await redis_service.get_clarification_request(job_uuid)
            if not clarification_request: return
            await db_service.update_job_status(job_uuid, JobStateEnum.PROCESSING)
            original_query = clarification_request.query_text
        celery_app.send_task('synthesize_info_task', kwargs={
            'job_id': job_id, 'user_id': user_id, 
            'conversation_id': conversation_id,
            'user_query': original_query, 'detected_intents': [],
            'context': [f"Regarding the previous question, the user clarified: '{user_response}'"],
            'was_info_stored': False, 'is_clarification_request': True, 
            'conflicting_data': None
        })

async def async_finalize_job_task(job_id_str: str, user_id_str: str, conversation_id_str: str, final_response: str, follow_up_prompt: Optional[str] = None):
    job_id = uuid.UUID(job_id_str)
    user_id = uuid.UUID(user_id_str)
    
    try:
        conversation_id = uuid.UUID(conversation_id_str)
    except (ValueError, TypeError):
        log.warn("Invalid conversation_id in finalize_job_task. Cannot save message.", conversation_id=conversation_id_str)
        conversation_id = None

    async with get_redis_context() as redis_client, get_db_session() as session:
        db_service = RealDatabaseService(session)
        redis_service = RealRedisService(redis_client)
        
        if follow_up_prompt:
            clarification_request = WSClarificationRequest(job_id=job_id, query_text=follow_up_prompt, options=["Yes, proceed.", "No, stop here."])
            update_payload = {
                "status": JobStateEnum.AWAITING_CLARIFICATION.value,
                "initial_response": final_response,
                "clarification_request": clarification_request.model_dump(mode='json'),
                "user_id": user_id_str
            }
            await db_service.update_job_status(job_id, JobStateEnum.AWAITING_CLARIFICATION, result=update_payload)
            await redis_service.store_clarification_request(str(job_id), clarification_request)
            await redis_service.publish_job_update(job_id, update_payload)
            log.info("First step complete. Pausing for confirmation.", job_id=job_id_str)
        else:
            result_payload = {"response": final_response, "follow_up_prompt": None}
            if conversation_id:
                await db_service.add_chat_message(user_id=user_id, conversation_id=conversation_id, role="assistant", content=final_response, job_id=job_id)
                await redis_service.add_message_to_history(conversation_id=str(conversation_id), message={"role": "assistant", "content": final_response})
            
            await db_service.update_job_status(job_id, JobStateEnum.COMPLETED, result=result_payload)
            await redis_service.publish_job_update(job_id, {"status": JobStateEnum.COMPLETED.value, "result": result_payload, "user_id": user_id_str})
            log.info("Job complete and response saved.", job_id=job_id_str)

# ==============================================================================
#  Celery Task Definitions
# ==============================================================================
@app.task(name="determine_intent_task", base=ResilientTask)
def determine_intent_task(job_id: str, user_id: str, conversation_id: str, compressed_text: str, original_text: str):
    log.info("DETECTIVE LOG: determine_intent_task wrapper received.", job_id=job_id)
    asyncio.get_event_loop().run_until_complete(
        async_determine_intent_task(job_id, user_id, conversation_id, compressed_text, original_text)
    )

@app.task(name="route_input_task", base=ResilientTask)
def route_input_task(job_id: str, user_id: str, job_in_dict: dict, conversation_id: str, is_personalization_enabled: bool):
    log.info("DETECTIVE LOG: route_input_task wrapper received.", job_id=job_id)
    asyncio.get_event_loop().run_until_complete(
        async_route_input_task(job_id, user_id, job_in_dict, conversation_id, is_personalization_enabled)
    )

@app.task(name="execute_decomposition_plan_task", base=ResilientTask)
def execute_decomposition_plan_task(**kwargs):
    log.info("DETECTIVE LOG: execute_decomposition_plan_task wrapper received.", kwargs=kwargs)
    asyncio.get_event_loop().run_until_complete(
        async_execute_decomposition_plan_task(**kwargs)
    )

@app.task(name="resume_with_clarification_task", base=ResilientTask)
def resume_with_clarification_task(job_id: str, user_id: str, user_response: str):
    log.info("DETECTIVE LOG: resume_with_clarification_task wrapper received.", job_id=job_id)
    asyncio.get_event_loop().run_until_complete(
        async_resume_with_clarification_task(job_id, user_id, user_response)
    )

@app.task(name="direct_llm_task", base=ResilientTask)
def direct_llm_task(**kwargs):
    log.info("DETECTIVE LOG: direct_llm_task wrapper received.", kwargs=kwargs)
    asyncio.get_event_loop().run_until_complete(
        async_direct_llm_task(**kwargs)
    )