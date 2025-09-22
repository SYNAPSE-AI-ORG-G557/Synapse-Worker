# FILE: src/tasks/gpu_heavy_tasks.py
import asyncio
from typing import List, Optional
import uuid
from src.worker import app, ResilientTask
from src.services.main_service import ml_service_context
from src.services.real.prompt_builder_service import PromptBuilderService
from src.db.session_manager import get_db_session
from src.core.redis_client import get_redis_context
from src.worker import app as celery_app
from src.tasks.cpu_light_tasks import async_finalize_job_task
import structlog

log = structlog.get_logger(__name__)

# ==============================================================================
#  Async Core Logic Functions
# ==============================================================================

async def async_perform_ocr_task(job_id: str, user_id: str, conversation_id: str, image_data: str):
    log.info("Performing OCR.", job_id=job_id)
    async with ml_service_context() as ml_service:
        extracted_text = await ml_service.extract_text_from_image(image_data)
    celery_app.send_task('compress_text_task', kwargs={'job_id': job_id, 'user_id': user_id, 'conversation_id': conversation_id, 'text': extracted_text})

async def async_perform_stt_task(job_id: str, user_id: str, conversation_id: str, audio_data: str):
    log.info("Performing STT.", job_id=job_id)
    async with ml_service_context() as ml_service:
        transcribed_text = await ml_service.transcribe_audio(audio_data)
    celery_app.send_task('compress_text_task', kwargs={'job_id': job_id, 'user_id': user_id, 'conversation_id': conversation_id, 'text': transcribed_text})

async def async_synthesize_info_task(
    job_id: str, user_id: str, conversation_id: str,
    user_query: str, detected_intents: List[str],
    context: Optional[List[str]] = None,
    was_info_stored: bool = False,
    is_clarification_request: bool = False,
    conflicting_data: Optional[str] = None):
    # ... (programmatic conflict check at the top is the same) ...
    if conflicting_data and not is_clarification_request:
        log.warning("Conflict detected. Bypassing LLM and triggering AWAITING_CLARIFICATION.", 
                    job_id=job_id, conflict=conflicting_data)
        
        clarification_prompt = f"I have conflicting information. My records show: {conflicting_data} Which is correct?"
        initial_message = "I found a conflict in my memory and need your help."
        
        # This call will correctly set the job status to AWAITING_CLARIFICATION.
        await async_finalize_job_task(job_id, user_id, conversation_id, initial_message, follow_up_prompt=clarification_prompt)
        return # CRITICAL: Stop execution here.

    # --- If there's no programmatic conflict, proceed as normal ---
    async with ml_service_context() as ml_service, get_redis_context() as redis_client, get_db_session() as session:
        prompt_builder = PromptBuilderService(db_session=session, redis_client=redis_client)
        final_prompt = await prompt_builder.build_final_prompt(
            user_id=user_id, conversation_id=conversation_id, user_query=user_query,
            detected_intents=detected_intents, rag_context=context,
            was_info_stored=was_info_stored,
            is_clarification_request=is_clarification_request, conflicting_data=conflicting_data
        )
        
        final_response_obj = await ml_service.synthesize_response_from_context(final_prompt)
        response_str = final_response_obj.get("text", "I can help with that.")
        
        follow_up = None
        # ✨ MODIFIED: The keyword list is now broader and more reliable.
        ambiguity_keywords = ["clarify", "which one", "do you mean", "conflicting"]
        if not is_clarification_request and any(keyword in response_str.lower() for keyword in ambiguity_keywords):
            log.info("LLM response indicates ambiguity. Triggering AWAITING_CLARIFICATION.", job_id=job_id)
            follow_up = response_str
            response_str = "I need a bit more information to proceed."

        await async_finalize_job_task(job_id, user_id, conversation_id, response_str, follow_up_prompt=follow_up)

# ==============================================================================
#  Celery Task Definitions
# ==============================================================================
@app.task(name="synthesize_info_task", base=ResilientTask)
def synthesize_info_task(**kwargs):
    log.info("DETECTIVE LOG: synthesize_info_task wrapper received.", kwargs=kwargs)
    asyncio.get_event_loop().run_until_complete(
        async_synthesize_info_task(**kwargs)
    )

@app.task(name="perform_ocr_task", base=ResilientTask)
def perform_ocr_task(**kwargs):
    log.info("DETECTIVE LOG: perform_ocr_task wrapper received.", kwargs=kwargs)
    asyncio.get_event_loop().run_until_complete(
        async_perform_ocr_task(**kwargs)
    )

@app.task(name="perform_stt_task", base=ResilientTask)
def perform_stt_task(**kwargs):
    log.info("DETECTIVE LOG: perform_stt_task wrapper received.", kwargs=kwargs)
    asyncio.get_event_loop().run_until_complete(
        async_perform_stt_task(**kwargs)
    )