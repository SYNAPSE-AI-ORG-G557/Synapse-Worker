import asyncio
from typing import List, Optional
import uuid

from src.worker import app, ResilientTask
from src.services.main_service import ml_service_context
from src.services.real.prompt_builder_service import PromptBuilderService
from google.api_core import exceptions as google_exceptions

from src.db.session_manager import get_db_session
from src.core.redis_client import get_redis_context

# NOTE: Cross-task imports are now done inside the functions to prevent circular dependencies.

# ==============================================================================
#  Async Core Logic Functions
# ==============================================================================

async def async_perform_ocr_task(job_id: str, user_id: str, conversation_id: str, image_data: str):
    # Import inside the function
    from src.tasks.cpu_heavy_tasks import async_compress_text_task
    
    async with ml_service_context() as ml_service:
        print(f"[{job_id}][{user_id}] Performing OCR...")
        extracted_text = await ml_service.extract_text_from_image(image_data)

    print(f"[{job_id}][{user_id}] -> OCR complete. Chaining to Compression task.")
    await async_compress_text_task(job_id, user_id, conversation_id, extracted_text)

async def async_perform_stt_task(job_id: str, user_id: str, conversation_id: str, audio_data: str):
    # Import inside the function
    from src.tasks.cpu_heavy_tasks import async_compress_text_task
    
    async with ml_service_context() as ml_service:
        print(f"[{job_id}][{user_id}] Performing STT...")
        transcribed_text = await ml_service.transcribe_audio(audio_data)

    print(f"[{job_id}][{user_id}] -> STT complete. Chaining to Compression task.")
    await async_compress_text_task(job_id, user_id, conversation_id, transcribed_text)

async def async_synthesize_info_task(
    job_id: str, user_id: str, conversation_id: str,
    user_query: str, detected_intents: List[str],
    context: Optional[List[str]] = None,
    is_clarification_request: bool = False,
    conflicting_data: Optional[str] = None,
):
    # Import inside the function
    from src.tasks.cpu_light_tasks import async_evaluate_synthesis_task
    
    async with ml_service_context() as ml_service, get_redis_context() as redis_client, get_db_session() as session:
        print(f"[{job_id}][{user_id}] Building personalized prompt for Gemini...")

        prompt_builder = PromptBuilderService(db_session=session, redis_client=redis_client)
        final_prompt = await prompt_builder.build_final_prompt(
            user_id=user_id, conversation_id=conversation_id, user_query=user_query,
            detected_intents=detected_intents, rag_context=context,
            is_clarification_request=is_clarification_request, conflicting_data=conflicting_data
        )
        
        print(f"[{job_id}][{user_id}] Synthesizing final response via Gemini API...")
        final_response_obj = await ml_service.synthesize_response_from_context(final_prompt)
        response_str = final_response_obj.get("text", f"(Mock) Response to: '{user_query}'")

        print(f"[{job_id}][{user_id}] -> Synthesis complete. Chaining to Evaluation task.")
        await async_evaluate_synthesis_task(
            job_id, user_id, conversation_id,
            response_str, user_query
        )

# ==============================================================================
# Celery Task Definitions (Synchronous Wrappers for STARTING tasks)
# ==============================================================================

@app.task(name="perform_ocr_task", base=ResilientTask)
def perform_ocr_task(job_id: str, user_id: str, conversation_id: str, image_data: str):
    asyncio.run(async_perform_ocr_task(job_id, user_id, conversation_id, image_data))

@app.task(name="perform_stt_task", base=ResilientTask)
def perform_stt_task(job_id: str, user_id: str, conversation_id: str, audio_data: str):
    asyncio.run(async_perform_stt_task(job_id, user_id, conversation_id, audio_data))