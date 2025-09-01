from src.worker import app
from src.services.main_service import get_ml_service
import asyncio
from typing import List, Optional
from src.worker import app, ResilientTask
from src.services.factory import db_service_provider, redis_service_provider
from src.services.real.prompt_builder_service import PromptBuilderService
from src.schemas.websocket import WSClarificationRequest
# Import specific exceptions for the Google AI service for robust retries
from google.api_core import exceptions as google_exceptions


@app.task(name="perform_ocr_task", base=ResilientTask)
def perform_ocr_task(job_id: str, user_id: str, image_data: str):
    """Calls the OCR service and chains to the compression task."""
    async def _run():
        ml_service = get_ml_service()
        print(f"[{job_id}][{user_id}] Performing OCR...")
        extracted_text = await ml_service.extract_text_from_image(image_data)

        print(f"[{job_id}][{user_id}] -> OCR complete. Chaining to Compression task.")
        from src.tasks.cpu_heavy_tasks import compress_text_task
        # Pass user_id to the next task in the chain
        compress_text_task.s(job_id, user_id, extracted_text).apply_async(queue='cpu_heavy')

    asyncio.run(_run())


@app.task(name="perform_stt_task", base=ResilientTask)
def perform_stt_task(job_id: str, user_id: str, audio_data: str):
    """Calls the STT service and chains to the compression task."""
    async def _run():
        ml_service = get_ml_service()
        print(f"[{job_id}][{user_id}] Performing STT...")
        transcribed_text = await ml_service.transcribe_audio(audio_data)

        print(f"[{job_id}][{user_id}] -> STT complete. Chaining to Compression task.")
        from src.tasks.cpu_heavy_tasks import compress_text_task
        # Pass user_id to the next task in the chain
        compress_text_task.s(job_id, user_id, transcribed_text).apply_async(queue='cpu_heavy')

    asyncio.run(_run())


@app.task(
    name="synthesize_info_task",
    base=ResilientTask,
    autoretry_for=(
        google_exceptions.ServiceUnavailable,  # HTTP 503
        google_exceptions.ResourceExhausted,   # HTTP 429 Rate Limit
        google_exceptions.DeadlineExceeded,    # Timeout
        google_exceptions.InternalServerError, # HTTP 500
    ),
    retry_kwargs={'max_retries': 3},
    retry_backoff=True
)
def synthesize_info_task(
    job_id: str,
    user_id: str,
    conversation_id: str,
    user_query: str,
    detected_intents: List[str],
    context: Optional[List[str]] = None,
    is_clarification_request: bool = False,
    conflicting_data: Optional[str] = None
):
    """
    Orchestrates the final response generation by building a dynamic, personalized
    prompt and calling the LLM service (Gemini API).
    """
    async def _run():
        ml_service = get_ml_service()
        from src.tasks.cpu_light_tasks import evaluate_synthesis_task
        
        print(f"[{job_id}][{user_id}] Building personalized prompt for Gemini...")

        # Use the async context manager to get a database service instance
        async with db_service_provider() as db_service,redis_service_provider() as redis_service:
            # Instantiate the prompt builder with the live DB session
            prompt_builder = PromptBuilderService(
                db_session=db_service.get_session(),
                redis_client=redis_service.get_client() # Assuming get_client() exists on RealRedisService
            )
            
            # Build the final, rich prompt using the Jinja2 template.
            # This prompt is now aware of the user, conversation, intents, and workflow state.
            final_prompt = await prompt_builder.build_final_prompt(
                user_id=user_id,
                conversation_id=conversation_id,
                user_query=user_query,
                detected_intents=detected_intents,
                rag_context=context,
                is_clarification_request=is_clarification_request,
                conflicting_data=conflicting_data
            )

        print(f"[{job_id}][{user_id}] Synthesizing final response via Gemini API...")
        
        # The ml_service's method now takes the final, fully-formed prompt string
        final_response_obj = await ml_service.synthesize_response_from_context(final_prompt)
        
        # Safely extract the text from the response object
        response_str = final_response_obj.get("text", "Error: Could not extract response.")
        
        print(f"[{job_id}][{user_id}] -> Synthesis complete. Chaining to Evaluation task.")
        evaluate_synthesis_task.s(job_id, user_id, response_str, user_query).apply_async(queue='cpu_light')

    asyncio.run(_run())