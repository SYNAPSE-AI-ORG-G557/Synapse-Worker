from src.worker import app
from src.services.main_service import ml_service
import asyncio


@app.task(name="perform_ocr_task")
def perform_ocr_task(job_id: str, image_data: str):
    """Calls the OCR service and chains to the compression task."""
    async def _run():
        print(f"[{job_id}] Performing OCR...")
        extracted_text = await ml_service.extract_text_from_image(image_data)

        print(f"[{job_id}] -> OCR complete. Chaining to Compression task.")
        from src.tasks.cpu_heavy_tasks import compress_text_task
        compress_text_task.s(job_id, extracted_text).apply_async(queue='cpu_heavy')

    asyncio.run(_run())


@app.task(name="perform_stt_task")
def perform_stt_task(job_id: str, audio_data: str):
    """Calls the STT service and chains to the compression task."""
    async def _run():
        print(f"[{job_id}] Performing STT...")
        transcribed_text = await ml_service.transcribe_audio(audio_data)

        print(f"[{job_id}] -> STT complete. Chaining to Compression task.")
        from src.tasks.cpu_heavy_tasks import compress_text_task
        compress_text_task.s(job_id, transcribed_text).apply_async(queue='cpu_heavy')

    asyncio.run(_run())

@app.task(name="synthesize_info_task")
def synthesize_info_task(job_id: str, user_query: str, context: list[str]):
    """
    Calls the LLM service with context if available,
    otherwise falls back to using just the user query.
    Then chains to finalize_job_task.
    """
    async def _run():
        print(f"[{job_id}] Synthesizing final response...")

        # 🔹 Always pass context (empty list if none)
        if not context:
            print(f"[{job_id}] No context from RAG. Falling back to LLM with user query only.")
        final_response = await ml_service.synthesize_response_from_context(
            user_query, context or []
        )

        # 🔹 Log the raw response for debugging
        print(f"[{job_id}] Raw LLMResult: {final_response}")

        # 🔹 Extract just the text string
        if isinstance(final_response, dict) and "text" in final_response:
            response_str = final_response["text"]
        elif hasattr(final_response, "text"):
            response_str = final_response.text
        else:
            response_str = str(final_response)

        print(f"[{job_id}] -> Synthesis complete. Chaining to Finalize task.")
        from src.tasks.cpu_light_tasks import finalize_job_task
        finalize_job_task.s(job_id, response_str).apply_async(queue='cpu_light')

    asyncio.run(_run())
