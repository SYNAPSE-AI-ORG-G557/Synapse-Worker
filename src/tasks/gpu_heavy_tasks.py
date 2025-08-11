import logging
from src.worker import app
from src.services.mocks.mock_ml import MockMLService

# We no longer need to import from cpu_heavy_tasks
# from.cpu_heavy_tasks import find_memory_task

logger = logging.getLogger(__name__)


@app.task
def perform_ocr_task(job_id: str, image_data: str):
    """Simulates performing OCR on an image using the mock ML service."""
    logger.info(f"🖼️ STARTED perform_ocr_task for job {job_id}")
    ml_service = MockMLService()
    mock_extracted_text = ml_service.extract_text_from_image(image_data)
    logger.info(f"Job {job_id}: Mock OCR extracted text: '{mock_extracted_text}'")

    # Call the next task by its full string name
    app.send_task('src.tasks.cpu_heavy_tasks.find_memory_task', args=[job_id, mock_extracted_text])
    return f"OCR complete for {job_id}"


@app.task
def perform_vtt_task(job_id: str, audio_data: str):
    """Simulates performing Voice-to-Text on audio using the mock ML service."""
    logger.info(f"🎙️ STARTED perform_vtt_task for job {job_id}")
    ml_service = MockMLService()
    mock_transcribed_text = ml_service.transcribe_audio(audio_data)
    logger.info(f"Job {job_id}: Mock VTT transcribed text: '{mock_transcribed_text}'")

    # Call the next task by its full string name
    app.send_task('src.tasks.cpu_heavy_tasks.find_memory_task', args=[job_id, mock_transcribed_text])
    return f"VTT complete for {job_id}"