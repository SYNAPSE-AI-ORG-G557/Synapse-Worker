# In: Synapse-Worker/src/tasks/gpu_heavy_tasks.py

from src.worker import app
# We will import the next task in the chain later
# from.cpu_heavy_tasks import find_memory_task

@app.task
def perform_ocr_task(job_id: str, image_data: str):
    print(f"GPU_TASK: Pretending to perform OCR for job {job_id}.")
    mock_extracted_text = "This is mocked text from an image."
    # Chain to the next step in the flowchart
    # find_memory_task.s(job_id, mock_extracted_text).apply_async()
    return f"OCR complete for {job_id}"

@app.task
def perform_vtt_task(job_id: str, audio_data: str):
    print(f"GPU_TASK: Pretending to perform Voice-to-Text for job {job_id}.")
    mock_transcribed_text = "This is mocked transcribed text from audio."
    # Chain to the next step in the flowchart
    # find_memory_task.s(job_id, mock_transcribed_text).apply_async()
    return f"VTT complete for {job_id}"