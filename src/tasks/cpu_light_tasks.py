import logging
from src.worker import app
from src.schemas.job import JobCreate, JobStateEnum
from src.services.mocks.mock_db import MockDatabaseService

# We no longer need to import tasks from other files
# from.cpu_heavy_tasks import find_memory_task
# from.gpu_heavy_tasks import perform_ocr_task, perform_vtt_task

logger = logging.getLogger(__name__)


@app.task(bind=True)
def route_input_task(self, job_id: str, job_in_dict: dict):
    """First router task: update job status and dispatch based on input type."""
    logger.info(f"🚀 STARTED route_input_task for job {job_id}")
    job_in = JobCreate.model_validate(job_in_dict)
    db_service = MockDatabaseService()

    db_service.update_job_status_sync(job_id=job_id, status=JobStateEnum.PROCESSING)
    logger.info(f"WORKER: Routing job {job_id} for input type '{job_in.input_type}'")

    if job_in.input_type == "image":
        logger.info(f"🖼️ Dispatching job {job_id} to OCR task.")
        # Call the task by its full string name
        app.send_task('src.tasks.gpu_heavy_tasks.perform_ocr_task', args=[job_id, job_in.input_data])
    elif job_in.input_type == "audio":
        logger.info(f"🎙️ Dispatching job {job_id} to Voice-to-Text task.")
        # Call the task by its full string name
        app.send_task('src.tasks.gpu_heavy_tasks.perform_vtt_task', args=[job_id, job_in.input_data])
    elif job_in.input_type == "text":
        logger.info(f"📡 Dispatching job {job_id} to text processing task")
        # Call the task by its full string name
        app.send_task('src.tasks.cpu_light_tasks.process_text_input_task', args=[job_id, job_in.input_data])
    else:
        logger.error(f"WORKER: ERROR - Unknown input type '{job_in.input_type}' for job {job_id}")
        db_service.update_job_status_sync(job_id=job_id, status=JobStateEnum.FAILED)

    return f"Routing complete for job {job_id}"


@app.task
def process_text_input_task(job_id: str, text_content: str):
    """Task for text inputs that proceeds to the memory search step."""
    logger.info(f"📝 STARTED process_text_input_task for job {job_id}")
    # Call the next task by its full string name
    app.send_task('src.tasks.cpu_heavy_tasks.find_memory_task', args=[job_id, text_content])
    return f"Raw text processing complete for {job_id}"


@app.task
def evaluate_synthesis_task(job_id: str, synthesized_response: str):
    """Simulates the 'Sufficient Info?' diamond in the flowchart."""
    logger.info(f"🔍 STARTED evaluate_synthesis_task for job {job_id}")
    is_sufficient = True
    if is_sufficient:
        # Call the next task by its full string name
        app.send_task('src.tasks.cpu_light_tasks.finalize_job_task', args=[job_id, synthesized_response])
    else:
        pass
    return f"Evaluation complete for {job_id}"


@app.task
def finalize_job_task(job_id: str, final_result: str):
    """This is the final step in the successful workflow path."""
    logger.info(f"🏁 STARTED finalize_job_task for job {job_id}")
    db_service = MockDatabaseService()
    db_service.update_job_status_sync(
        job_id=job_id,
        status=JobStateEnum.COMPLETED,
        result={"final_answer": final_result}
    )
    return f"Job {job_id} has been completed."