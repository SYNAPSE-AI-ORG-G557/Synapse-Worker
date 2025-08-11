import logging
from src.worker import app
from src.schemas.job import JobCreate, JobStateEnum
from src.services.mocks.mock_db import MockDatabaseService

logger = logging.getLogger(__name__)

@app.task
def evaluate_synthesis_task(job_id: str, synthesized_response: str):
    """This simulates the 'Sufficient Info?' diamond."""
    print(f"CPU_LIGHT_TASK: Evaluating synthesized response for job {job_id}.")
    # For now, we'll always assume the info is sufficient
    is_sufficient = True
    if is_sufficient:
        finalize_job_task.s(job_id, synthesized_response).apply_async()
    else:
        # In the future, this would call a 'request_clarification_task'
        pass
    return f"Evaluation complete for {job_id}"

@app.task
def finalize_job_task(job_id: str, final_result: str):
    """This is the final step in the successful workflow path."""
    print(f"CPU_LIGHT_TASK: Finalizing job {job_id}.")
    db_service = MockDatabaseService()
    # Mark the job as COMPLETED in our mock database
    db_service.update_job_status(job_id=job_id, status=JobStateEnum.COMPLETED)
    # In the future, you would also save the final_result here
    return f"Job {job_id} has been completed."

@app.task(bind=True)
def route_input_task(self, job_id: str, job_in_dict: dict):
    """
    First router task: update job status and dispatch based on input type.
    """
    job_in = JobCreate.model_validate(job_in_dict)
    db_service = MockDatabaseService()

    # Update job status to PROCESSING (sync method for Celery)
    db_service.update_job_status_sync(job_id=job_id, status=JobStateEnum.PROCESSING)

    logger.info(f"WORKER: Routing job {job_id} for input type '{job_in.input_type}'")

    if job_in.input_type == "image":
        logger.info("WORKER: Dispatching to OCR task.")
        # TODO: call OCR task here
    elif job_in.input_type == "audio":
        logger.info("WORKER: Dispatching to Voice-to-Text task.")
        # TODO: call VTT task here
    elif job_in.input_type == "text":
        logger.info("WORKER: Dispatching to text processing task.")
        # TODO: call text processing task here
    else:
        logger.error(f"WORKER: ERROR - Unknown input type '{job_in.input_type}' for job {job_id}")
        db_service.update_job_status_sync(job_id=job_id, status=JobStateEnum.FAILED)

    return f"Routing complete for job {job_id}"
