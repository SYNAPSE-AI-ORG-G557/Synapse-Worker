import asyncio
import uuid
from celery import shared_task

from src.schemas.job import JobCreate, JobStateEnum
from src.services.factory import db_service_provider, redis_service_provider

@shared_task(bind=True)
def route_input_task(self, job_id_str: str, job_in_dict: dict):
    """
    First task in the chain. Updates job status to PROCESSING, publishes
    a notification, and routes the job to the appropriate next task.
    """
    job_id = uuid.UUID(job_id_str)
    job_in = JobCreate.model_validate(job_in_dict)

    async def _run_async_logic():
        try:
            # --- Step 1: Update Status in DB ---
            async with db_service_provider() as db_service:
                print(f"WORKER: Updating job {job_id} to PROCESSING.")
                await db_service.update_job_status(
                    job_id=job_id, status=JobStateEnum.PROCESSING
                )

            # --- Step 2: Publish Status to Redis ---
            async with redis_service_provider() as redis_service:
                print(f"WORKER: Publishing status update for job {job_id}.")
                await redis_service.publish_job_update(
                    job_id=job_id, message={"status": JobStateEnum.PROCESSING.value}
                )

            # --- Step 3: Route to next task ---
            print(f"WORKER: Routing job {job_id} for input type '{job_in.input_type}'.")
            if job_in.input_type == "image":
                # perform_ocr_task.s(job_id_str, job_in.input_data).apply_async()
                pass
            elif job_in.input_type == "audio":
                # perform_vtt_task.s(job_id_str, job_in.input_data).apply_async()
                pass
            elif job_in.input_type == "text":
                # process_text_input_task.s(job_id_str, job_in.input_data).apply_async()
                pass
            else:
                print(f"WORKER: Unknown input type for job {job_id}: {job_in.input_type}")

        except Exception as e:
            print(f"WORKER ERROR: Failed to process job {job_id}: {e}")
            # Optional: update DB/Redis with FAILED status here

    # Run async logic synchronously for Celery
    asyncio.run(_run_async_logic())
