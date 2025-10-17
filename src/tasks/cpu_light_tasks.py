import asyncio
import uuid
from celery import shared_task
import logging

# Make sure to import the JobStateEnum
from src.schemas.job import JobCreate, JobStateEnum 
from src.services.factory import db_service_provider, redis_service_provider

@shared_task(bind=True)
def route_input_task(self, job_id_str: str, job_in_dict: dict):
    """
    First task in the chain. Updates job status, publishes a notification,
    and routes the job to the appropriate next task.
    Includes robust error handling.
    """
    job_id = uuid.UUID(job_id_str)
    job_in = JobCreate.model_validate(job_in_dict)

    async def _run_async_logic():
        # Use a single db_service instance for the whole task
        async with db_service_provider() as db_service:
            try:
                # --- Step 1: Update Status to PROCESSING ---
                # CORRECTED: Changed from IN_PROGRESS to PROCESSING to match your schema
                print(f"WORKER: Updating job {job_id} to PROCESSING.")
                await db_service.update_job_status(
                    job_id=job_id, status=JobStateEnum.PROCESSING
                )

                # --- Step 2: Publish Status to Redis ---
                async with redis_service_provider() as redis_service:
                    print(f"WORKER: Publishing status update for job {job_id}.")
                    await redis_service.publish_job_update(
                        # CORRECTED: Changed value to PROCESSING
                        job_id=job_id, message={"status": JobStateEnum.PROCESSING.value}
                    )

                # --- Step 3: Route to next task ---
                print(f"WORKER: Routing job {job_id} for input type '{job_in.input_type}'.")
                # (Your routing logic goes here)
                # ...

            except Exception as e:
                # --- CRITICAL: Proper Error Handling ---
                # If anything above fails, mark the job as FAILED in the database.
                logging.exception(f"WORKER ERROR: Job {job_id} failed.")
                
                await db_service.update_job_status(
                    job_id=job_id,
                    status=JobStateEnum.FAILED,
                    result=f"Error in routing task: {repr(e)}" # Pass the detailed error message
                )

    # Run async logic synchronously for Celery
    asyncio.run(_run_async_logic())