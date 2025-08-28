import asyncio
import uuid
from src.worker import app
from src.services.main_service import ml_service
from src.schemas.job import JobCreate, JobStateEnum
from src.services.factory import db_service_provider, redis_service_provider


@app.task(name="route_input_task")
def route_input_task(job_id: str, user_id: str, job_in_dict: dict):
    """First task: updates status, notifies user, routes job."""
    async def _run():
        job_uuid = uuid.UUID(job_id)
        job_in = JobCreate.model_validate(job_in_dict)

        from src.tasks.cpu_heavy_tasks import compress_text_task

        async with db_service_provider() as db_service, redis_service_provider() as redis_service:
            print(f"[{job_id}][{user_id}] Routing input...")
            await db_service.update_job_status(job_uuid, JobStateEnum.PROCESSING)
            await redis_service.publish_job_update(job_id, {"status": JobStateEnum.PROCESSING.value})

            if job_in.input_type == "image":
                print(f"[{job_id}][{user_id}] -> Chaining to OCR task.")
                # (Chaining logic would go here)
            elif job_in.input_type == "audio":
                print(f"[{job_id}][{user_id}] -> Chaining to STT task.")
                # (Chaining logic would go here)
            elif job_in.input_type == "text":
                print(f"[{job_id}][{user_id}] -> Chaining to Compression task.")
                compress_text_task.s(job_id, user_id, job_in.input_data).apply_async(queue='cpu_heavy')

    asyncio.run(_run())


@app.task(name="determine_intent_task")
def determine_intent_task(job_id: str, user_id: str, compressed_text: str, original_text: str):
    """NLU and routing task."""
    async def _run():
        from src.tasks.cpu_heavy_tasks import find_memory_task, save_memory_task
        from src.tasks.gpu_heavy_tasks import synthesize_info_task

        print(f"[{job_id}][{user_id}] Determining intent for: '{compressed_text[:50]}...'")
        nlu_result = await ml_service.determine_intent_and_entities(compressed_text)
        intent = nlu_result['labels']
        score = nlu_result['scores']
        print(f"[{job_id}][{user_id}] Detected Intent: '{intent}' with score {score:.2f}")

        if intent == "store_info":
            print(f"[{job_id}][{user_id}] Routing to: Memory Storage Workflow")
            save_memory_task.s(job_id, user_id, original_text).apply_async(queue='cpu_heavy')

        elif intent == "retrieve_info":
            print(f"[{job_id}][{user_id}] Routing to: RAG Retrieval Workflow")
            find_memory_task.s(job_id, user_id, compressed_text, original_text).apply_async(queue='cpu_heavy')

        else: # Fallback for general queries
            print(f"[{job_id}][{user_id}] Routing to: Direct-to-LLM Workflow")
            synthesize_info_task.s(job_id, original_text, context=[]).apply_async(queue='cpu_heavy')

    asyncio.run(_run())


@app.task(name="finalize_job_task")
def finalize_job_task(job_id: str, final_response: str):
    """Final task: updates DB with completed status and result."""
    async def _run():
        job_uuid = uuid.UUID(job_id)
        async with db_service_provider() as db_service, redis_service_provider() as redis_service:
            print(f"[{job_id}] Finalizing job...")
            await db_service.update_job_status(
                job_uuid,
                JobStateEnum.COMPLETED,
                result={"response": final_response}
            )
            await redis_service.publish_job_update(
                job_id,
                {"status": JobStateEnum.COMPLETED.value, "result": final_response}
            )
            print(f"[{job_id}] -> Job complete.")

    asyncio.run(_run())