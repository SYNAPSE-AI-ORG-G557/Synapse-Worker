from src.worker import app
from src.services.main_service import ml_service
import asyncio


@app.task(name="compress_text_task")
def compress_text_task(job_id: str, text: str):
    """Calls the Input Compressor and chains to the NLU task."""
    async def _run():
        print(f"[{job_id}] Compressing text...")
        compressed_text = await ml_service.compress_input_text(text)

        print(f"[{job_id}] -> Compression complete. Chaining to NLU task.")
        from src.tasks.cpu_light_tasks import determine_intent_task
        determine_intent_task.s(
            job_id,
            compressed_text,
            original_text=text
        ).apply_async(queue="cpu_light")

    asyncio.run(_run())


@app.task(name="find_memory_task")
def find_memory_task(job_id: str, user_query: str, original_text: str):
    """Calls RAG services and chains to the synthesis task."""
    async def _run():
        print(f"[{job_id}] Finding relevant memories (RAG)...")
        query_vector = await ml_service.generate_embedding(user_query)

        # TODO: Add real memory retrieval
        retrieved_context = []

        print(f"[{job_id}] -> RAG retrieval complete. Chaining to Synthesis task.")
        from src.tasks.gpu_heavy_tasks import synthesize_info_task
        synthesize_info_task.s(
            job_id,
            original_text,
            retrieved_context
        ).apply_async(queue="cpu_heavy")

    asyncio.run(_run())
