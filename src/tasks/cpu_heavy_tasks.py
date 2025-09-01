import asyncio
import uuid
from src.worker import app
from src.services.main_service import get_ml_service
from src.worker import app, ResilientTask
from src.services.factory import db_service_provider
from src.services.real.vector_store_service import VectorStoreService
from src.db.models import MemoryEntity
# 🔹 UPDATED: Import specific exception for the database
from sqlalchemy.exc import OperationalError

from src.schemas.websocket import WSClarificationRequest
# 🔹 UPDATED: This task is CPU-bound and makes no network calls, so retry logic was removed.
# ✅ Update compress_text_task
@app.task(name="compress_text_task", base=ResilientTask)
# Add conversation_id here
def compress_text_task(job_id: str, user_id: str, conversation_id: str, text: str):
    """Calls the Input Compressor and chains to the NLU task."""
    async def _run():
        ml_service = get_ml_service()
        print(f"[{job_id}][{user_id}] Compressing text...")
        compressed_text = await ml_service.compress_input_text(text)

        print(f"[{job_id}][{user_id}] -> Compression complete. Chaining to NLU task.")
        from src.tasks.cpu_light_tasks import determine_intent_task
        determine_intent_task.s(
            job_id,
            user_id,
            conversation_id, # Pass it on
            compressed_text,
            original_text=text
        ).apply_async(queue="cpu_light")

    asyncio.run(_run())


# 🔹 UPDATED: Retries specifically for database operational errors
@app.task(
    name="find_memory_task",
     base=ResilientTask,
    autoretry_for=(OperationalError,),
    retry_kwargs={'max_retries': 3},
    retry_backoff=True
)
# Add conversation_id and detected_intents to the signature
def find_memory_task(job_id: str, user_id: str, conversation_id: str, user_query: str, original_text: str, detected_intents: list[str]):
    """Calls RAG services and chains to the synthesis task."""
    async def _run():
        ml_service = get_ml_service()
        print(f"[{job_id}][{user_id}] Finding relevant memories (RAG)...")
        query_vector = await ml_service.generate_embedding(user_query)

        retrieved_context = []

        async with db_service_provider() as db_service:
            vector_store = VectorStoreService(db_service.get_session())

            print(f"[{job_id}][{user_id}] Querying vector DB...")
            retrieved_memories: list[MemoryEntity] = await vector_store.query_memories(
                user_id=uuid.UUID(user_id),
                query_embedding=query_vector,
                top_k=3
            )
            retrieved_context = [memory.content for memory in retrieved_memories]

        if retrieved_context:
            print(f"[{job_id}][{user_id}] Found {len(retrieved_context)} relevant memories.")
        else:
            print(f"[{job_id}][{user_id}] No relevant memories found.")

        print(f"[{job_id}][{user_id}] -> RAG retrieval complete. Chaining to Synthesis task.")
        from src.tasks.gpu_heavy_tasks import synthesize_info_task

        # Pass all required arguments to the next task
        synthesize_info_task.s(
            job_id,
            user_id,
            conversation_id,      # Pass it through
            original_text,
            detected_intents,     # Pass it through
            retrieved_context
        ).apply_async(queue="cpu_heavy")
    asyncio.run(_run())

# 🔹 UPDATED: Retries specifically for database operational errors
@app.task(
    name="save_memory_task",
     base=ResilientTask,
    autoretry_for=(OperationalError,),
    retry_kwargs={'max_retries': 3},
    retry_backoff=True
)
# ++ FIX 1: Add conversation_id to the function signature ++
def save_memory_task(job_id: str, user_id: str, conversation_id: str, text_to_store: str):
    """Handles the "store information" intent."""
    async def _run():
        ml_service = get_ml_service()
        from src.tasks.cpu_light_tasks import finalize_job_task

        print(f"[{job_id}][{user_id}] Saving memory: '{text_to_store[:50]}...'")
        embedding = await ml_service.generate_embedding(text_to_store)

        async with db_service_provider() as db_service:
            vector_store = VectorStoreService(db_service.get_session())
            
            print(f"[{job_id}][{user_id}] Storing embedding in Vector DB...")
            await vector_store.add_memory(
                user_id=uuid.UUID(user_id),
                # ++ FIX 2: Pass the conversation_id to the storage service ++
                conversation_id=uuid.UUID(conversation_id),
                content=text_to_store,
                embedding=embedding
            )

        print(f"[{job_id}][{user_id}] -> Storage complete.")
        confirmation_message = "I've remembered that for you."
        
        finalize_job_task.s(job_id, user_id, confirmation_message).apply_async(queue='cpu_light')
        
    asyncio.run(_run())