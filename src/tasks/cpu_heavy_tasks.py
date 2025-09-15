# FILE: src/tasks/cpu_heavy_tasks.py

import asyncio
import uuid
from datetime import datetime, timezone
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

from src.worker import app, ResilientTask
from src.services.main_service import ml_service_context
from src.db.models import MemoryEntity, ConversationSummary, ChatMessage
from src.db.session_manager import get_db_session
from src.services.real.vector_store_service import RealVectorStoreService

# NOTE: Cross-task imports are now done inside the functions below.

# ==============================================================================
#  Async Core Logic Functions
# ==============================================================================

async def async_compress_text_task(job_id: str, user_id: str, conversation_id: str, text: str):
    # Import inside the function
    from src.tasks.cpu_light_tasks import async_determine_intent_task

    async with ml_service_context() as ml_service:
        print(f"[{job_id}][{user_id}] Compressing text...")
        compressed_text = await ml_service.compress_input_text(text)

        print(f"[{job_id}][{user_id}] -> Compression complete. Chaining to NLU task.")
        await async_determine_intent_task(
            job_id, user_id, conversation_id,
            compressed_text, original_text=text
        )

async def async_find_memory_task(job_id: str, user_id: str, conversation_id: str, user_query: str, original_text: str, detected_intents: list[str]):
    # Import inside the function
    from src.tasks.gpu_heavy_tasks import async_synthesize_info_task
    
    async with ml_service_context() as ml_service, get_db_session() as session:
        print(f"[{job_id}][{user_id}] Finding relevant memories (RAG)...")
        query_vector = await ml_service.generate_embedding(user_query)

        print(f"[{job_id}][{user_id}] Querying vector DB...")
        retrieved_memories = await ml_service.query_memories(
            session=session,
            user_id=str(uuid.UUID(user_id)),
            query_embedding=query_vector,
            top_k=3
        )
        
        retrieved_context = [memory.content for memory in retrieved_memories if memory] if retrieved_memories else []

        if retrieved_context:
            print(f"[{job_id}][{user_id}] Found {len(retrieved_context)} relevant memories.")
        else:
            print(f"[{job_id}][{user_id}] No relevant memories found.")

        print(f"[{job_id}][{user_id}] -> RAG retrieval complete. Chaining to Synthesis task.")
        await async_synthesize_info_task(job_id, user_id, conversation_id, original_text, detected_intents, retrieved_context)

async def async_save_memory_task(job_id: str, user_id: str, conversation_id: str, text_to_store: str):
    # Import inside the function
    from src.tasks.cpu_light_tasks import async_finalize_job_task
    
    async with ml_service_context() as ml_service, get_db_session() as session:
        print(f"[{job_id}][{user_id}] Saving memory: '{text_to_store[:50]}...'")
        embedding = await ml_service.generate_embedding(text_to_store)

        print(f"[{job_id}][{user_id}] Storing memory text and vector...")
        await ml_service.add_memory(
            session=session,
            user_id=str(uuid.UUID(user_id)),
            conversation_id=str(uuid.UUID(conversation_id)),
            content=text_to_store,
            embedding=embedding
        )

    print(f"[{job_id}][{user_id}] -> Storage complete.")
    confirmation_message = "I've remembered that for you."
    await async_finalize_job_task(job_id, user_id, conversation_id, confirmation_message)

async def async_summarize_conversation_task(conversation_id_str: str, user_id_str: str):
    conversation_id = uuid.UUID(conversation_id_str)
    user_id = uuid.UUID(user_id_str)

    async with ml_service_context() as ml_service, get_db_session() as session:
        # Get the existing summary
        summary_stmt = select(ConversationSummary).where(ConversationSummary.conversation_id == conversation_id)
        summary_result = await session.execute(summary_stmt)
        summary_obj = summary_result.scalars().first()
        last_update_time = summary_obj.updated_at if summary_obj else datetime.min.replace(tzinfo=timezone.utc)
        
        # Find all new messages
        messages_stmt = (
            select(ChatMessage)
            .where(ChatMessage.conversation_id == conversation_id, ChatMessage.created_at > last_update_time)
            .order_by(ChatMessage.created_at)
        )
        messages_result = await session.execute(messages_stmt)
        new_messages = messages_result.scalars().all()

        if not new_messages:
            print(f"No new messages to summarize for conversation {conversation_id}.")
            return
            
        new_transcript = "\n".join([f"{msg.role}: {msg.content}" for msg in new_messages])
        current_summary = summary_obj.summary if summary_obj else ""
        full_text_to_summarize = f"Current summary:\n{current_summary}\n\nNew messages:\n{new_transcript}"
        
        print(f"Generating new summary for conversation {conversation_id} from {len(new_messages)} new messages.")
        new_summary_text = await ml_service.compress_input_text(full_text_to_summarize)

        if summary_obj:
            summary_obj.summary = new_summary_text
        else:
            summary_obj = ConversationSummary(
                conversation_id=conversation_id, user_id=user_id, summary=new_summary_text
            )
            session.add(summary_obj)
        
        await session.commit()
        print(f"Successfully created/updated summary for conversation {conversation_id}.")


# ==============================================================================
# Celery Task Definitions (Synchronous Wrappers for STARTING tasks)
# ==============================================================================

@app.task(name="summarize_conversation_task", ignore_result=True, base=ResilientTask)
def summarize_conversation_task(conversation_id_str: str, user_id_str: str):
    # ❌ BUG: asyncio.run() creates and destroys a new event loop every time.
    # asyncio.run(async_summarize_conversation_task(conversation_id_str, user_id_str))

    # ✅ FIX: Use the worker's persistent event loop to avoid loop conflicts.
    asyncio.get_event_loop().run_until_complete(
        async_summarize_conversation_task(conversation_id_str, user_id_str)
    )

# NOTE: compress_text_task, find_memory_task, and save_memory_task are not defined here
# because they are not "starting" tasks. They are only called from other async helpers.