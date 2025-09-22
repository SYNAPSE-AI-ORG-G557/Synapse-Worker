import asyncio
import uuid
import json
import re
from datetime import datetime, timezone
from sqlalchemy import select, update
from typing import Optional, List, Dict, Any

from src.worker import app, ResilientTask
from src.services.main_service import ml_service_context
from src.db.models import MemoryEntity, ConversationSummary, ChatMessage, Conversation
from src.db.session_manager import get_db_session

from src.worker import app as celery_app
from src.tasks.cpu_light_tasks import async_finalize_job_task
import structlog

log = structlog.get_logger(__name__)

# ==============================================================================
#  Async Core Logic Functions
# ==============================================================================

# ✨ MODIFIED: This task is now simpler. It just compresses if needed and ALWAYS
# passes the query to the Triage Router (`determine_intent_task`).
async def async_compress_text_task(job_id: str, user_id: str, conversation_id: str, text: str):
    WORD_COUNT_LIMIT = 400
    
    # The logic to directly save a long document is removed. All text input
    # now goes through the main orchestration flow for consistency.
    # The new 'Robust Path' will handle long, complex queries.
    
    async with ml_service_context() as ml_service:
        # We still compress to save tokens for the NLU model on the Fast Path
        if len(text.split()) > WORD_COUNT_LIMIT:
             compressed_text = await ml_service.compress_input_text(text)
        else:
             compressed_text = text
    
    log.info("Compression check complete, chaining to Triage Router.", job_id=job_id)
    celery_app.send_task('determine_intent_task', kwargs={
        'job_id': job_id, 'user_id': user_id, 'conversation_id': conversation_id, 
        'compressed_text': compressed_text, 'original_text': text
    })


# ---------------------------
# New: Title generation task
# ---------------------------
async def async_generate_title_task(conversation_id: str, first_message_content: str):
    """
    Uses an LLM to generate a concise title (<= 5 words) and updates the conversation record.
    """
    log.info("Generating title for new conversation.", conversation_id=conversation_id)

    prompt = f"""
    Based on the following user message, create a very short, concise title for the conversation.
    - The title must be 5 words or less.
    - Do not use quotes in the title.
    - Examples: "Password Reset Help", "Recipe for Lasagna", "Planning a Trip"

    User Message: "{first_message_content}"

    Title:
    """

    try:
        async with ml_service_context() as ml_service:
            # Get the title from the Language Model
            response_obj = await ml_service.llm_service.generate_response(prompt=prompt, context_chunks=[])
            generated_title = response_obj.get("text", "New Chat").strip().strip('"').strip()
            # Safety: fallback to "New Chat" if title empty after cleaning
            if not generated_title:
                generated_title = "New Chat"

        # Save the new title to the database
        async with get_db_session() as session:
            conv_id_uuid = uuid.UUID(conversation_id)
            stmt = (
                update(Conversation)
                .where(Conversation.uuid == conv_id_uuid)
                .values(title=generated_title)
            )
            await session.execute(stmt)
            await session.commit()

        log.info("Successfully generated and saved new title.", conversation_id=conversation_id, title=generated_title)

    except Exception as e:
        log.error("Failed to generate conversation title.", conversation_id=conversation_id, error=str(e))


async def async_find_memory_task(
    job_id: str, user_id: str, conversation_id: str,
    user_query: str, original_text: str, detected_intents: list[str],
    was_info_stored: bool = False,
    remaining_query: Optional[str] = None
):
    log.info("Finding relevant memories (RAG).", job_id=job_id, query=user_query[:50])
    async with ml_service_context() as ml_service, get_db_session() as session:
        query_vector = await ml_service.generate_embedding(user_query)
        retrieved_memories = await ml_service.query_memories(
            session=session, user_id=str(uuid.UUID(user_id)),
            query_embedding=query_vector, top_k=3
        )
        retrieved_context = [memory.content for memory in retrieved_memories if memory] if retrieved_memories else []
    
    log.info(f"Found {len(retrieved_context)} memories. Chaining to synthesis.", job_id=job_id)
    celery_app.send_task('synthesize_info_task', kwargs={
        'job_id': job_id, 'user_id': user_id, 'conversation_id': conversation_id, 
        'user_query': original_text, 'detected_intents': detected_intents, 
        'context': retrieved_context, 'was_info_stored': was_info_stored, 
        'is_clarification_request': False, 'conflicting_data': None, 
        'remaining_query': remaining_query
    })

async def async_save_memory_task(
    job_id: str, user_id: str, conversation_id: str,
    text_to_store: str, is_part_of_chain: bool = False,
    remaining_query: Optional[str] = None,
    custom_confirmation: Optional[str] = None
):
    log.info("Saving memory.", job_id=job_id, text_to_store=text_to_store[:50])
    async with ml_service_context() as ml_service, get_db_session() as session:
        embedding = await ml_service.generate_embedding(text_to_store)
        await ml_service.add_memory(
            session=session, user_id=str(uuid.UUID(user_id)),
            conversation_id=str(uuid.UUID(conversation_id)),
            content=text_to_store, embedding=embedding
        )
    
    follow_up = f"Shall I proceed with the next step: '{remaining_query.strip()}'?" if remaining_query else None
    if not is_part_of_chain:
        confirmation_message = custom_confirmation or "I've remembered that for you."
        await async_finalize_job_task(job_id, user_id, conversation_id, confirmation_message, follow_up_prompt=follow_up)

async def async_summarize_conversation_task(conversation_id_str: str, user_id_str: str):
    conversation_id = uuid.UUID(conversation_id_str)
    user_id = uuid.UUID(user_id_str)
    log.info("Starting conversation summarization.", conversation_id=conversation_id_str)
    async with ml_service_context() as ml_service, get_db_session() as session:
        summary_stmt = select(ConversationSummary).where(ConversationSummary.conversation_id == conversation_id)
        summary_result = await session.execute(summary_stmt)
        summary_obj = summary_result.scalars().first()
        last_update_time = summary_obj.updated_at if summary_obj else datetime.min.replace(tzinfo=timezone.utc)
        
        messages_stmt = (
            select(ChatMessage)
            .where(ChatMessage.conversation_id == conversation_id, ChatMessage.created_at > last_update_time)
            .order_by(ChatMessage.created_at)
        )
        messages_result = await session.execute(messages_stmt)
        new_messages = messages_result.scalars().all()

        if not new_messages:
            log.info("No new messages to summarize.", conversation_id=conversation_id_str)
            return
            
        new_transcript = "\n".join([f"{msg.role}: {msg.content}" for msg in new_messages])
        current_summary = summary_obj.summary if summary_obj else ""
        full_text_to_summarize = f"Current summary:\n{current_summary}\n\nNew messages:\n{new_transcript}"
        new_summary_text = await ml_service.compress_input_text(full_text_to_summarize)

        if summary_obj:
            summary_obj.summary = new_summary_text
        else:
            summary_obj = ConversationSummary(
                conversation_id=conversation_id, user_id=user_id, summary=new_summary_text
            )
            session.add(summary_obj)
        await session.commit()
        log.info("Conversation summary updated.", conversation_id=conversation_id_str)

async def async_generate_llm_plan_task(job_id: str, user_id: str, conversation_id: str, user_query: str):
    log.info("Robust Path: Generating plan via LLM.", job_id=job_id)
    
    async with ml_service_context() as ml_service:
        if len(user_query.split()) > 400:
            user_query = await ml_service.compress_input_text(user_query)

        planning_prompt = f"""
        Analyze the following user request and convert it into a machine-readable JSON object representing an execution plan.
        The plan should be an array of steps. Each step must have "id", "task" (one of "retrieve_info", "store_info", "execute_task"), "details", and "dependencies".
        The final step must be a "synthesize" task that depends on all other relevant steps.
        User Request: "{user_query}"
        JSON Plan:
        """
        
        plan_response = await ml_service.llm_service.generate_response(prompt=planning_prompt, context_chunks=[])
        
        try:
            plan_text = plan_response.get("text", "{}")
            
            json_match = re.search(r'\{.*\}', plan_text, re.DOTALL)
            if not json_match:
                raise json.JSONDecodeError("No JSON object found in LLM response", plan_text, 0)
            
            clean_json_text = json_match.group(0)
            plan_data = json.loads(clean_json_text)
            execution_plan = plan_data.get("plan", [])
        except json.JSONDecodeError as e:
            log.error("JSON Parsing Error", error=str(e), original_text=plan_response.get("text"))
            execution_plan = []

        if not execution_plan:
            log.error("LLM failed to generate a valid plan.", job_id=job_id, response=plan_response.get("text"))
            await async_finalize_job_task(job_id, user_id, conversation_id, "I'm sorry, I had trouble understanding that complex request. Could you simplify it?")
            return

    log.info("Robust Path: LLM Plan generated.", job_id=job_id, plan=execution_plan)
    celery_app.send_task('execute_llm_plan_task', kwargs={
        'job_id': job_id, 'user_id': user_id, 'conversation_id': conversation_id,
        'original_query': user_query, 'execution_plan': execution_plan
    })

# ✨ MODIFIED: This function is now corrected to avoid the TypeError and to
# handle the LLM's plan in a more direct, simplified way.
async def async_execute_llm_plan_task(job_id: str, user_id: str, conversation_id: str, original_query: str, execution_plan: List[Dict[str, Any]]):
    log.info("Robust Path: Executing LLM-generated plan.", job_id=job_id, plan=execution_plan)

    step_results = {}
    intents_for_prompt = []

    # A simple sequential execution loop is safer for debugging.
    # A production system could be optimized to run independent steps in parallel.
    for step in sorted(execution_plan, key=lambda x: int(x['id'])):
        task_type = step.get("task")
        details = step.get("details")
        step_id = int(step.get("id")) # Ensure step_id is an integer
        intents_for_prompt.append(task_type)

        # Ensure 'details' is a string for embedding tasks.
        # The LLM often returns a dictionary, so we extract the relevant query text.
        query_text = ""
        if isinstance(details, dict):
            query_text = details.get("query") or details.get("details") or details.get("item") or json.dumps(details)
        elif isinstance(details, str):
            query_text = details

        async with ml_service_context() as ml_service, get_db_session() as session:
            if task_type == "retrieve_info":
                log.info(f"Executing step {step_id}: retrieve_info", job_id=job_id)
                query_vector = await ml_service.generate_embedding(query_text)
                memories = await ml_service.query_memories(session, user_id, query_vector, top_k=2)
                step_results[step_id] = [mem.content for mem in memories] if memories else []

            elif task_type == "store_info":
                log.info(f"Executing step {step_id}: store_info", job_id=job_id)
                embedding = await ml_service.generate_embedding(query_text)
                await ml_service.add_memory(session, user_id, conversation_id, query_text, embedding)
                step_results[step_id] = {"status": "stored"}

            elif task_type == "synthesize":
                log.info(f"Executing step {step_id}: synthesize", job_id=job_id)
                final_rag_context = []
                was_info_stored = False

                for dep_id in step.get("dependencies", []):
                    # Ensure dependency IDs are integers for matching
                    result = step_results.get(int(dep_id))
                    if result is None:
                        continue

                    if isinstance(result, list):
                        final_rag_context.extend(result)
                    if isinstance(result, dict) and result.get("status") == "stored":
                        was_info_stored = True

                log.info("Robust Path: All context gathered. Chaining to final synthesis.", job_id=job_id)
                celery_app.send_task('synthesize_info_task', kwargs={
                    'job_id': job_id, 'user_id': user_id, 'conversation_id': conversation_id,
                    'user_query': original_query, 'detected_intents': intents_for_prompt,
                    'context': final_rag_context, 'was_info_stored': was_info_stored
                })
                # Stop the loop after kicking off the final synthesis step
                return

    log.warning("Plan execution finished without a 'synthesize' step.", job_id=job_id)
    # Fallback in case the plan has no synthesize step
    await async_finalize_job_task(job_id, user_id, conversation_id, "I've completed the steps, but I'm not sure how to summarize them for you.")


# ==============================================================================
#  Celery Task Definitions
# ==============================================================================
@app.task(name="compress_text_task", base=ResilientTask)
def compress_text_task(**kwargs):
    log.info("DETECTIVE LOG: compress_text_task wrapper received.", kwargs=kwargs)
    asyncio.get_event_loop().run_until_complete(
        async_compress_text_task(**kwargs)
    )

@app.task(name="find_memory_task", base=ResilientTask)
def find_memory_task(**kwargs):
    log.info("DETECTIVE LOG: find_memory_task wrapper received.", kwargs=kwargs)
    asyncio.get_event_loop().run_until_complete(
        async_find_memory_task(**kwargs)
    )

@app.task(name="save_memory_task", base=ResilientTask)
def save_memory_task(**kwargs):
    log.info("DETECTIVE LOG: save_memory_task wrapper received.", kwargs=kwargs)
    asyncio.get_event_loop().run_until_complete(
        async_save_memory_task(**kwargs)
    )

@app.task(name="summarize_conversation_task", ignore_result=True, base=ResilientTask)
def summarize_conversation_task(conversation_id_str: str, user_id_str: str):
    log.info("DETECTIVE LOG: summarize_conversation_task wrapper received.", conversation_id=conversation_id_str)
    asyncio.get_event_loop().run_until_complete(
        async_summarize_conversation_task(conversation_id_str, user_id_str)
    )

@app.task(name="generate_llm_plan_task", base=ResilientTask)
def generate_llm_plan_task(**kwargs):
    log.info("DETECTIVE LOG: generate_llm_plan_task wrapper received.", kwargs=kwargs)
    asyncio.get_event_loop().run_until_complete(
        async_generate_llm_plan_task(**kwargs)
    )

@app.task(name="execute_llm_plan_task", base=ResilientTask)
def execute_llm_plan_task(**kwargs):
    log.info("DETECTIVE LOG: execute_llm_plan_task wrapper received.", kwargs=kwargs)
    asyncio.get_event_loop().run_until_complete(
        async_execute_llm_plan_task(**kwargs)
    )

# ---------------------------
# New: title generation Celery wrapper
# ---------------------------
@app.task(name="generate_title_task", base=ResilientTask)
def generate_title_task(conversation_id: str, first_message_content: str):
    log.info("DETECTIVE LOG: generate_title_task wrapper received.", conversation_id=conversation_id)
    asyncio.get_event_loop().run_until_complete(
        async_generate_title_task(conversation_id, first_message_content)
    )
