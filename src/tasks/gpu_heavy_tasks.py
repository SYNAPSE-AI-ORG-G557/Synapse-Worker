# src/tasks/gpu_heavy_tasks.py
from __future__ import annotations

import uuid
import json
import re
from typing import List, Optional, Dict, Any

from src.worker import app, ResilientTask
from src.services.main_service import ml_service_context
from src.services.real.prompt_builder_service import PromptBuilderService
from src.services.real.db_service import RealDatabaseService
from src.db.session_manager import get_db_session
from src.core.redis_client import get_redis_context
from src.worker import app as celery_app
from src.tasks.cpu_light_tasks import (
    async_finalize_job_task,
    _detect_conflicts,
    _decompose_query,
    _verify_retrievable_context,
)
from src.tasks.loop import run as _run  # ✅ persistent loop runner
import structlog

log = structlog.get_logger(__name__)


# ==============================================================================
#  Async Core Logic Functions
# ==============================================================================
async def async_perform_ocr_task(
    job_id: str, user_id: str, conversation_id: str, image_data: str
) -> None:
    log.info("Performing OCR.", job_id=job_id)
    async with ml_service_context() as ml_service:
        extracted_text = await ml_service.extract_text_from_image(image_data)
    celery_app.send_task(
        "compress_text_task",
        kwargs={
            "job_id": job_id,
            "user_id": user_id,
            "conversation_id": conversation_id,
            "text": extracted_text,
        },
    )


async def async_perform_stt_task(
    job_id: str, user_id: str, conversation_id: str, audio_data: str
) -> None:
    log.info("Performing STT.", job_id=job_id)
    async with ml_service_context() as ml_service:
        transcribed_text = await ml_service.transcribe_audio(audio_data)
    celery_app.send_task(
        "compress_text_task",
        kwargs={
            "job_id": job_id,
            "user_id": user_id,
            "conversation_id": conversation_id,
            "text": transcribed_text,
        },
    )


async def async_find_memory_task(
    job_id: str,
    user_id: str,
    conversation_id: str,
    user_query: str,
    original_text: str,
    detected_intents: List[str],
    was_info_stored: bool = False,
    remaining_query: Optional[str] = None,
) -> None:
    log.info("Finding relevant memories (RAG).", job_id=job_id, query=user_query[:50])
    async with ml_service_context() as ml_service, get_db_session() as session:
        query_vector = await ml_service.generate_embedding(user_query)
        retrieved_memories = await ml_service.query_memories(
            session=session,
            user_id=str(uuid.UUID(user_id)),
            query_embedding=query_vector,
            query_text=user_query,
            top_k=3,
        )
        retrieved_context = (
            [memory.content for memory in retrieved_memories if memory]
            if retrieved_memories
            else []
        )

    log.info(
        f"Found {len(retrieved_context)} memories. Chaining to synthesis.", job_id=job_id
    )
    celery_app.send_task(
        "synthesize_info_task",
        kwargs={
            "job_id": job_id,
            "user_id": user_id,
            "conversation_id": conversation_id,
            "user_query": original_text,
            "detected_intents": detected_intents,
            "context": retrieved_context,
            "was_info_stored": was_info_stored,
            "is_clarification_request": False,
            "conflicting_data": None,
            "remaining_query": remaining_query,
        },
    )


# ------------------------------------------------------------------------------
# Guarded rules for simple store/retrieve intent bucketing
# ------------------------------------------------------------------------------
GUARDED_STORE_KEYWORDS = [
    "remember",
    "don't forget",
    "recall that",
    "note this",
    "note down",
    "save this",
    "save that",
    "save it",
    "store this",
    "store that",
    "log this",
    "jot this",
    "jot down",
    "keep this",
    "keep note",
    "add to memory",
    "add this fact",
    "write this down",
    "write that down",
    "record this",
    "remember for later",
    "make a note",
    "bookmark this",
    "archive this",
    "update memory",
    "preserve this",
    "capture this",
    "keep track of this",
    "memorize this",
    "stash this",
    "hold on to this",
    "please remember",
    "i want you to remember",
    "can you remember",
    "commit this",
    "put this in memory",
    "store info",
    "keep in mind",
]

GUARDED_RETRIEVE_KEYWORDS = [
    "what did i say",
    "what do you remember",
    "remind me",
    "recall",
    "fetch",
    "look up",
    "retrieve",
    "get back",
    "do you remember",
    "show me what you stored",
    "bring up",
    "search your memory",
    "find in memory",
    "tell me what you know",
    "do you still remember",
    "get info",
    "show memory",
    "retrieve info",
    "look into memory",
    "remind",
    "recall information",
]

GUARDED_PATTERNS_STORE = [
    r"\b(can you|please)? ?(remember|save|store|log|jot|note|record|write|keep|hold)\b",
    r"\b(make|create|add) (?:a )?(note|memory|reminder)\b",
    r"\b(update|preserve|commit|stash)\b",
    r"\bkeep (this|that|in mind)\b",
]

GUARDED_PATTERNS_RETRIEVE = [
    r"\b(remind|recall|fetch|get|retrieve|look up|search|bring up)\b",
    r"\b(do you|can you)? ?remember\b",
    r"\b(show|tell) (me )?(what|which).*\b",
]


# ------------------------------------------------------------------------------
# Decomposition + Execution (with guarded rules)
# ------------------------------------------------------------------------------
async def async_execute_decomposition_plan_task(
    job_id: str, user_id: str, conversation_id: str, user_query: str
) -> None:
    log.info("Fast Path: Decomposing and executing simple plan.", job_id=job_id)
    sub_queries = _decompose_query(user_query)

    async with ml_service_context() as ml_service:
        execution_plan: List[Dict[str, Any]] = []
        for part in sub_queries:
            intent = None
            entities = None
            part_lower = part.lower()

            # Priority 1: explicit preference updates via keywords
            if any(
                keyword in part_lower
                for keyword in ["set your name", "call you", "you are jarvis"]
            ):
                intent = "update_user_preference"
                match = re.search(r"(?:is|as|to)\s+([A-Z][a-z]+)", part, re.IGNORECASE)
                if match:
                    entities = {"key": "assistant_persona", "value": match.group(1)}
                log.info(
                    "Keyword override triggered. Forced intent.",
                    intent=intent,
                    entities=entities,
                )

            # Priority 2: Guarded rules (store / retrieve)
            if not intent:
                if any(k in part_lower for k in GUARDED_STORE_KEYWORDS) or any(
                    re.search(p, part_lower) for p in GUARDED_PATTERNS_STORE
                ):
                    intent = "store_info"
                    log.info("Guarded rule triggered.", intent=intent, query_part=part)
                elif any(
                    k in part_lower for k in GUARDED_RETRIEVE_KEYWORDS
                ) or any(re.search(p, part_lower) for p in GUARDED_PATTERNS_RETRIEVE):
                    intent = "retrieve_info"
                    log.info("Guarded rule triggered.", intent=intent, query_part=part)

            # Priority 3: Fallback to NLU
            if not intent:
                nlu_result = await ml_service.determine_intent_and_entities(part)
                intent = nlu_result.get("labels", ["unknown"])[0]
                entities = nlu_result.get("entities")

                if intent == "ai_meta_info":
                    log.info(
                        "Handling generic 'ai_meta_info' intent with rule-based logic.",
                        query_part=part,
                    )
                    if any(k in part_lower for k in GUARDED_STORE_KEYWORDS):
                        intent = "store_info"
                    elif any(k in part_lower for k in GUARDED_RETRIEVE_KEYWORDS):
                        intent = "retrieve_info"
                    else:
                        intent = "retrieve_info"
                    log.info("Overrode 'ai_meta_info' intent.", new_intent=intent)

            execution_plan.append(
                {"query_part": part, "intent": intent, "entities": entities}
            )

    # Preference updates
    preference_updates = [
        step["entities"]
        for step in execution_plan
        if step["intent"] == "update_user_preference" and step.get("entities")
    ]
    if preference_updates:
        async with get_db_session() as session:
            db_service = RealDatabaseService(session)
            user_uuid = uuid.UUID(user_id)
            all_prefs_to_update: Dict[str, Any] = {}
            for prefs in preference_updates:
                key = prefs.get("key")
                value = prefs.get("value")
                if key and value:
                    all_prefs_to_update[key] = value

            if all_prefs_to_update:
                await db_service.update_user_settings(user_uuid, all_prefs_to_update)

        celery_app.send_task(
            "synthesize_info_task",
            kwargs={
                "job_id": job_id,
                "user_id": user_id,
                "conversation_id": conversation_id,
                "user_query": user_query,
                "detected_intents": ["update_user_preference"],
                "context": [],
                "was_info_stored": True,
                "conflicting_data": None,
            },
        )
        return

    # Retrieval + storage path
    retrieval_queries = [
        s["query_part"] for s in execution_plan if s["intent"] == "retrieve_info"
    ]
    storage_texts = [
        s["query_part"] for s in execution_plan if s["intent"] == "store_info"
    ]
    rag_context: List[str] = []
    was_info_stored = False

    if not retrieval_queries and not storage_texts:
        log.info(
            "Classifier returned non-retrieval intent. Verifying memory.", job_id=job_id
        )
        retrieved_context_on_fallback = await _verify_retrievable_context(
            user_query, user_id
        )
        if retrieved_context_on_fallback:
            log.info(
                "Memory verification successful! Overriding to 'retrieve_info'.",
                job_id=job_id,
            )
            rag_context = retrieved_context_on_fallback
            execution_plan[0]["intent"] = "retrieve_info"
            retrieval_queries.append(user_query)

    async with ml_service_context() as ml_service, get_db_session() as session:
        if storage_texts:
            was_info_stored = True
            for text in storage_texts:
                embedding = await ml_service.generate_embedding(text)
                await ml_service.add_memory(
                    session=session,
                    user_id=user_id,
                    conversation_id=conversation_id,
                    content=text,
                    embedding=embedding,
                )

        if retrieval_queries:
            combined_query = "\n".join(retrieval_queries)
            query_vector = await ml_service.generate_embedding(combined_query)
            retrieved_memories = await ml_service.query_memories(
                session=session,
                user_id=user_id,
                query_embedding=query_vector,
                query_text=combined_query,
                top_k=5,
            )
            rag_context.extend(
                [mem.content for mem in retrieved_memories if mem]
                if retrieved_memories
                else []
            )

    conflict_summary = _detect_conflicts(user_query, rag_context)

    celery_app.send_task(
        "synthesize_info_task",
        kwargs={
            "job_id": job_id,
            "user_id": user_id,
            "conversation_id": conversation_id,
            "user_query": user_query,
            "detected_intents": [s["intent"] for s in execution_plan],
            "context": rag_context,
            "was_info_stored": was_info_stored,
            "conflicting_data": conflict_summary,
        },
    )


# ------------------------------------------------------------------------------
# LLM-based execution plan
# ------------------------------------------------------------------------------
async def async_execute_llm_plan_task(
    job_id: str,
    user_id: str,
    conversation_id: str,
    original_query: str,
    execution_plan: List[Dict[str, Any]],
) -> None:
    log.info(
        "Robust Path: Executing LLM-generated plan on GPU.",
        job_id=job_id,
        plan=execution_plan,
    )
    step_results: Dict[int, Any] = {}
    intents_for_prompt: List[str] = []

    for step in sorted(execution_plan, key=lambda x: int(x["id"])):
        task_type = step.get("task")
        details = step.get("details")
        step_id = int(step.get("id"))
        intents_for_prompt.append(task_type)

        query_text = ""
        if isinstance(details, dict):
            query_text = (
                details.get("query") or details.get("details") or json.dumps(details)
            )
        elif isinstance(details, str):
            query_text = details

        async with ml_service_context() as ml_service, get_db_session() as session:
            if task_type == "retrieve_info":
                query_vector = await ml_service.generate_embedding(query_text)
                memories = await ml_service.query_memories(
                    session=session,
                    user_id=user_id,
                    query_embedding=query_vector,
                    query_text=query_text,
                    top_k=2,
                )
                step_results[step_id] = (
                    [mem.content for mem in memories] if memories else []
                )

            elif task_type == "store_info":
                embedding = await ml_service.generate_embedding(query_text)
                await ml_service.add_memory(
                    session=session,
                    user_id=user_id,
                    conversation_id=conversation_id,
                    content=query_text,
                    embedding=embedding,
                )
                step_results[step_id] = {"status": "stored"}

            elif task_type == "synthesize":
                final_rag_context: List[str] = []
                was_info_stored = False
                for dep_id in step.get("dependencies", []):
                    result = step_results.get(int(dep_id))
                    if result is None:
                        continue
                    if isinstance(result, list):
                        final_rag_context.extend(result)
                    if isinstance(result, dict) and result.get("status") == "stored":
                        was_info_stored = True

                celery_app.send_task(
                    "synthesize_info_task",
                    kwargs={
                        "job_id": job_id,
                        "user_id": user_id,
                        "conversation_id": conversation_id,
                        "user_query": original_query,
                        "detected_intents": intents_for_prompt,
                        "context": final_rag_context,
                        "was_info_stored": was_info_stored,
                    },
                )
                return


# ------------------------------------------------------------------------------
#  Async Synthesize Info Task (with ambiguity & clarification support)
# ------------------------------------------------------------------------------
async def async_synthesize_info_task(
    job_id: str,
    user_id: str,
    conversation_id: str,
    user_query: str,
    detected_intents: Optional[List[str]] = None,
    context: Optional[List[str]] = None,
    was_info_stored: bool = False,
    is_clarification_request: bool = False,
    conflicting_data: Optional[str] = None,
) -> None:
    detected_intents = detected_intents or []
    context = context or []

    # Step 1: handle conflicting memory first
    if conflicting_data and not is_clarification_request:
        clarification_prompt = (
            f"I have conflicting information. My records show: {conflicting_data} "
            "Which is correct?"
        )
        initial_message = "I found a conflict in my memory and need your help."
        await async_finalize_job_task(
            job_id,
            user_id,
            conversation_id,
            initial_message,
            follow_up_prompt=clarification_prompt,
        )
        return

    # Step 2: build the final synthesis prompt
    async with ml_service_context() as ml_service, get_redis_context() as redis_client, get_db_session() as session:
        prompt_builder = PromptBuilderService(
            db_session=session, redis_client=redis_client
        )
        final_prompt = await prompt_builder.build_final_prompt(
            user_id=user_id,
            conversation_id=conversation_id,
            user_query=user_query,
            detected_intents=detected_intents,
            rag_context=context,
            was_info_stored=was_info_stored,
            is_clarification_request=is_clarification_request,
            conflicting_data=conflicting_data,
        )
        final_response_obj = await ml_service.synthesize_response_from_context(
            final_prompt
        )
        response_str = final_response_obj.get("text", "I can help with that.")

        # Step 3: ambiguity detection
        follow_up: Optional[str] = None
        ambiguity_keywords = [
            "clarify",
            "which one",
            "do you mean",
            "conflicting",
            "specify",
            "more detail",
            "unclear",
            "ambiguous",
            "be more specific",
            "not sure",
            "unsure",
            "don't understand",
            "what exactly",
            "what do you mean",
            "elaborate",
            "expand",
            "need more info",
            "need more information",
            "need clarification",
            "could mean",
            "might mean",
            "not clear",
            "vague",
            "confusing",
            "hard to tell",
            "in what sense",
            "depends on",
            "multiple options",
            "different possibilities",
            "several choices",
            "which option",
            "which version",
            "not certain",
            "double meaning",
            "interpretation",
            "can you repeat",
            "say again",
            "rephrase",
            "explain better",
            "give context",
            "what context",
            "missing info",
            "need context",
            "repeat that",
            "say it differently",
        ]
        ambiguity_patterns = [
            r"\b(can you|could you|please)?\s*(clarify|explain|repeat|rephrase)\b",
            r"\bnot (clear|sure|certain)\b",
            r"\b(do you mean|which one|what exactly)\b",
            r"\b(more|missing) (info|information|details|context)\b",
            r"\b(vague|ambiguous|unclear)\b",
        ]

        keyword_hit = any(k in response_str.lower() for k in ambiguity_keywords)
        regex_hit = any(re.search(p, response_str.lower()) for p in ambiguity_patterns)

        if not is_clarification_request and (keyword_hit or regex_hit):
            # Preserve model’s phrasing as the clarification question
            follow_up = response_str
            response_str = "I need a bit more information to proceed."

        # Step 4: finalize job
        await async_finalize_job_task(
            job_id,
            user_id,
            conversation_id,
            response_str,
            follow_up_prompt=follow_up,
        )


# ==============================================================================
#  Celery Task Definitions (sync wrappers → persistent loop) — queue="gpu"
# ==============================================================================
@app.task(name="synthesize_info_task", base=ResilientTask, queue="gpu")
def synthesize_info_task(**kwargs) -> None:
    _run(async_synthesize_info_task(**kwargs))


@app.task(name="perform_ocr_task", base=ResilientTask, queue="gpu")
def perform_ocr_task(**kwargs) -> None:
    _run(async_perform_ocr_task(**kwargs))


@app.task(name="perform_stt_task", base=ResilientTask, queue="gpu")
def perform_stt_task(**kwargs) -> None:
    _run(async_perform_stt_task(**kwargs))


@app.task(name="find_memory_task", base=ResilientTask, queue="gpu")
def find_memory_task(**kwargs) -> None:
    _run(async_find_memory_task(**kwargs))


@app.task(name="execute_decomposition_plan_task", base=ResilientTask, queue="gpu")
def execute_decomposition_plan_task(**kwargs) -> None:
    _run(async_execute_decomposition_plan_task(**kwargs))


@app.task(name="execute_llm_plan_task", base=ResilientTask, queue="gpu")
def execute_llm_plan_task(**kwargs) -> None:
    _run(async_execute_llm_plan_task(**kwargs))
