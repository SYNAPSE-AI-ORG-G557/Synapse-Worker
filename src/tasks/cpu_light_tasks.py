# src/tasks/cpu_light_tasks.py
from __future__ import annotations

import uuid
import re
from typing import Optional, List

from src.worker import app, ResilientTask
from src.schemas.job import JobCreate, JobStateEnum
from src.schemas.websocket import WSClarificationRequest
from src.db.session_manager import get_db_session
from src.core.redis_client import get_redis_context
from src.services.real.db_service import RealDatabaseService
from src.services.real.redis_service import RealRedisService
from src.services.main_service import ml_service_context
from src.worker import app as celery_app
from src.tasks.loop import run as _run  # ✅ persistent loop runner
import structlog

log = structlog.get_logger(__name__)


# ==============================================================================
#  Async Core Logic Functions
# ==============================================================================
async def async_route_input_task(
    job_id: str,
    user_id: str,
    job_in_dict: dict,
    conversation_id: str,
    is_personalization_enabled: bool,
) -> None:
    job_uuid = uuid.UUID(job_id)
    job_in = JobCreate.model_validate(job_in_dict)

    async with get_redis_context() as redis_client, get_db_session() as session:
        db_service = RealDatabaseService(session)
        redis_service = RealRedisService(redis_client)
        await db_service.update_job_status(job_uuid, JobStateEnum.PROCESSING)
        await redis_service.publish_job_update(
            job_uuid, {"status": JobStateEnum.PROCESSING.value, "user_id": user_id}
        )

    if is_personalization_enabled:
        celery_app.send_task(
            "compress_text_task",
            kwargs={
                "job_id": job_id,
                "user_id": user_id,
                "conversation_id": conversation_id,
                "text": job_in.input_data,
            },
        )
    else:
        celery_app.send_task(
            "direct_llm_task",
            kwargs={
                "job_id": job_id,
                "user_id": user_id,
                "conversation_id": conversation_id,
                "user_query": job_in.input_data,
            },
        )


async def async_direct_llm_task(
    job_id: str, user_id: str, conversation_id: str, user_query: str
) -> None:
    celery_app.send_task(
        "synthesize_info_task",
        kwargs={
            "job_id": job_id,
            "user_id": user_id,
            "conversation_id": conversation_id,
            "user_query": user_query,
            "detected_intents": [],
            "context": [],
            "was_info_stored": False,
            "is_clarification_request": False,
            "conflicting_data": None,
        },
    )


def _decompose_query(text: str) -> List[str]:
    sentences = re.split(r"([.!?])", text)
    sentences = ["".join(i) for i in zip(sentences[0::2], sentences[1::2])]
    final_queries: List[str] = []
    for sentence in sentences:
        sub_queries = re.split(
            r"\s+(?:and then|and also|and|then|also|after that)\s+",
            sentence,
            flags=re.IGNORECASE,
        )
        final_queries.extend([q.strip() for q in sub_queries if q.strip()])
    return final_queries if final_queries else [text]


def _detect_conflicts(query: str, context: List[str]) -> Optional[str]:
    if "lead engineer" in query.lower():
        names = {
            m.group(1)
            for doc in context
            for p in [re.compile(r"is ([A-Z][a-z]+)"), re.compile(r"([A-Z][a-z]+) is now")]
            for m in p.finditer(doc)
            if m
        }
        if len(names) > 1:
            return f"Conflicting lead engineer names found: {', '.join(sorted(list(names)))}."
    return None


async def _verify_retrievable_context(query: str, user_id: str) -> List[str]:
    async with ml_service_context() as ml_service, get_db_session() as session:
        query_vector = await ml_service.generate_embedding(query)
        retrieved_memories = await ml_service.query_memories(
            session=session,
            user_id=user_id,
            query_embedding=query_vector,
            query_text=query,
            top_k=3,
        )
        return [mem.content for mem in retrieved_memories if mem] if retrieved_memories else []


async def async_determine_intent_task(
    job_id: str, user_id: str, conversation_id: str, compressed_text: str, original_text: str
) -> None:
    COMPLEXITY_THRESHOLD_WORDS = 30
    word_count = len(original_text.split())

    if word_count > COMPLEXITY_THRESHOLD_WORDS:
        celery_app.send_task(
            "generate_llm_plan_task",
            kwargs={
                "job_id": job_id,
                "user_id": user_id,
                "conversation_id": conversation_id,
                "user_query": original_text,
            },
        )
    else:
        celery_app.send_task(
            "execute_decomposition_plan_task",
            kwargs={
                "job_id": job_id,
                "user_id": user_id,
                "conversation_id": conversation_id,
                "user_query": original_text,
            },
        )


async def async_resume_with_clarification_task(
    job_id: str, user_id: str, user_response: str
) -> None:
    log.info(
        "Resuming workflow with clarification.",
        job_id=job_id,
        user_response=user_response,
    )

    async with get_redis_context() as redis_client:
        redis_service = RealRedisService(redis_client)
        job_state = await redis_service.get_job_state(uuid.UUID(job_id))
        conversation_id = job_state.get("conversation_id") if job_state else None
        clarification_request_data = (
            job_state.get("clarification_request") if job_state else None
        )

    if not conversation_id:
        log.error(
            "Could not find conversation_id in job state. Cannot proceed.", job_id=job_id
        )
        await async_finalize_job_task(
            job_id,
            user_id,
            conversation_id_str=None,
            final_response="I'm sorry, a critical error occurred and I lost the context of our conversation.",
        )
        return

    if "no" in user_response.lower():
        await async_finalize_job_task(
            job_id, user_id, conversation_id, "Okay, cancelling the rest of the plan."
        )
        return

    if clarification_request_data:
        original_query = clarification_request_data.get("query_text", user_response)
        celery_app.send_task(
            "synthesize_info_task",
            kwargs={
                "job_id": job_id,
                "user_id": user_id,
                "conversation_id": conversation_id,
                "user_query": original_query,
                "detected_intents": [],
                "context": [
                    f"Regarding the previous question, the user clarified: '{user_response}'"
                ],
                "was_info_stored": False,
                "is_clarification_request": True,
                "conflicting_data": None,
            },
        )


async def async_finalize_job_task(
    job_id_str: str,
    user_id_str: str,
    conversation_id_str: Optional[str],
    final_response: str,
    follow_up_prompt: Optional[str] = None,
) -> None:
    job_id, user_id = uuid.UUID(job_id_str), uuid.UUID(user_id_str)
    conversation_id = None
    if conversation_id_str:
        try:
            conversation_id = uuid.UUID(conversation_id_str)
        except (ValueError, TypeError):
            conversation_id = None

    async with get_redis_context() as redis_client, get_db_session() as session:
        db_service = RealDatabaseService(session)
        redis_service = RealRedisService(redis_client)

        if follow_up_prompt:
            clarification_request = WSClarificationRequest(
                job_id=job_id,
                query_text=follow_up_prompt,
                options=["Yes, proceed.", "No, stop here."],
            )

            # Save job state for resume
            job_state_to_save = {
                "clarification_request": clarification_request.model_dump(mode="json"),
                "conversation_id": conversation_id_str,
            }
            await redis_service.set_job_state(str(job_id), job_state_to_save)

            update_payload = {
                "status": JobStateEnum.AWAITING_CLARIFICATION.value,
                "initial_response": final_response,
                "clarification_request": clarification_request.model_dump(mode="json"),
                "user_id": user_id_str,
            }
            await db_service.update_job_status(
                job_id, JobStateEnum.AWAITING_CLARIFICATION, result=update_payload
            )
            await redis_service.publish_job_update(job_id, update_payload)
            log.info(
                "Job paused for confirmation. Conversation context saved.",
                job_id=job_id_str,
            )
        else:
            result_payload = {"response": final_response, "follow_up_prompt": None}
            if conversation_id:
                await db_service.add_chat_message(
                    user_id=user_id,
                    conversation_id=conversation_id,
                    role="assistant",
                    content=final_response,
                    job_id=job_id,
                )
                await redis_service.add_message_to_history(
                    conversation_id=str(conversation_id),
                    message={"role": "assistant", "content": final_response},
                )

            await db_service.update_job_status(
                job_id, JobStateEnum.COMPLETED, result=result_payload
            )
            await redis_service.publish_job_update(
                job_id,
                {
                    "status": JobStateEnum.COMPLETED.value,
                    "result": result_payload,
                    "user_id": user_id_str,
                },
            )


# ==============================================================================
#  Celery Task Definitions (sync wrappers → persistent loop)
# ==============================================================================
@app.task(name="determine_intent_task", base=ResilientTask)
def determine_intent_task(
    job_id: str, user_id: str, conversation_id: str, compressed_text: str, original_text: str
) -> None:
    _run(
        async_determine_intent_task(
            job_id, user_id, conversation_id, compressed_text, original_text
        )
    )


@app.task(name="route_input_task", base=ResilientTask)
def route_input_task(
    job_id: str, user_id: str, job_in_dict: dict, conversation_id: str, is_personalization_enabled: bool
) -> None:
    _run(
        async_route_input_task(
            job_id, user_id, job_in_dict, conversation_id, is_personalization_enabled
        )
    )


@app.task(name="resume_with_clarification_task", base=ResilientTask)
def resume_with_clarification_task(job_id: str, user_id: str, user_response: str) -> None:
    _run(async_resume_with_clarification_task(job_id, user_id, user_response))


@app.task(name="direct_llm_task", base=ResilientTask)
def direct_llm_task(**kwargs) -> None:
    _run(async_direct_llm_task(**kwargs))
