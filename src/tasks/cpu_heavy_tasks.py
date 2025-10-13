# src/tasks/cpu_heavy_tasks.py
from __future__ import annotations

import uuid
import json
import re
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import select, update

from src.worker import app, ResilientTask
from src.services.cpu_main_service import ml_service_context
from src.db.models import ConversationSummary, ChatMessage, Conversation
from src.db.session_manager import get_db_session
from src.worker import app as celery_app
from src.tasks.cpu_light_tasks import async_finalize_job_task
from src.tasks.loop import run as _run  # ✅ persistent loop runner
import structlog

log = structlog.get_logger(__name__)


# ==============================================================================
#  Async Core Logic Functions
# ==============================================================================
# async_generate_title_task and async_save_memory_task moved to gpu_heavy_tasks.py
# CPU workers should not handle ML operations


async def async_summarize_conversation_task(
    conversation_id_str: str, user_id_str: str
) -> None:
    conversation_id, user_id = uuid.UUID(conversation_id_str), uuid.UUID(user_id_str)
    async with ml_service_context() as ml_service, get_db_session() as session:
        summary_result = await session.execute(
            select(ConversationSummary).where(
                ConversationSummary.conversation_id == conversation_id
            )
        )
        summary_obj = summary_result.scalars().first()
        last_update_time = (
            summary_obj.updated_at
            if summary_obj
            else datetime.min.replace(tzinfo=timezone.utc)
        )

        messages_result = await session.execute(
            select(ChatMessage)
            .where(
                ChatMessage.conversation_id == conversation_id,
                ChatMessage.created_at > last_update_time,
            )
            .order_by(ChatMessage.created_at)
        )
        new_messages = messages_result.scalars().all()
        if not new_messages:
            return

        new_transcript = "\n".join(
            [f"{msg.role}: {msg.content}" for msg in new_messages]
        )
        current_summary = summary_obj.summary if summary_obj else ""
        new_summary_text = await ml_service.compress_input_text(
            f"Current summary:\n{current_summary}\n\nNew messages:\n{new_transcript}"
        )

        if summary_obj:
            summary_obj.summary = new_summary_text
        else:
            session.add(
                ConversationSummary(
                    conversation_id=conversation_id,
                    user_id=user_id,
                    summary=new_summary_text,
                )
            )
        await session.commit()


async def async_generate_llm_plan_task(
    job_id: str, user_id: str, conversation_id: str, user_query: str
) -> None:
    async with ml_service_context() as ml_service:
        if len(user_query.split()) > 400:
            user_query = await ml_service.compress_input_text(user_query)

        planning_prompt = (
            'Analyze the following request and convert it into a machine-readable '
            'JSON object with a "plan" array of steps (id, task, details, dependencies). '
            'The final step must be "synthesize". '
            f'Request: "{user_query}" JSON Plan:'
        )
        plan_response = await ml_service.llm_service.generate_response(
            prompt=planning_prompt, context_chunks=[]
        )

        try:
            plan_text = plan_response.get("text", "{}")
            clean_json_text = re.search(r"\{.*\}", plan_text, re.DOTALL).group(0)
            execution_plan = json.loads(clean_json_text).get("plan", [])
        except (json.JSONDecodeError, AttributeError):
            execution_plan = []

        if not execution_plan:
            await async_finalize_job_task(
                job_id,
                user_id,
                conversation_id,
                "I had trouble understanding that complex request. Could you simplify it?",
            )
            return

    celery_app.send_task(
        "execute_llm_plan_task",
        kwargs={
            "job_id": job_id,
            "user_id": user_id,
            "conversation_id": conversation_id,
            "original_query": user_query,
            "execution_plan": execution_plan,
        },
    )


# ==============================================================================
#  Celery Task Definitions (sync wrappers → persistent loop)
# ==============================================================================
# generate_title_task and save_memory_task moved to gpu_heavy_tasks.py


@app.task(name="summarize_conversation_task", ignore_result=True, base=ResilientTask)
def summarize_conversation_task(conversation_id_str: str, user_id_str: str) -> None:
    _run(async_summarize_conversation_task(conversation_id_str, user_id_str))


@app.task(name="generate_llm_plan_task", base=ResilientTask)
def generate_llm_plan_task(**kwargs) -> None:
    _run(async_generate_llm_plan_task(**kwargs))
