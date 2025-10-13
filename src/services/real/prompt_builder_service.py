# FILE: src/services/real/prompt_builder_service.py

import uuid
import json
import asyncio
from typing import Optional, List, Dict, Any
from jinja2 import Environment, FileSystemLoader
from sqlalchemy.ext.asyncio import AsyncSession
import redis.asyncio as redis
from sqlalchemy import select
from src.db.models import User
from src.db.models import User, ConversationSummary
from src.services.real.redis_service import RealRedisService


class PromptBuilderService:
    """
    The Synapse Personalization Engine. It gathers all necessary context from
    Redis (Short-Term Memory) and PostgreSQL (User Profile) to render
    a dynamic, personalized prompt for the LLM.
    """
    def __init__(self, db_session: AsyncSession, redis_client: redis.Redis, template_dir: str = "src/templates"):
        self._db_session = db_session
        self._redis_client = redis_client
        self._jinja_env = Environment(
            loader=FileSystemLoader(template_dir),
            autoescape=True,
            trim_blocks=True,
            lstrip_blocks=True
        )
        self.redis_service = RealRedisService(self._redis_client)

    async def _get_user_profile_from_db(self, user_id: uuid.UUID) -> Dict[str, Any]:
        """
        Fetches the user's canonical profile and settings from PostgreSQL.
        This provides stable, long-term personalization data.
        """
        user = await self._db_session.get(User, user_id)
        if not user:
            return {"dossier": {}, "settings": {}, "profile": {}}

        return {
            "dossier": {"name": user.full_name or "Valued User"},
            "settings": user.settings or {},
            "profile": {
                "interests": (user.settings or {}).get("interests",),
                "communication_style": (user.settings or {}).get("communication_style", "neutral")
            }
        }

    async def _get_hybrid_conversation_context(self, conversation_id: uuid.UUID) -> str:
        """
        Constructs the hybrid memory context by fetching the long-term summary
        from PostgreSQL and the recent message history from Redis.
        """
        # Fetch summary from PostgreSQL
        summary_stmt = select(ConversationSummary.summary).where(ConversationSummary.conversation_id == conversation_id)
        summary_result = await self._db_session.execute(summary_stmt)
        summary = summary_result.scalars().first()
        
        # Fetch recent history from Redis
        recent_history = await self.redis_service.get_recent_history(conversation_id, limit=10)
        
        context_parts = []
        if summary:
            context_parts.append("--- Start of Long-Term Summary ---")
            context_parts.append(summary)
            context_parts.append("--- End of Long-Term Summary ---\n")

        if recent_history:
            context_parts.append("--- Start of Recent Messages ---")
            for msg in recent_history:
                role = msg.get('role', 'Unknown')
                content = msg.get('content', '')
                # Debug logging to see what's in the conversation history
                print(f"DEBUG: Conversation history message - Role: {role}, Content: {content[:50]}...")
                context_parts.append(f"{role.capitalize()}: {content}")
            context_parts.append("--- End of Recent Messages ---")
        
        if not context_parts:
            return "This is the beginning of a new conversation."

        return "\n".join(context_parts)

    async def _get_recent_history_from_redis(self, conversation_id: uuid.UUID, limit: int = 5) -> str:
        """
        Fetches the last N messages from Redis to provide fast, short-term memory.
        """
        history_key = f"history:{conversation_id}"
        # Using LRANGE to get the most recent messages from a Redis List
        recent_messages_json = await self._redis_client.lrange(history_key, -limit, -1)
        
        if not recent_messages_json:
            return ""

        history_lines = []
        for msg_json in recent_messages_json:
            try:
                msg = json.loads(msg_json)
                history_lines.append(f"- {msg.get('role', 'Unknown').capitalize()}: {msg.get('content', '')}")
            except (json.JSONDecodeError, TypeError):
                history_lines.append(f"- Unknown: {msg_json}")
        
        return "\n".join(history_lines)
    
    async def build_final_prompt(
        self,
        user_id: str,
        conversation_id: str,
        user_query: str,
        detected_intents: List[str],
        rag_context: Optional[List[str]] = None,
        was_info_stored: bool = False, # ✅ FIX: Accept the new argument
        is_clarification_request: bool = False,
        conflicting_data: Optional[str] = None
    ) -> str:
        """
        Assembles all data components and renders the final, comprehensive prompt.
        """
        user_uuid = uuid.UUID(user_id)
        convo_uuid = uuid.UUID(conversation_id)

        # Gather data sequentially
        user_data = await self._get_user_profile_from_db(user_uuid)
        conversation_context = await self._get_hybrid_conversation_context(convo_uuid)
        
        context_str = "\n---\n".join(rag_context) if rag_context else ""
        template = self._jinja_env.get_template("synthesis_prompt.jinja2")
        
        prompt_data = {
            "user_settings": user_data["settings"],
            "user_dossier": user_data["dossier"],
            "user_profile": user_data["profile"],
            "conversation_history": conversation_context,
            "rag_context": context_str,
            "user_query": user_query,
            "detected_intents": detected_intents,
            "was_info_stored": was_info_stored, # ✅ FIX: Pass the flag to the template
            "is_clarification_request": is_clarification_request,
            "conflicting_data": conflicting_data,
            "user_sentiment": None
        }
        
        return template.render(prompt_data)
    
    async def build_simple_greeting_prompt(self) -> str:
        """
        Builds a simple greeting prompt for basic greetings like "hi", "hello", etc.
        """
        template = self._jinja_env.get_template("simple_greeting.jinja2")
        return template.render()