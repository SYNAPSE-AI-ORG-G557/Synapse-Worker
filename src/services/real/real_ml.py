# FILE: src/services/real/real_ml.py

import os
import logging
import asyncio
import uuid
from typing import List, Dict, Any, Optional

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
import aiohttp

# Import your services and models
from src.services.real.summarization_service import UltimateExtractiveSummarizer
from src.services.real.llm_service import get_llm_service, LLMService
from src.services.mocks.ocr_service_mock import OCRServiceMock
from src.services.mocks.stt_service_mock import STTServiceMock
from src.services.real.nlu_service import RealNLUService
from src.services.real.embedding_service import EmbeddingService
from src.services.real.vector_store_service import RealVectorStoreService
from src.db.models import MemoryEntity

logger = logging.getLogger(__name__)

class RealMLService:
    def __init__(self, device: str = "cpu", **kwargs):
        logger.info("--- RealMLService Initializing ---")
        # Synchronous initializations
        self.compression_service = UltimateExtractiveSummarizer()
        self.ocr_service = OCRServiceMock()
        self.stt_service = STTServiceMock()
        self.nlu_service = RealNLUService(checkpoint_path="/code/models/best_package.zip", device="cpu")
        self.embedding_service = EmbeddingService(device=device)
        self.llm_service = get_llm_service()
        self.vector_store_service = RealVectorStoreService()
        
        # Async resource placeholder
        self.http_session: Optional[aiohttp.ClientSession] = None
        
        logger.info("--- RealMLService Sync Init Complete ---")

    async def __aenter__(self):
        """Initializes short-lived async resources."""
        if not self.http_session or self.http_session.closed:
            self.http_session = aiohttp.ClientSession()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Cleans up short-lived async resources."""
        # Clean up the aiohttp session as it's good practice per-request.
        if self.http_session and not self.http_session.closed:
            await self.http_session.close()

        # ❌ BUG: We were closing the long-lived Qdrant connection here.
        # await self.vector_store_service.close()
        
        # ✅ FIX: Do NOT close the vector_store_service. It's a long-lived client
        # that should persist for the entire life of the worker process.
        pass

    # --- RAG methods with correct separation of concerns ---

    async def add_memory(self, session: AsyncSession, user_id: str, conversation_id: str, content: str, embedding: list):
        """
        Step 1: Save the memory's text content to the PostgreSQL database.
        """
        new_memory = MemoryEntity(
            user_id=uuid.UUID(user_id),
            conversation_id=uuid.UUID(conversation_id),
            content=content,
            embedding=embedding
        )
        session.add(new_memory)
        await session.commit()
        await session.refresh(new_memory)

        """
        Step 2: Add the memory's vector to the Qdrant vector database.
        """
        metadata = {"user_id": user_id, "conversation_id": conversation_id, "content": content}
        await self.vector_store_service.add_document_to_memory(doc_id=new_memory.uuid, embedding=embedding, metadata=metadata)

    async def query_memories(self, session: AsyncSession, user_id: str, query_embedding: list, top_k: int = 5) -> List[MemoryEntity]:
        """
        Step 1: Query Qdrant to get the IDs of the most similar vectors for the user.
        """
        similar_results = await self.vector_store_service.query_similar_documents(
            embedding=query_embedding, 
            top_k=top_k,
            metadata_filter={"must": [{"key": "user_id", "match": {"value": user_id}}]}
        )
        
        if not similar_results:
            return []

        """
        Step 2: Use the IDs from Qdrant to retrieve the full MemoryEntity objects from PostgreSQL.
        """
        memory_ids = [uuid.UUID(result["id"]) for result in similar_results]
        stmt = select(MemoryEntity).where(MemoryEntity.uuid.in_(memory_ids))
        result = await session.execute(stmt)
        return result.scalars().all()

    # --- Other async methods ---

    async def compress_input_text(self, text: str) -> str:
        return await asyncio.to_thread(self.compression_service.summarize, text)

    async def extract_text_from_image(self, image_data: str) -> str:
        return await self.ocr_service.extract_text_from_image(image_data)

    async def transcribe_audio(self, audio_data: str) -> str:
        return await self.stt_service.transcribe_audio(audio_data)

    async def determine_intent_and_entities(self, text: str) -> Dict[str, Any]:
        return await self.nlu_service.determine_intent_and_entities(text)

    async def synthesize_response_from_context(self, final_prompt: str) -> Dict[str, Any]:
        return await self.llm_service.generate_response(prompt=final_prompt, context_chunks=[])

    async def generate_embedding(self, text: str) -> List[float]:
        return await self.embedding_service.generate_embedding(text)