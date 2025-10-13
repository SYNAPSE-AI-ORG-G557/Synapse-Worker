# FILE: src/services/real/real_ml.py
import os
import logging
import asyncio
import uuid
from typing import List, Dict, Any, Optional

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
import aiohttp
import torch
from sqlalchemy.orm import Session  # import for sync
import structlog

# --- Import services safe for ALL workers ---
from src.services.real.embedding_service import EmbeddingService
from src.services.real.llm_service import get_llm_service
from src.services.real.vector_store_service import RealVectorStoreService
from src.services.real.memory_cache_service import MemoryCacheService
from src.services.real.performance_monitor import performance_monitor
from src.db.models import MemoryEntity

logger = logging.getLogger(__name__)
log = structlog.get_logger(__name__)

# Check the environment variable to determine the worker type
WORKER_TYPE = os.environ.get("WORKER_TYPE", "cpu").lower()

# =====================================================================
# Mock Services for CPU Workers (lightweight placeholders)
# =====================================================================
class MockSummarizer:
    def summarize(self, text: str) -> str:
        # Return a lightweight truncated summary to avoid heavy model usage
        return text if len(text) <= 800 else (text[:800] + "…")

class MockRerankerService:
    async def rerank(self, query: str, items: list, top_k: int) -> list:
        logger.warning("Reranker is mocked on this worker. Returning top_k items without reranking.")
        return items[:top_k]

class MockOCRService:
    async def extract_text_from_image(self, image_data: str) -> str:
        logger.warning("OCR service is mocked on this worker.")
        return "Mocked OCR Result: Text from image."

class MockSTTService:
    async def transcribe_audio(self, audio_data: str) -> str:
        logger.warning("STT service is mocked on this worker.")
        return "Mocked STT Result: Speech has been transcribed."

class RealMLService:
    """
    This is the central hub for all ML services.
    All models are now PRE-LOADED during initialization based on worker type.
    """
    def __init__(self, device: str = "cpu", **kwargs):
        logger.info(f"--- RealMLService Initializing for WORKER_TYPE: {WORKER_TYPE} ---")
        
        # --- Services for ALL workers ---
        self.compression_service = MockSummarizer()
        self.embedding_service = EmbeddingService(device=device)
        self.llm_service = get_llm_service()
        self.vector_store_service = RealVectorStoreService()
        self.memory_cache_service = MemoryCacheService()
        
        # --- Placeholders (will be real on GPU, mocks on CPU) ---
        self.reranker_service = None
        self.ocr_service = None
        self.stt_service = None
        
        # --- Use mocked services for all workers (reranker disabled) ---
        logger.info("--- Using mocked services for all workers (reranker disabled) ---")
        self.reranker_service = MockRerankerService()
        self.ocr_service = MockOCRService()
        self.stt_service = MockSTTService()

        self.http_session: Optional[aiohttp.ClientSession] = None
        logger.info("--- RealMLService Sync Init Complete ---")

    # --- Standard async context management ---
    
    async def __aenter__(self):
        if not self.http_session or self.http_session.closed:
            self.http_session = aiohttp.ClientSession()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.http_session and not self.http_session.closed:
            await self.http_session.close()

    # --- Methods that use the services ---

    async def extract_text_from_image(self, image_data: str) -> str:
        return await self.ocr_service.extract_text_from_image(image_data)

    async def transcribe_audio(self, audio_data: str) -> str:
        return await self.stt_service.transcribe_audio(audio_data)
        
    async def add_memory(self, session: AsyncSession, user_id: str, conversation_id: str, content: str, embedding: list):
        new_memory = MemoryEntity(user_id=uuid.UUID(user_id), conversation_id=uuid.UUID(conversation_id), content=content, embedding=embedding)
        session.add(new_memory)
        await session.commit()
        await session.refresh(new_memory)
        
        metadata = {
            "user_id": user_id, 
            "conversation_id": conversation_id, 
            "content": content,
            "created_at": new_memory.created_at.isoformat()
        }
        
        # Store in vector database
        await self.vector_store_service.add_document_to_memory(doc_id=new_memory.uuid, embedding=embedding, metadata=metadata)
        
        # Cache in Redis for fast retrieval
        memory_data = {
            "uuid": str(new_memory.uuid),
            "user_id": user_id,
            "conversation_id": conversation_id,
            "content": content,
            "embedding": embedding,
            "created_at": new_memory.created_at.isoformat(),
            "updated_at": new_memory.updated_at.isoformat(),
            "access_count": new_memory.access_count,
            "importance_score": new_memory.importance_score
        }
        await self.memory_cache_service.cache_memory(str(new_memory.uuid), memory_data)
        
        # Cache the embedding separately for reuse
        await self.memory_cache_service.cache_embedding(content, embedding)
        
        log.info("Memory added and cached", memory_id=str(new_memory.uuid), user_id=user_id)

    async def query_memories(
        self, 
        session: AsyncSession, 
        user_id: str, 
        query_embedding: list, 
        query_text: str,
        top_k: int = 5,
        rerank_multiplier: int = 5
    ) -> List[MemoryEntity]:
        
        # Check Redis cache first for frequently accessed memories
        cached_memory_ids = await self.memory_cache_service.get_user_memory_ids(user_id)
        if cached_memory_ids:
            log.info("Found cached memory IDs", user_id=user_id, count=len(cached_memory_ids))
        
        # --- HIGH ACCURACY PATH (GPU WORKER) ---
        if WORKER_TYPE == "gpu":
            log.info("GPU Path: Performing two-stage recall and rerank.")
            recall_k = top_k * rerank_multiplier
            similar_results = await self.vector_store_service.query_similar_documents(
                embedding=query_embedding, top_k=recall_k,
                metadata_filter={"must": [{"key": "user_id", "match": {"value": str(user_id)}}]}
            )
            if not similar_results: return []

            reranked_results = await self.reranker_service.rerank(
                query=query_text, items=similar_results, top_k=top_k
            )
            if not reranked_results: return []
            memory_ids = [uuid.UUID(result["id"]) for result in reranked_results]

        # --- HIGH SPEED PATH (CPU WORKER) ---
        else:
            log.info("CPU Path: Performing fast single-stage vector search.")
            similar_results = await self.vector_store_service.query_similar_documents(
                embedding=query_embedding, top_k=top_k,
                metadata_filter={"must": [{"key": "user_id", "match": {"value": str(user_id)}}]}
            )
            if not similar_results: return []
            # For CPU we may still pass through the mock reranker to keep API uniform
            reranked_results = await self.reranker_service.rerank(
                query=query_text, items=similar_results, top_k=top_k
            )
            memory_ids = [uuid.UUID(result["id"]) for result in reranked_results]

        # HYDRATE: Try to get from cache first, then database
        ordered_memories = []
        uncached_ids = []
        
        for memory_id in memory_ids:
            # Try cache first
            cached_memory = await self.memory_cache_service.get_cached_memory(str(memory_id))
            if cached_memory:
                # Convert cached data back to MemoryEntity-like object
                memory_entity = MemoryEntity(
                    uuid=uuid.UUID(cached_memory["uuid"]),
                    user_id=uuid.UUID(cached_memory["user_id"]),
                    conversation_id=uuid.UUID(cached_memory["conversation_id"]) if cached_memory.get("conversation_id") else None,
                    content=cached_memory["content"],
                    embedding=cached_memory["embedding"],
                    access_count=cached_memory.get("access_count", 0),
                    importance_score=cached_memory.get("importance_score")
                )
                ordered_memories.append(memory_entity)
                log.debug("Retrieved memory from cache", memory_id=str(memory_id))
            else:
                uncached_ids.append(memory_id)
        
        # Fetch uncached memories from database
        if uncached_ids:
            stmt = select(MemoryEntity).where(MemoryEntity.uuid.in_(uncached_ids))
            result = await session.execute(stmt)
            db_results = {mem.uuid: mem for mem in result.scalars().all()}
            
            # Cache the database results
            for memory_id in uncached_ids:
                if memory_id in db_results:
                    memory = db_results[memory_id]
                    memory_data = {
                        "uuid": str(memory.uuid),
                        "user_id": str(memory.user_id),
                        "conversation_id": str(memory.conversation_id) if memory.conversation_id else None,
                        "content": memory.content,
                        "embedding": memory.embedding,
                        "created_at": memory.created_at.isoformat(),
                        "updated_at": memory.updated_at.isoformat(),
                        "access_count": memory.access_count,
                        "importance_score": memory.importance_score
                    }
                    await self.memory_cache_service.cache_memory(str(memory_id), memory_data)
                    ordered_memories.append(memory)
                    log.debug("Retrieved and cached memory from database", memory_id=str(memory_id))
        
        # Update access counts for retrieved memories
        for memory in ordered_memories:
            memory.access_count += 1
        
        log.info("Memory query completed", 
                total_results=len(ordered_memories), 
                cached_count=len(ordered_memories) - len(uncached_ids),
                db_count=len(uncached_ids))
        
        return ordered_memories
    
    async def query_memories_with_monitoring(
        self, 
        session: AsyncSession, 
        user_id: str, 
        query_embedding: list, 
        query_text: str,
        top_k: int = 5,
        rerank_multiplier: int = 5
    ) -> List[MemoryEntity]:
        """Query memories with performance monitoring."""
        return await performance_monitor.time_async_operation(
            "query_memories",
            self.query_memories(session, user_id, query_embedding, query_text, top_k, rerank_multiplier)
        )

    def query_memories_sync(self, session, user_id, query_embedding, conversation_id=None, top_k=5) -> list:
        """Synchronous path for CPU celery workers using sync Session and pgvector."""
        logger.info("Running sync memory search.")
        metadata_filter = {}
        if conversation_id:
            metadata_filter['conversation_id'] = conversation_id
        similar_results = self.vector_store_service.query_similar_documents_sync(
            session=session,
            user_id=user_id,
            embedding=query_embedding,
            top_k=top_k,
            metadata_filter=metadata_filter or None
        )
        return similar_results

    async def compress_input_text(self, text: str) -> str:
        return await asyncio.to_thread(self.compression_service.summarize, text)

    async def synthesize_response_from_context(self, final_prompt: str) -> Dict[str, Any]:
        return await self.llm_service.generate_response(prompt=final_prompt, context_chunks=[])

    async def generate_embedding(self, text: str) -> List[float]:
        return await performance_monitor.time_async_operation(
            "generate_embedding",
            self.embedding_service.generate_embedding(text)
        )

    def generate_embedding_sync(self, text: str) -> List[float]:
        """Synchronous embedding generation for CPU Celery sync tasks."""
        array = self.embedding_service._run_inference(text)
        return array.tolist() if hasattr(array, 'tolist') else list(array)