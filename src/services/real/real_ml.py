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

# --- Import services safe for ALL workers ---
from src.services.real.summarization_service import UltimateExtractiveSummarizer
from src.services.real.nlu_service import RealNLUService
from src.services.real.embedding_service import EmbeddingService
from src.services.real.llm_service import get_llm_service
from src.services.real.vector_store_service import RealVectorStoreService
from src.services.real.reranker_service import RerankerService
from src.db.models import MemoryEntity

logger = logging.getLogger(__name__)

# Check the environment variable to determine the worker type
WORKER_TYPE = os.environ.get("WORKER_TYPE", "cpu")

class RealMLService:
    """
    This is the central hub for all ML services.
    All models are now PRE-LOADED during initialization based on worker type.
    """
    def __init__(self, device: str = "cpu", **kwargs):
        logger.info(f"--- RealMLService Initializing for WORKER_TYPE: {WORKER_TYPE} ---")
        
        # --- Services for ALL workers ---
        self.compression_service = UltimateExtractiveSummarizer()
        self.nlu_service = RealNLUService(
            intent_checkpoint_path="/code/models/intent.zip",
            entity_checkpoint_path="/code/models/entity.zip",
            device="cpu"  # NLU is lightweight, can run on CPU
        )
        self.embedding_service = EmbeddingService(device=device)
        self.llm_service = get_llm_service()
        self.vector_store_service = RealVectorStoreService()
        
        # --- Placeholders for heavy services ---
        self.reranker_service = None # Default to None for CPU workers
        self.ocr_service = None
        self.stt_service = None
        
        # --- Conditionally pre-load heavy services ONLY on GPU workers ---
        if WORKER_TYPE == "gpu":
            logger.info("--- GPU worker detected. Pre-loading heavy services (OCR/STT/Reranker)... ---")
            # These imports are now safely inside the conditional block
            from src.services.real.ocr_service_real import RealOCRService
            from src.services.real.stt_service_real import RealSTTService
            self.reranker_service = RerankerService(device="cuda") 
            self.ocr_service = RealOCRService()
            self.stt_service = RealSTTService()
            logger.info("--- Heavy services loaded. ---")
        else:
            logger.info("--- CPU worker detected. Skipping heavy service loading. ---")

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
        if not self.ocr_service:
            raise RuntimeError("OCR service is not available on this worker type (expected GPU worker).")
        return await self.ocr_service.extract_text_from_image(image_data)

    async def transcribe_audio(self, audio_data: str) -> str:
        if not self.stt_service:
            raise RuntimeError("STT service is not available on this worker type (expected GPU worker).")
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
        await self.vector_store_service.add_document_to_memory(doc_id=new_memory.uuid, embedding=embedding, metadata=metadata)

    async def query_memories(
        self, 
        session: AsyncSession, 
        user_id: str, 
        query_embedding: list, 
        query_text: str,
        top_k: int = 5,
        rerank_multiplier: int = 5
    ) -> List[MemoryEntity]:
        
        # --- HIGH ACCURACY PATH (GPU WORKER) ---
        if self.reranker_service:
            logger.info("GPU Path: Performing two-stage recall and rerank.")
            recall_k = top_k * rerank_multiplier
            similar_results = await self.vector_store_service.query_similar_documents(
                embedding=query_embedding, top_k=recall_k,
                metadata_filter={"must": [{"key": "user_id", "match": {"value": user_id}}]}
            )
            if not similar_results: return []

            reranked_results = await self.reranker_service.rerank(
                query=query_text, items=similar_results, top_k=top_k
            )
            if not reranked_results: return []
            memory_ids = [uuid.UUID(result["id"]) for result in reranked_results]

        # --- HIGH SPEED PATH (CPU WORKER) ---
        else:
            logger.info("CPU Path: Performing fast single-stage vector search.")
            similar_results = await self.vector_store_service.query_similar_documents(
                embedding=query_embedding, top_k=top_k,
                metadata_filter={"must": [{"key": "user_id", "match": {"value": user_id}}]}
            )
            if not similar_results: return []
            memory_ids = [uuid.UUID(result["id"]) for result in similar_results]

        # HYDRATE: Fetch the final MemoryEntity objects from the database
        stmt = select(MemoryEntity).where(MemoryEntity.uuid.in_(memory_ids))
        result = await session.execute(stmt)
        
        db_results = {mem.uuid: mem for mem in result.scalars().all()}
        ordered_memories = [db_results.get(mid) for mid in memory_ids if db_results.get(mid)]
        
        return ordered_memories

    async def compress_input_text(self, text: str) -> str:
        return await asyncio.to_thread(self.compression_service.summarize, text)

    async def determine_intent_and_entities(self, text: str) -> Dict[str, Any]:
        return await self.nlu_service.determine_intent_and_entities(text)

    async def synthesize_response_from_context(self, final_prompt: str) -> Dict[str, Any]:
        return await self.llm_service.generate_response(prompt=final_prompt, context_chunks=[])

    async def generate_embedding(self, text: str) -> List[float]:
        return await self.embedding_service.generate_embedding(text)