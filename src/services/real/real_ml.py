# src/services/real/realml.py
import os
import logging
import asyncio
from typing import List, Dict, Any, Optional

from sqlalchemy.ext.asyncio import AsyncSession

# Summarization (Module 2)
from src.services.real.summarization_service import UltimateExtractiveSummarizer, SummarizerConfig

# LLM Service (Module 5)
#from src.services.real.llm_service1 import LLMService
from src.services.real.llm_service import get_llm_service, LLMService

# I/O mocks (kept as-is)
from src.services.mocks.ocr_service_mock import OCRServiceMock
from src.services.mocks.stt_service_mock import STTServiceMock

# Replace the mock NLU with your real service
from src.services.real.nlu_service import RealNLUService

# RAG / Embedding
from src.services.real.embedding_service import EmbeddingService
from src.services.real.vector_store_service import VectorStoreService

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class RealMLService:
    """
    Main ML service orchestrator for the AI assistant pipeline.
    Delegates each module to specialized sub-services.

    This version wires the RealNLUService (loaded from a local checkpoint)
    in place of the previous mock NLU service.
    """

    def __init__(
        self,
        device: str = "cpu",
        use_api: bool = True,
        api_key: Optional[str] = None,
        # NLU-specific settings (new)
        nlu_checkpoint_path: Optional[str] = None
    ):
        logger.info("--- RealMLService Initializing ---")
        self.device = device
        self.use_api = use_api
        self.api_key = api_key

        # --- MODULE 2: Input Compression Service ---
        compression_config = SummarizerConfig(
            medium_ratio=0.50,
            long_ratio=0.35,
            very_long_ratio=0.25,
            weight_textrank=0.35,
            weight_position=0.25,
            weight_length=0.15,
            weight_cues=0.15,
            weight_coherence=0.10,
            max_sentences=30,
            preserve_headers=True,
            boost_first_last=True
        )

        self.compression_service = UltimateExtractiveSummarizer(config=compression_config)
        self.ocr_service = OCRServiceMock()
        self.stt_service = STTServiceMock()

        # --- Replace mock NLU with real NLU ---
        # If checkpoint is not provided, RealNLUService will still initialize but will raise
        # FileNotFoundError unless you want to keep using a mock; pass the path to your best_ckpt.pt
        if nlu_checkpoint_path is None:
            logger.warning("nlu_checkpoint_path not provided — RealNLUService will try to load default path inside its ctor.")
        try:
            self.nlu_service = RealNLUService(
                checkpoint_path="/code/models/best_package.zip",          # weights-only file   # full checkpoint with mappings
                model_name="roberta-base",
                device="cpu"
            )
        except Exception as e:
            # If loading fails, surface the error but keep initialization possible (optional fallback).
            # You can change this to re-raise if you prefer hard failure.
            logger.exception("Failed to initialize RealNLUService. If you want a hard failure, re-raise the exception.")
            raise

        # --- MODULE 5: LLM Service ---
        #self.llm_service = LLMService(
          #  use_api=self.use_api, api_key=self.api_key, device=self.device
        #)
        self.llm_service: LLMService = get_llm_service()
        # --- RAG Embedding Service ---
        self.embedding_service = EmbeddingService(device=self.device)
        self.vector_store_service: Optional[VectorStoreService] = None  # initialized later with session

        logger.info("--- RealMLService Ready ---")

    # --- MODULE 2: Input Compression ---
    async def compress_input_text(self, text: str) -> str:
        """
        Asynchronously runs the CPU-bound summarization in a separate thread.
        """
        try:
            compressed_text = await asyncio.to_thread(self.compression_service.summarize, text)

            original_words = len(text.split())
            compressed_words = len(compressed_text.split())
            compression_ratio = compressed_words / original_words if original_words > 0 else 0
            logger.info(f"Text compression: {original_words} -> {compressed_words} words ({compression_ratio:.2%} of original)")
            return compressed_text
        except Exception as e:
            logger.warning(f"Summarization failed ({e}), returning original text")
            return text

    async def compress_input_text_with_keywords(self, text: str, keywords: List[str] = None) -> str:
        try:
            compressed_text = await asyncio.to_thread(
                self.compression_service.summarize, text, custom_keywords=keywords or []
            )
            original_words = len(text.split())
            compressed_words = len(compressed_text.split())
            compression_ratio = compressed_words / original_words if original_words > 0 else 0
            logger.info(f"Keyword-aware compression: {original_words} -> {compressed_words} words ({compression_ratio:.2%} of original)")
            return compressed_text
        except Exception as e:
            logger.warning(f"Keyword-aware summarization failed ({e}), returning original text")
            return text

    def compress_input_text_with_target_length(self, text: str, target_sentences: int) -> str:
        try:
            compressed_text = self.compression_service.summarize(text, target_sentences=target_sentences)
            original_words = len(text.split())
            compressed_words = len(compressed_text.split())
            compression_ratio = compressed_words / original_words if original_words > 0 else 0
            logger.info(f"Length-controlled compression: {original_words} -> {compressed_words} words ({compression_ratio:.2%} of original, ~{target_sentences} sentences)")
            return compressed_text
        except Exception as e:
            logger.warning(f"Length-controlled summarization failed ({e}), returning original text")
            return text

    def reconfigure_compression_service(self, config: SummarizerConfig):
        try:
            self.compression_service = UltimateExtractiveSummarizer(config=config)
            logger.info("Compression service reconfigured successfully")
        except Exception as e:
            logger.warning(f"Failed to reconfigure compression service: {e}")

    def get_compression_capabilities(self) -> Dict[str, Any]:
        config = self.compression_service.config
        return {
            "service_type": "UltimateExtractiveSummarizer",
            "features": [
                "Multi-factor scoring (TextRank + Position + Length + Cues + Coherence)",
                "Advanced MMR with optimized similarity computation",
                "Section-aware processing with header preservation",
                "Intelligent redundancy removal",
                "Keyword coverage ensuring",
                "Flexible configuration"
            ],
            "configuration": {
                "short_threshold": config.short_threshold,
                "medium_threshold": config.medium_threshold,
                "long_threshold": config.long_threshold,
                "medium_ratio": config.medium_ratio,
                "long_ratio": config.long_ratio,
                "very_long_ratio": config.very_long_ratio,
                "max_sentences": config.max_sentences,
                "preserve_headers": config.preserve_headers,
                "spacy_model": config.spacy_model
            },
            "scoring_weights": {
                "textrank": config.weight_textrank,
                "position": config.weight_position,
                "length": config.weight_length,
                "cues": config.weight_cues,
                "coherence": config.weight_coherence
            }
        }

    # --- IO helpers (unchanged) ---
    async def extract_text_from_image(self, image_data: str) -> str:
        return await self.ocr_service.extract_text_from_image(image_data)

    async def transcribe_audio(self, audio_data: str) -> str:
        return await self.stt_service.transcribe_audio(audio_data)

    # --- NLU wiring (now uses RealNLUService) ---
    async def determine_intent_and_entities(self, text: str) -> Dict[str, Any]:
        """
        Delegates to the real NLU service. RealNLUService.determine_intent_and_entities
        returns the legacy format expected by the router.
        """
        # RealNLUService.determine_intent_and_entities is async in your NLU implementation
        return await self.nlu_service.determine_intent_and_entities(text)

    # --- MODULE 5: LLM ---
    async def synthesize_response_from_context(self, final_prompt: str) -> Dict[str, Any]:
        """
        Takes a fully-formed prompt and passes it to the underlying LLM service.
        """
        # The llm_service's generate_response method expects a prompt and optional context.
        # Since our prompt is already complete, we pass an empty list for context_chunks.
        return await self.llm_service.generate_response(prompt=final_prompt, context_chunks=[])
    # --- RAG: Embedding generation ---
    async def generate_embedding(self, text: str) -> List[float]:
        return await self.embedding_service.generate_embedding(text)

    # --- RAG: VectorStoreService helpers ---
    def set_vector_store_service(self, session: AsyncSession):
        """Initialize VectorStoreService once AsyncSession is available (e.g., in Celery tasks)."""
        self.vector_store_service = VectorStoreService(session=session)

    async def add_memory(self, user_id: str, content: str, embedding: list, extra_meta: dict = None):
        if not self.vector_store_service:
            raise ValueError("VectorStoreService not initialized. Call set_vector_store_service(session) first.")
        return await self.vector_store_service.add_memory(user_id, content, embedding, extra_meta)

    async def query_memories(self, user_id: str, query_embedding: list, top_k: int = 5):
        if not self.vector_store_service:
            raise ValueError("VectorStoreService not initialized. Call set_vector_store_service(session) first.")
        return await self.vector_store_service.query_memories(user_id, query_embedding, top_k)
