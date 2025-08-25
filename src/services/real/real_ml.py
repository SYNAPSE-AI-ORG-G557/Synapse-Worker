import os
from typing import List, Dict, Any
import asyncio 
# Interface
# from src.services.interfaces import IMLService

# Summarization (Module 2) - UPDATED to use UltimateExtractiveSummarizer
from src.services.real.summarization_service import UltimateExtractiveSummarizer, SummarizerConfig

# LLM Service (Module 5)
from src.services.real.llm_service import LLMService
from src.services.mocks.ocr_service_mock import OCRServiceMock
from src.services.mocks.stt_service_mock import STTServiceMock

from src.services.mocks.nlu_service_mock import NLUServiceMock
# NEW: Embedding service for RAG
from src.services.real.embedding_service import EmbeddingService
from src.services.real.vector_store_service import VectorStoreService
from sqlalchemy.ext.asyncio import AsyncSession


class RealMLService:
    """
    Main ML service orchestrator for the AI assistant pipeline.
    Delegates each module to specialized sub-services.
    """

    def __init__(self, device: str = "cpu", use_api: bool = True, api_key: str = None):
        print("--- RealMLService Initializing ---")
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
        self.nlu_service = NLUServiceMock()

        # --- MODULE 5: LLM Service ---
        self.llm_service = LLMService(
            use_api=self.use_api, api_key=self.api_key, device=self.device
        )

        # --- NEW: RAG Embedding Service ---
        self.embedding_service = EmbeddingService(device=self.device)
        self.vector_store_service: VectorStoreService = None  # initialized later with session

        print("--- RealMLService Ready ---")

    # --- MODULE 2: Input Compression ---
    async def compress_input_text(self, text: str) -> str:
        """
        Asynchronously runs the CPU-bound summarization in a separate thread.
        """
        try:
            # This is the magic: run the blocking `summarize` method in a background thread
            compressed_text = await asyncio.to_thread(self.compression_service.summarize, text)
            
            original_words = len(text.split())
            compressed_words = len(compressed_text.split())
            compression_ratio = compressed_words / original_words if original_words > 0 else 0
            print(f"Text compression: {original_words} -> {compressed_words} words ({compression_ratio:.2%} of original)")
            return compressed_text
        except Exception as e:
            print(f"Warning: Summarization failed ({e}), returning original text")
            return text

    # 👇 (Optional but recommended) CHANGE THIS ONE TOO FOR CONSISTENCY
    async def compress_input_text_with_keywords(self, text: str, keywords: List[str] = None) -> str:
        try:
            # Use the same async pattern
            compressed_text = await asyncio.to_thread(
                self.compression_service.summarize, text, custom_keywords=keywords or []
            )
            original_words = len(text.split())
            compressed_words = len(compressed_text.split())
            compression_ratio = compressed_words / original_words if original_words > 0 else 0
            print(f"Keyword-aware compression: {original_words} -> {compressed_words} words ({compression_ratio:.2%} of original)")
            return compressed_text
        except Exception as e:
            print(f"Warning: Keyword-aware summarization failed ({e}), returning original text")
            return text
            

    def compress_input_text_with_target_length(self, text: str, target_sentences: int) -> str:
        try:
            compressed_text = self.compression_service.summarize(text, target_sentences=target_sentences)
            original_words = len(text.split())
            compressed_words = len(compressed_text.split())
            compression_ratio = compressed_words / original_words if original_words > 0 else 0
            print(f"Length-controlled compression: {original_words} -> {compressed_words} words ({compression_ratio:.2%} of original, ~{target_sentences} sentences)")
            return compressed_text
        except Exception as e:
            print(f"Warning: Length-controlled summarization failed ({e}), returning original text")
            return text

    def reconfigure_compression_service(self, config: SummarizerConfig):
        try:
            self.compression_service = UltimateExtractiveSummarizer(config=config)
            print("Compression service reconfigured successfully")
        except Exception as e:
            print(f"Warning: Failed to reconfigure compression service: {e}")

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

    # --- Placeholder modules ---
    async def extract_text_from_image(self, image_data: str) -> str:
        return await self.ocr_service.extract_text_from_image(image_data)

    async def transcribe_audio(self, audio_data: str) -> str:
        return await self.stt_service.transcribe_audio(audio_data)

    async def determine_intent_and_entities(self, text: str) -> Dict[str, Any]:
        return await self.nlu_service.determine_intent_and_entities(text)

    # --- MODULE 5: LLM ---
    async def synthesize_response_from_context(self, original_query: str, context_chunks: List[str]) -> str:
        return await self.llm_service.generate_response(original_query, context_chunks)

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
