import os
from typing import List, Dict, Any

# Interface
#from src.services.interfaces import IMLService

# Summarization (Module 2) - UPDATED to use UltimateExtractiveSummarizer
from src.services.real.summarization_service import UltimateExtractiveSummarizer, SummarizerConfig

# LLM Service (Module 5)
from src.services.real.llm_service import LLMService


class RealMLService:
    """
    Main ML service orchestrator for the AI assistant pipeline.
    Delegates each module to specialized sub-services.
    """

    def __init__(self, device: str = "cpu", use_api: bool = False, api_key: str = None):
        print("--- RealMLService Initializing ---")
        self.device = device
        self.use_api = use_api
        self.api_key = api_key

        # --- MODULE 2: Input Compression Service ---
        # Initialize with optimized configuration for fast processing
        compression_config = SummarizerConfig(
            # Optimized for speed while maintaining quality
            medium_ratio=0.50,
            long_ratio=0.35,
            very_long_ratio=0.25,
            
            # Balanced weights for general use
            weight_textrank=0.35,
            weight_position=0.25,
            weight_length=0.15,
            weight_cues=0.15,
            weight_coherence=0.10,
            
            # Performance optimizations
            max_sentences=30,  # Limit for faster processing
            preserve_headers=True,
            boost_first_last=True
        )
        
        self.compression_service = UltimateExtractiveSummarizer(config=compression_config)

        # --- MODULE 5: LLM Service ---
        self.llm_service = LLMService(
            use_api=self.use_api, api_key=self.api_key, device=self.device
        )

        print("--- RealMLService Ready ---")

    # --- MODULE 2: Input Compression ---
    def compress_input_text(self, text: str) -> str:
        """
        High-quality extractive summarization for token reduction using UltimateExtractiveSummarizer.
        Provides better accuracy and section-aware processing compared to FastExtractiveSummarizer.
        """
        try:
            # Use the ultimate summarizer with automatic sentence count calculation
            compressed_text = self.compression_service.summarize(text)
            
            # Log compression statistics
            original_words = len(text.split())
            compressed_words = len(compressed_text.split())
            compression_ratio = compressed_words / original_words if original_words > 0 else 0
            
            print(f"Text compression: {original_words} -> {compressed_words} words "
                  f"({compression_ratio:.2%} of original)")
            
            return compressed_text
            
        except Exception as e:
            print(f"Warning: Summarization failed ({e}), returning original text")
            return text

    # --- MODULE 5: Synthesis & Generation ---
    async def synthesize_response_from_context(
        self, original_query: str, context_chunks: List[str]
    ) -> str:
        """
        Async response generation via LLMService.
        """
        return await self.llm_service.generate_response(original_query, context_chunks)

    # --- Additional compression methods for specific use cases ---
    def compress_input_text_with_keywords(self, text: str, keywords: List[str] = None) -> str:
        """
        Compress text while ensuring specific keywords are preserved in the summary.
        Useful for domain-specific or technical content.
        """
        try:
            compressed_text = self.compression_service.summarize(
                text, 
                custom_keywords=keywords or []
            )
            
            original_words = len(text.split())
            compressed_words = len(compressed_text.split())
            compression_ratio = compressed_words / original_words if original_words > 0 else 0
            
            print(f"Keyword-aware compression: {original_words} -> {compressed_words} words "
                  f"({compression_ratio:.2%} of original)")
            
            return compressed_text
            
        except Exception as e:
            print(f"Warning: Keyword-aware summarization failed ({e}), returning original text")
            return text

    def compress_input_text_with_target_length(self, text: str, target_sentences: int) -> str:
        """
        Compress text to a specific number of sentences.
        Useful when you need precise control over output length.
        """
        try:
            compressed_text = self.compression_service.summarize(
                text,
                target_sentences=target_sentences
            )
            
            original_words = len(text.split())
            compressed_words = len(compressed_text.split())
            compression_ratio = compressed_words / original_words if original_words > 0 else 0
            
            print(f"Length-controlled compression: {original_words} -> {compressed_words} words "
                  f"({compression_ratio:.2%} of original, ~{target_sentences} sentences)")
            
            return compressed_text
            
        except Exception as e:
            print(f"Warning: Length-controlled summarization failed ({e}), returning original text")
            return text

    # --- Utility method for compression service configuration ---
    def reconfigure_compression_service(self, config: SummarizerConfig):
        """
        Dynamically reconfigure the compression service for different use cases.
        """
        try:
            self.compression_service = UltimateExtractiveSummarizer(config=config)
            print("Compression service reconfigured successfully")
        except Exception as e:
            print(f"Warning: Failed to reconfigure compression service: {e}")

    # --- Get compression service statistics ---
    def get_compression_capabilities(self) -> Dict[str, Any]:
        """
        Return information about the compression service capabilities and configuration.
        """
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

    # --- Placeholder methods for other modules ---
    async def extract_text_from_image(self, image_data: str) -> str:
        raise NotImplementedError

    async def transcribe_audio(self, audio_data: str) -> str:
        raise NotImplementedError

    async def determine_intent_and_entities(self, text: str) -> Dict[str, Any]:
        raise NotImplementedError

    async def generate_embedding(self, text: str) -> List[float]:
        raise NotImplementedError