import asyncio
import hashlib
from typing import List, Dict, Any
import logging
import torch
import numpy as np
# --- FIX: Import the standard SentenceTransformer class ---
from sentence_transformers import SentenceTransformer
import structlog

logger = logging.getLogger(__name__)
log = structlog.get_logger(__name__)

class EmbeddingService:
    """
    A dedicated service for creating vector embeddings from text using a
    sentence-transformer model from the Hugging Face Hub.
    Models are EAGERLY loaded on initialization.
    """
    _model = None
    _tokenizer = None

    def __init__(self, device: str = "cpu"):
        # --- FIX: Point to the model on the Hugging Face Hub ---
        self.model_name_or_path = "BAAI/bge-base-en-v1.5"
        self.device = device
        
        # Embedding cache for frequently used texts
        self._embedding_cache: Dict[str, List[float]] = {}
        self._cache_hits = 0
        self._cache_misses = 0
        self._max_cache_size = 10000  # Limit cache size

        # --- Eager Loading Logic ---
        log.info(f"Eagerly loading sentence-transformer model '{self.model_name_or_path}' onto device: {self.device}")
        try:
            # --- FIX: Load the model using the SentenceTransformer class ---
            self._model = SentenceTransformer(
                self.model_name_or_path,
                device=self.device
            )
            log.info("Sentence-transformer model loaded successfully.")
        except Exception as e:
            log.error(f"Failed to load sentence-transformer model '{self.model_name_or_path}': {e}")
            raise

    def _get_cache_key(self, text: str) -> str:
        """Generate cache key for text."""
        return hashlib.md5(text.encode()).hexdigest()
    
    def _run_inference(self, text: str) -> np.ndarray:
        """Helper function to run the actual model inference."""
        # --- The .encode() method works perfectly for SentenceTransformer models ---
        # It handles tokenization, pooling, and normalization internally.
        embedding = self._model.encode(text, normalize_embeddings=True)
        return embedding
    
    def _run_inference_batch(self, texts: List[str]) -> np.ndarray:
        """Helper function to run batch inference for better performance."""
        embeddings = self._model.encode(texts, normalize_embeddings=True, batch_size=32)
        return embeddings

    async def generate_embedding(self, text: str) -> List[float]:
        """
        Generates a vector embedding for a single string of text with caching.
        """
        if self._model is None:
            log.error("Embedding model is not loaded.")
            # Provide a fallback dimension if model loading failed
            return [0.0] * 768 # Default dimension for 'bge-base'

        # Check cache first
        cache_key = self._get_cache_key(text)
        if cache_key in self._embedding_cache:
            self._cache_hits += 1
            log.debug("Embedding cache hit", cache_key=cache_key[:8])
            return self._embedding_cache[cache_key]

        self._cache_misses += 1
        loop = asyncio.get_running_loop()

        try:
            embedding = await loop.run_in_executor(
                None,
                self._run_inference,
                text
            )
            # The output of encode is already a NumPy array, so we convert it to a list
            embedding_list = embedding.tolist()
            
            # Cache the result (with size limit)
            if len(self._embedding_cache) < self._max_cache_size:
                self._embedding_cache[cache_key] = embedding_list
            else:
                # Remove oldest entries (simple FIFO)
                oldest_key = next(iter(self._embedding_cache))
                del self._embedding_cache[oldest_key]
                self._embedding_cache[cache_key] = embedding_list
            
            log.debug("Generated and cached embedding", cache_key=cache_key[:8])
            return embedding_list
        except Exception as e:
            log.error(f"Error during embedding generation: {e}")
            # --- FIX: Use a robust method to get the model's embedding dimension for the fallback ---
            return [0.0] * self._model.get_sentence_embedding_dimension()

    async def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generates embeddings for multiple texts in batch for better performance.
        """
        if self._model is None:
            log.error("Embedding model is not loaded.")
            return [[0.0] * 768] * len(texts)

        # Check cache for each text
        cached_embeddings = {}
        texts_to_process = []
        cache_indices = []
        
        for i, text in enumerate(texts):
            cache_key = self._get_cache_key(text)
            if cache_key in self._embedding_cache:
                cached_embeddings[i] = self._embedding_cache[cache_key]
                self._cache_hits += 1
            else:
                texts_to_process.append(text)
                cache_indices.append(i)
                self._cache_misses += 1

        # Process uncached texts in batch
        if texts_to_process:
            loop = asyncio.get_running_loop()
            try:
                embeddings = await loop.run_in_executor(
                    None,
                    self._run_inference_batch,
                    texts_to_process
                )
                
                # Cache the results
                for i, embedding in enumerate(embeddings):
                    text = texts_to_process[i]
                    cache_key = self._get_cache_key(text)
                    embedding_list = embedding.tolist()
                    
                    if len(self._embedding_cache) < self._max_cache_size:
                        self._embedding_cache[cache_key] = embedding_list
                    else:
                        # Remove oldest entries
                        oldest_key = next(iter(self._embedding_cache))
                        del self._embedding_cache[oldest_key]
                        self._embedding_cache[cache_key] = embedding_list
                    
                    cached_embeddings[cache_indices[i]] = embedding_list
                    
            except Exception as e:
                log.error(f"Error during batch embedding generation: {e}")
                # Fallback to individual processing
                for i, text in enumerate(texts_to_process):
                    cached_embeddings[cache_indices[i]] = [0.0] * 768

        # Return embeddings in original order
        return [cached_embeddings[i] for i in range(len(texts))]

    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics for monitoring."""
        total_requests = self._cache_hits + self._cache_misses
        hit_rate = (self._cache_hits / total_requests * 100) if total_requests > 0 else 0
        return {
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "hit_rate_percent": round(hit_rate, 2),
            "cache_size": len(self._embedding_cache),
            "max_cache_size": self._max_cache_size
        }
    
    def clear_cache(self):
        """Clear the embedding cache."""
        self._embedding_cache.clear()
        self._cache_hits = 0
        self._cache_misses = 0
        log.info("Embedding cache cleared.")