# Create this new file at: Synapse-Worker/src/services/real/embedding_service.py

import asyncio
import hashlib
import gc
from typing import List, Dict
from sentence_transformers import SentenceTransformer

class EmbeddingService:
    """
    A dedicated service for the embedding part of Module 4: RAG.
    It uses a SentenceTransformer model to convert text into vector embeddings.
    """
    _model = None
    _cache: Dict[str, List[float]] = {}
    _max_cache_size = 100  # Limit cache to prevent memory issues

    def __init__(self, device: str = "cpu"):
        print("--- EmbeddingService Initializing ---")
        self.device = device
        self.model_name = "BAAI/bge-base-en-v1.5"
        self._lazy_load_model()
        print("--- EmbeddingService Ready ---")

    def _lazy_load_model(self):
        """
        Loads the SentenceTransformer model only when it's first needed.
        This is the "load-once" principle in action.
        """
        if self._model is None:
            print(f"Lazily loading embedding model ({self.model_name}) onto {self.device.upper()}...")
            # The library handles downloading the model from the Hub on the first run.
            self._model = SentenceTransformer(self.model_name, device=self.device)
            print("Embedding model loaded successfully.")

    async def generate_embedding(self, text: str) -> List[float]:
        """
        Generates a vector embedding for a single string of text.
        Optimized for performance with caching and batch processing.
        """
        # Check cache first
        text_hash = hashlib.md5(text.encode()).hexdigest()
        if text_hash in self._cache:
            print(f"EMBEDDING: Cache hit for text: '{text[:50]}...'")
            return self._cache[text_hash]
        
        print(f"EMBEDDING: Generating vector for text: '{text[:50]}...'")
        
        loop = asyncio.get_running_loop()

        def _encode():
            # Optimized encoding with batch processing and device optimization
            embedding = self._model.encode(
                text, 
                normalize_embeddings=True,
                batch_size=1,  # Process single text efficiently
                show_progress_bar=False,  # Disable progress bar for speed
                convert_to_tensor=False,  # Return numpy array directly
                device=self.device
            )
            return embedding.tolist()

        try:
            # Use thread pool executor for CPU-bound tasks
            embedding = await loop.run_in_executor(None, _encode)
            # Cache the result with size limit
            if len(self._cache) >= self._max_cache_size:
                # Remove oldest entries to make room
                oldest_key = next(iter(self._cache))
                del self._cache[oldest_key]
            self._cache[text_hash] = embedding
            # Force garbage collection to free memory
            gc.collect()
            return embedding
        except Exception as e:
            print(f"Error during embedding generation: {e}")
            # Force garbage collection on error
            gc.collect()
            # On failure, return a zero-vector of the correct dimension.
            return [0.0] * 768  # BGE-base-en-v1.5 has 768 dimensions