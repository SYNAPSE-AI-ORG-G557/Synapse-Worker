# Create this new file at: Synapse-Worker/src/services/real/embedding_service.py

import asyncio
from typing import List
from sentence_transformers import SentenceTransformer

class EmbeddingService:
    """
    A dedicated service for the embedding part of Module 4: RAG.
    It uses a SentenceTransformer model to convert text into vector embeddings.
    """
    _model = None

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
        This is an async wrapper around a synchronous, CPU-bound library call.
        """
        print(f"EMBEDDING: Generating vector for text: '{text[:50]}...'")
        
        loop = asyncio.get_running_loop()

        def _encode():
            # The actual model inference is a synchronous, blocking call.
            # Normalizing embeddings is a best practice for cosine similarity search.
            embedding = self._model.encode(text, normalize_embeddings=True)
            return embedding.tolist()

        try:
            # We run the synchronous _encode function in a separate thread
            # to avoid blocking the main asyncio event loop.
            return await loop.run_in_executor(None, _encode)
        except Exception as e:
            print(f"Error during embedding generation: {e}")
            # On failure, return a zero-vector of the correct dimension.
            return [0.0] * self._model.get_sentence_embedding_dimension()