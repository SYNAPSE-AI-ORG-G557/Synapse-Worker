import asyncio
from typing import List
import logging
import torch
import numpy as np
# --- FIX: Import the standard SentenceTransformer class ---
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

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

        # --- Eager Loading Logic ---
        logger.info(f"Eagerly loading sentence-transformer model '{self.model_name_or_path}' onto device: {self.device}")
        try:
            # --- FIX: Load the model using the SentenceTransformer class ---
            self._model = SentenceTransformer(
                self.model_name_or_path,
                device=self.device
            )
            logger.info("Sentence-transformer model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load sentence-transformer model '{self.model_name_or_path}': {e}")
            raise

    def _run_inference(self, text: str) -> np.ndarray:
        """Helper function to run the actual model inference."""
        # --- The .encode() method works perfectly for SentenceTransformer models ---
        # It handles tokenization, pooling, and normalization internally.
        embedding = self._model.encode(text, normalize_embeddings=True)
        return embedding

    async def generate_embedding(self, text: str) -> List[float]:
        """
        Generates a vector embedding for a single string of text.
        """
        if self._model is None:
            logger.error("Embedding model is not loaded.")
            # Provide a fallback dimension if model loading failed
            return [0.0] * 768 # Default dimension for 'bge-base'

        loop = asyncio.get_running_loop()

        try:
            embedding = await loop.run_in_executor(
                None,
                self._run_inference,
                text
            )
            # The output of encode is already a NumPy array, so we convert it to a list
            return embedding.tolist()
        except Exception as e:
            logger.error(f"Error during embedding generation: {e}")
            # --- FIX: Use a robust method to get the model's embedding dimension for the fallback ---
            return [0.0] * self._model.get_sentence_embedding_dimension()