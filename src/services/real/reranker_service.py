import asyncio
import logging
from typing import Any, Dict, List
import torch
import random
# --- FIX: Import the standard CrossEncoder class ---
from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)

class RerankerService:
    """
    A service for re-ranking search results using a Cross-Encoder model.
    Models are EAGERLY loaded on initialization.
    """
    _model = None
    # Tokenizer is handled internally by the CrossEncoder class
    _tokenizer = None

    def __init__(self, device: str = "cpu"):
        # --- FIX: Point to the model on the Hugging Face Hub ---
        self.model_name = "BAAI/bge-reranker-base"
        self.device = device
        
        # --- Eager Loading Logic ---
        try:
            logger.info(f"Eagerly loading Cross-Encoder reranker model: {self.model_name} onto device: {self.device}")
            
            # --- FIX: Load the model using the CrossEncoder class ---
            # This class handles tokenization, model loading, and inference pipeline.
            self._model = CrossEncoder(
                self.model_name,
                device=self.device
            )
            
            logger.info("Cross-Encoder reranker model loaded successfully.")
        except Exception as e:
            logger.warning(f"Could not load real Cross-Encoder model: {e}. FALLING BACK TO MOCK RERANKER.")
            
            class MockReranker:
                def predict(self, pairs):
                    logger.info(f"MOCK RERANKER: Generating {len(pairs)} random scores.")
                    return [random.random() for _ in pairs]

            self._model = MockReranker()

    def _run_inference(self, pairs):
        """Helper function to run the actual model inference."""
        # --- The mock check remains the same ---
        if hasattr(self._model, 'predict') and not hasattr(self._model, 'tokenizer'):
            return self._model.predict(pairs)

        # --- FIX: Use the simplified .predict() method from CrossEncoder ---
        # This handles tokenization, batching, and returns scores directly.
        return self._model.predict(pairs)

    async def rerank(self, query: str, items: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        if not items:
            return []

        item_contents = [item.get("payload", {}).get("content", "") for item in items]
        pairs = [(query, content) for content in item_contents]
        
        loop = asyncio.get_running_loop()
        
        try:
            scores = await loop.run_in_executor(None, self._run_inference, pairs)
            
            for item, score in zip(items, scores):
                item["rerank_score"] = float(score)
            
            items.sort(key=lambda x: x.get("rerank_score", 0.0), reverse=True)

        except Exception as e:
            logger.warning(f"Reranking failed: {e}. Returning items in original vector score order.")
            return items[:top_k]

        return items[:top_k]