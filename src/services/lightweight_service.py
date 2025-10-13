# src/services/lightweight_service.py
"""
Lightweight service for CPU workers that don't need heavy ML dependencies.
This provides stub implementations for ML services that are only used by GPU workers.
"""

from contextlib import asynccontextmanager
from typing import AsyncGenerator, List
import structlog

log = structlog.get_logger(__name__)

class LightweightMLService:
    """Lightweight stub for ML services on CPU workers."""
    
    async def generate_embedding(self, text: str) -> List[float]:
        """Stub implementation - should not be called on CPU workers."""
        log.error("generate_embedding called on CPU worker - this should be routed to GPU worker")
        raise RuntimeError("ML services not available on CPU workers. This task should be routed to GPU workers.")
    
    async def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Stub implementation - should not be called on CPU workers."""
        log.error("generate_embeddings_batch called on CPU worker - this should be routed to GPU worker")
        raise RuntimeError("ML services not available on CPU workers. This task should be routed to GPU workers.")
    
    async def query_memories(self, **kwargs):
        """Stub implementation - should not be called on CPU workers."""
        log.error("query_memories called on CPU worker - this should be routed to GPU worker")
        raise RuntimeError("ML services not available on CPU workers. This task should be routed to GPU workers.")
    
    async def add_memory(self, **kwargs):
        """Stub implementation - should not be called on CPU workers."""
        log.error("add_memory called on CPU worker - this should be routed to GPU worker")
        raise RuntimeError("ML services not available on CPU workers. This task should be routed to GPU workers.")
    
    async def generate_response(self, **kwargs):
        """Stub implementation - should not be called on CPU workers."""
        log.error("generate_response called on CPU worker - this should be routed to GPU worker")
        raise RuntimeError("ML services not available on CPU workers. This task should be routed to GPU workers.")
    
    async def compress_input_text(self, text: str) -> str:
        """Stub implementation - should not be called on CPU workers."""
        log.error("compress_input_text called on CPU worker - this should be routed to GPU worker")
        raise RuntimeError("ML services not available on CPU workers. This task should be routed to GPU workers.")
    
    async def __aenter__(self):
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass

# Global lightweight service instance
_lightweight_service = LightweightMLService()

@asynccontextmanager
async def lightweight_ml_service_context() -> AsyncGenerator[LightweightMLService, None]:
    """
    Provides a lightweight ML service context for CPU workers.
    """
    yield _lightweight_service