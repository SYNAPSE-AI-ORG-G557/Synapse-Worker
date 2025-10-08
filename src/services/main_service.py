from contextlib import asynccontextmanager
from typing import AsyncGenerator
import threading
from src.services.real.real_ml import RealMLService
from src.core.config import settings

# This global instance holds the heavy, synchronously-loaded models
ml_service_instance: RealMLService = None

# ✨ FIX: Add a lock to prevent race conditions during initialization
initialization_lock = threading.Lock()

def initialize_ml_service():
    """
    Loads the synchronous parts of the ML service (e.g., models).
    This function is now thread-safe.
    """
    global ml_service_instance
    # Only check if the instance is None if we have the lock, to avoid
    # multiple processes checking and then all trying to initialize.
    with initialization_lock:
        if ml_service_instance is None:
            print("--- [WORKER_INIT] Initializing ML Models for Worker Process ---")
            ml_service_instance = RealMLService(
                device=settings.ML_DEVICE,
                use_api=settings.USE_API_LLM,
                api_key=settings.GEMINI_API_KEY
            )
            print("--- [WORKER_INIT] ML Models Loaded and Ready ---")

@asynccontextmanager
async def ml_service_context() -> AsyncGenerator[RealMLService, None]:
    """
    Provides the ML service as an async context manager,
    handling the lifecycle of its internal async resources.
    """
    if ml_service_instance is None:
        # This check is a safeguard. In a correctly configured worker,
        # initialize_ml_service() should have already been called.
        print("--- [CONTEXT_WARNING] ML service not pre-initialized. Initializing on-demand. ---")
        initialize_ml_service()
    
    # The __aenter__ and __aexit__ methods we added to RealMLService
    # will be called automatically by this 'async with' statement.
    async with ml_service_instance as service:
        yield service