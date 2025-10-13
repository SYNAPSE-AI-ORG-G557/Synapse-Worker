from contextlib import asynccontextmanager
from typing import AsyncGenerator
import os  # <-- ✅ ADD THIS IMPORT
from src.core.config import settings
from contextlib import contextmanager

# Conditional import - only import ML services for GPU workers
try:
    from src.services.real.real_ml import RealMLService
    from src.services.lightweight_service import lightweight_ml_service_context, LightweightMLService
except ImportError:
    # For CPU workers that don't have ML dependencies
    RealMLService = None
    LightweightMLService = None
    def lightweight_ml_service_context():
        from contextlib import asynccontextmanager
        @asynccontextmanager
        async def dummy_context():
            yield None
        return dummy_context()

# This global instance will be unique to each worker process
ml_service_instance: RealMLService = None

def initialize_ml_service():
    """
    Loads models ONCE per worker process.
    We use the process ID (pid) to ensure this runs only once.
    """
    global ml_service_instance

    # ✅ CHANGED: A stronger check to prevent re-loading.
    # We check if a flag has been set on the current process.
    if getattr(os, '_ml_service_initialized', False):
        return

    # Only initialize ML services if RealMLService is available (GPU workers)
    if RealMLService is None:
        print("--- [WORKER_INIT] CPU Worker - ML services not available ---")
        setattr(os, '_ml_service_initialized', True)
        return

    print("--- [WORKER_INIT] Initializing ML Models for Worker Process ---")
    ml_service_instance = RealMLService(device=settings.ML_DEVICE)

    # Set the flag on the current process to block future runs
    setattr(os, '_ml_service_initialized', True)

    print("--- [WORKER_INIT] ML Models Loaded. ---")

    ready_message = """
############################################################
############################################################
#####   SYNAPSE WORKER PROCESS READY FOR TASKS!        #####
############################################################
############################################################
    """
    print(ready_message)
    print(ready_message)
    print(ready_message)

@asynccontextmanager
async def ml_service_context() -> AsyncGenerator[RealMLService, None]:
    """
    Provides the ML service as an async context manager.
    For CPU workers, returns a lightweight stub service.
    """
    if ml_service_instance is None:
        # For CPU workers, use lightweight service
        if RealMLService is None:
            async with lightweight_ml_service_context() as service:
                yield service
        else:
            raise RuntimeError(
                "ML service has not been initialized. "
                "Ensure initialize_ml_service() is called on worker startup."
            )
    else:
        async with ml_service_instance as service:
            yield service

@contextmanager
def ml_service_context_sync():
    """
    Synchronous context manager for RealMLService, used in Celery sync tasks.
    For CPU workers, returns a lightweight stub service.
    """
    if ml_service_instance is None:
        # For CPU workers, use lightweight service
        if RealMLService is None:
            from src.services.lightweight_service import _lightweight_service
            yield _lightweight_service
        else:
            raise RuntimeError(
                "ML service has not been initialized. "
                "Ensure initialize_ml_service() is called on worker startup."
            )
    else:
        yield ml_service_instance