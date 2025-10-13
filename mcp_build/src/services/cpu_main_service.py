# src/services/cpu_main_service.py
"""
CPU Worker Main Service - Lightweight version without heavy ML dependencies
"""

from contextlib import asynccontextmanager
from typing import AsyncGenerator
import os
from src.core.config import settings
from contextlib import contextmanager
from src.services.lightweight_service import lightweight_ml_service_context, LightweightMLService

# This global instance will be unique to each worker process
ml_service_instance: LightweightMLService = None

def initialize_ml_service():
    """
    CPU Worker version - no heavy ML initialization needed.
    """
    global ml_service_instance

    # ✅ CHANGED: A stronger check to prevent re-loading.
    # We check if a flag has been set on the current process.
    if getattr(os, '_ml_service_initialized', False):
        return

    print("--- [WORKER_INIT] CPU Worker - No ML services needed ---")
    ml_service_instance = LightweightMLService()

    # Set the flag on the current process to block future runs
    setattr(os, '_ml_service_initialized', True)

    print("--- [WORKER_INIT] CPU Worker Ready. ---")

    ready_message = """
############################################################
############################################################
#####   SYNAPSE CPU WORKER PROCESS READY FOR TASKS!   #####
############################################################
############################################################
    """
    print(ready_message)
    print(ready_message)
    print(ready_message)

@asynccontextmanager
async def ml_service_context() -> AsyncGenerator[LightweightMLService, None]:
    """
    Provides the lightweight ML service context for CPU workers.
    """
    if ml_service_instance is None:
        # Initialize if not already done
        initialize_ml_service()
    
    async with lightweight_ml_service_context() as service:
        yield service

@contextmanager
def ml_service_context_sync():
    """
    Synchronous context manager for CPU workers.
    """
    if ml_service_instance is None:
        # Initialize if not already done
        initialize_ml_service()
    
    yield ml_service_instance
