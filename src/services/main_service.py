# File: src/services/main_service.py

from src.services.real.real_ml import RealMLService
from src.core.config import settings

# 🔹 1. Global placeholder for the service instance
ml_service_instance: RealMLService = None

def initialize_ml_service():
    """
    Loads the ML models and initializes the RealMLService singleton.
    This function should be called once when each Celery worker process starts.
    """
    global ml_service_instance
    if ml_service_instance is None:
        print("--- [WORKER_INIT] Initializing ML Models for Worker Process ---")
        ml_service_instance = RealMLService(
            device=settings.ML_DEVICE,
            use_api=settings.USE_API_LLM,
            api_key=settings.GEMINI_API_KEY
        )
        print("--- [WORKER_INIT] ML Models Loaded and Ready ---")

def get_ml_service() -> RealMLService:
    """
    Returns the pre-initialized singleton instance of the RealMLService.
    """
    if ml_service_instance is None:
        # This will only happen if the worker_process_init signal fails.
        raise RuntimeError("ML service was not initialized. Check Celery worker signals.")
    return ml_service_instance