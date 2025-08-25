# Create this file at: Synapse-Worker/src/services/main_service.py

from src.services.real.real_ml import RealMLService
from src.core.config import settings # Assuming you have a config file

# This creates a single, shared instance of our main service orchestrator.
# It will be initialized once per worker process.
# We configure it based on environment variables.
ml_service = RealMLService(
    device=settings.ML_DEVICE, # e.g., "cpu" or "cuda"
    use_api=settings.USE_API_LLM, # e.g., True or False
    api_key=settings.GEMINI_API_KEY
)