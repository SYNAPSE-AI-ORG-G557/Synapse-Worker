# nlu_service/nlumethods/emotion.py
# Production-ready emotion detection module.

import logging
import threading
import time
from functools import lru_cache
from typing import Optional, Tuple
import re

try:
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logging.warning("Transformers library not available. Emotion detection will be limited.")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class EmotionDetector:
    """Thread-safe, production-ready emotion detection with caching."""
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if hasattr(self, 'initialized'):
            return
            
        self.model = None
        self.device = "cpu"
        self.max_retries = 3
        self.retry_delay = 1.0
        self._initialize_model()
        self.initialized = True
    
    def _initialize_model(self):
        if not TRANSFORMERS_AVAILABLE:
            logger.error("Transformers library not available.")
            return
        
        model_name = "bhadresh-savani/distilbert-base-uncased-emotion"
        for attempt in range(self.max_retries):
            try:
                logger.info(f"Loading emotion model: {model_name} on device: {self.device}")
                self.model = pipeline(
                    "text-classification",
                    model=model_name,
                    device=-1
                )
                logger.info("Emotion model loaded successfully.")
                return
            except Exception as e:
                logger.error(f"Attempt {attempt + 1} to load emotion model failed: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                else:
                    logger.error("All attempts to load emotion model failed.")
                    self.model = None

    @lru_cache(maxsize=1000)
    def _cached_predict(self, text: str) -> Tuple[str, float]:
        with self._lock:
            return self._predict_emotion(text)

    def _predict_emotion(self, text: str) -> Tuple[str, float]:
        if not self.model:
            return "unknown", 0.0
        try:
            result = self.model(text)
            if result and isinstance(result, list):
                pred = result[0]
                return pred.get('label', 'unknown').lower(), float(pred.get('score', 0.0))
            return "error", 0.0
        except Exception as e:
            logger.warning(f"Emotion prediction failed: {e}")
            return "error", 0.0

def _get_detector() -> EmotionDetector:
    global _detector_instance
    if _detector_instance is None:
        with _detector_lock:
            if _detector_instance is None:
                _detector_instance = EmotionDetector()
    return _detector_instance

def _preprocess_text(text: str) -> str:
    if not isinstance(text, str): return ""
    return re.sub(r'\s+', ' ', text.strip())[:512]

def detect_emotion(text_input: str) -> Tuple[str, float]:
    """Detects the primary emotion using a lightweight DistilBERT model."""
    processed_text = _preprocess_text(text_input)
    if not processed_text:
        return "unknown", 0.0
    try:
        detector = _get_detector()
        return detector._cached_predict(processed_text)
    except Exception as e:
        logger.error(f"Unexpected error in detect_emotion: {e}", exc_info=True)
        return "error", 0.0

def health_check() -> dict:
    """Performs a health check on the emotion detection system."""
    try:
        detector = _get_detector()
        emotion, _ = detect_emotion("I am so happy today!")
        status = "healthy" if detector.model and emotion == "joy" else "degraded"
        return {"status": status, "model_loaded": detector.model is not None}
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}

_detector_instance: Optional[EmotionDetector] = None
_detector_lock = threading.Lock()
