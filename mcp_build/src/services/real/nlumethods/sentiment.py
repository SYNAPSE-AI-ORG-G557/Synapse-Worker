# nlu_service/nlumethods/sentiment.py
# Production-ready sentiment analysis module.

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
    logging.warning("Transformers library not available. Sentiment analysis will be limited.")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SentimentAnalyzer:
    """Thread-safe, production-ready sentiment analysis with caching."""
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
            
        self.analyzer = None
        self.device = "cpu"
        self.max_retries = 3
        self.retry_delay = 1.0
        self._initialize_model()
        self.initialized = True
    
    def _initialize_model(self):
        if not TRANSFORMERS_AVAILABLE:
            logger.error("Transformers library not available.")
            return
        
        model_name = "distilbert-base-uncased-finetuned-sst-2-english"
        for attempt in range(self.max_retries):
            try:
                logger.info(f"Loading sentiment model: {model_name} on device: {self.device}")
                self.analyzer = pipeline(
                    "sentiment-analysis",
                    model=model_name,
                    device=-1
                )
                logger.info("Sentiment analysis model loaded successfully.")
                return
            except Exception as e:
                logger.error(f"Attempt {attempt + 1} to load sentiment model failed: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                else:
                    logger.error("All attempts to load sentiment model failed.")
                    self.analyzer = None

    @lru_cache(maxsize=1000)
    def _cached_analyze(self, text: str) -> Tuple[str, float]:
        with self._lock:
            return self._analyze_sentiment(text)

    def _analyze_sentiment(self, text: str) -> Tuple[str, float]:
        if not self.analyzer:
            return "unknown", 0.0
        try:
            result = self.analyzer(text)
            if result and isinstance(result, list):
                pred = result[0]
                return pred.get('label', 'UNKNOWN').upper(), float(pred.get('score', 0.0))
            return "error", 0.0
        except Exception as e:
            logger.warning(f"Sentiment analysis failed: {e}")
            return "error", 0.0

def _get_analyzer() -> SentimentAnalyzer:
    global _analyzer_instance
    if _analyzer_instance is None:
        with _analyzer_lock:
            if _analyzer_instance is None:
                _analyzer_instance = SentimentAnalyzer()
    return _analyzer_instance

def _preprocess_text(text: str) -> str:
    if not isinstance(text, str): return ""
    return re.sub(r'\s+', ' ', text.strip())[:512]

def analyze_sentiment(text_input: str) -> Tuple[str, float]:
    """Analyzes sentiment using a lightweight DistilBERT model."""
    processed_text = _preprocess_text(text_input)
    if not processed_text:
        return "unknown", 0.0
    try:
        analyzer = _get_analyzer()
        return analyzer._cached_analyze(processed_text)
    except Exception as e:
        logger.error(f"Unexpected error in analyze_sentiment: {e}", exc_info=True)
        return "error", 0.0

def health_check() -> dict:
    """Performs a health check on the sentiment analysis system."""
    try:
        analyzer = _get_analyzer()
        sentiment, _ = analyze_sentiment("This is a wonderful product!")
        status = "healthy" if analyzer.analyzer and sentiment == "POSITIVE" else "degraded"
        return {"status": status, "model_loaded": analyzer.analyzer is not None}
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}

_analyzer_instance: Optional[SentimentAnalyzer] = None
_analyzer_lock = threading.Lock()
