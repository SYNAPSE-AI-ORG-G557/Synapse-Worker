# nlu_service/nlumethods/entity.py
# Production-ready Named Entity Recognition (NER) module.

import logging
import threading
import time
from functools import lru_cache
from typing import Optional, List, Dict, Tuple
import re

try:
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logging.warning("Transformers library not available. NER will be limited.")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class EntityExtractor:
    """Thread-safe, production-ready NER with caching."""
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
            
        self.ner_pipeline = None
        self.device = "cpu"
        self.max_retries = 3
        self.retry_delay = 1.0
        self.min_confidence = 0.7
        self._initialize_model()
        self.initialized = True
    
    def _initialize_model(self):
        if not TRANSFORMERS_AVAILABLE:
            logger.error("Transformers library not available.")
            return
        
        model_name = "dslim/distilbert-NER"
        for attempt in range(self.max_retries):
            try:
                logger.info(f"Loading NER model: {model_name} on device: {self.device}")
                self.ner_pipeline = pipeline(
                    "ner",
                    model=model_name,
                    tokenizer=model_name,
                    device=-1,
                    grouped_entities=True
                )
                logger.info("NER model loaded successfully.")
                return
            except Exception as e:
                logger.error(f"Attempt {attempt + 1} to load NER model failed: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                else:
                    logger.error("All attempts to load NER model failed.")
                    self.ner_pipeline = None

    @lru_cache(maxsize=1000)
    def _cached_extract(self, text: str) -> Tuple[Dict, ...]:
        with self._lock:
            return tuple(self._extract_entities(text))

    def _extract_entities(self, text: str) -> List[Dict]:
        if not self.ner_pipeline:
            return []
        try:
            results = self.ner_pipeline(text)
            if not isinstance(results, list): return []
            
            return [
                {
                    "entity": entity.get('word', '').strip(),
                    "type": entity.get('entity_group', 'UNKNOWN'),
                    "score": f"{entity.get('score', 0.0):.4f}"
                }
                for entity in results if entity.get('score', 0.0) > self.min_confidence
            ]
        except Exception as e:
            logger.warning(f"Entity extraction failed: {e}")
            return []

def _get_extractor() -> EntityExtractor:
    global _extractor_instance
    if _extractor_instance is None:
        with _extractor_lock:
            if _extractor_instance is None:
                _extractor_instance = EntityExtractor()
    return _extractor_instance

def _preprocess_text(text: str) -> str:
    if not isinstance(text, str): return ""
    return re.sub(r'\s+', ' ', text.strip())[:512]

def extract_entities(text_input: str) -> List[Dict]:
    """Extracts named entities using a lightweight NER model."""
    processed_text = _preprocess_text(text_input)
    if not processed_text:
        return []
    try:
        extractor = _get_extractor()
        return list(extractor._cached_extract(processed_text))
    except Exception as e:
        logger.error(f"Unexpected error in extract_entities: {e}", exc_info=True)
        return []

def health_check() -> dict:
    """Performs a health check on the NER system."""
    try:
        extractor = _get_extractor()
        entities = extract_entities("George Washington went to Washington.")
        status = "healthy" if extractor.ner_pipeline and entities else "degraded"
        return {"status": status, "model_loaded": extractor.ner_pipeline is not None}
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}

_extractor_instance: Optional[EntityExtractor] = None
_extractor_lock = threading.Lock()
