# nlu_service/nlumethods/intent.py
# Enhanced intent detection with simplified categories

import logging
import threading
import time
import re
import string
from functools import lru_cache
from typing import Optional, Tuple, List, Dict, Set, Any
from collections import defaultdict, Counter
import hashlib

try:
    from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logging.warning("Transformers library not available. Intent detection will be limited.")

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    NLTK_AVAILABLE = True
    try:
        nltk.data.find('corpora/stopwords')
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('punkt', quiet=True)
except ImportError:
    NLTK_AVAILABLE = False
    logging.warning("NLTK not available. Using basic preprocessing.")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class IntentPreprocessor:
    """Advanced preprocessing specifically for intent detection."""
    
    def __init__(self):
        self.stop_words = set()
        self.lemmatizer = None
        
        if NLTK_AVAILABLE:
            try:
                self.stop_words = set(stopwords.words('english'))
                self.lemmatizer = WordNetLemmatizer()
            except Exception as e:
                logger.warning(f"Failed to initialize NLTK components: {e}")
        
        # Enhanced intent patterns
        self.intent_patterns = {
            'express_feeling': [
                r'\b(love|like|hate|dislike|adore|despise|enjoy|prefer|fond)\b',
                r'\b(excited|happy|joy|pleased|delighted|thrilled|ecstatic)\b',
                r'\b(angry|mad|furious|annoyed|irritated|frustrated|upset)\b',
                r'\b(sad|unhappy|depressed|miserable|sorrow|grief|heartbroken)\b',
                r'\b(afraid|scared|frightened|terrified|nervous|anxious|worried)\b',
                r'\b(surprised|shocked|amazed|astonished|astounded|stunned)\b'
            ],
            'provide_information': [
                r'\b(inform|tell|share|state|declare|announce|report|mention|note|explain|describe)\b',
                r'\b(fact|detail|information|data|statistic|figure|number|value|clarify|elaborate)\b',
                r'\b(according|based|source|reference|cite|research|study|survey|define|outline)\b'
            ],
            'request_action': [
                r'\b(please|request|ask|solicit|petition|appeal|beg|urge|plead|need|want)\b',
                r'\b(help|assist|support|aid|facilitate|guide|advise|counsel|show|demonstrate)\b',
                r'\b(do|make|create|build|construct|prepare|arrange|organize|give|provide)\b',
                r'\b(can you|could you|would you|will you|I need|I want|how to|what should)\b'
            ],
            'complain_criticize': [
                r'\b(complain|criticize|critique|censure|condemn|denounce|blame|issue|problem)\b',
                r'\b(fault|flaw|defect|shortcoming|weakness|error|bad|poor|terrible|awful)\b',
                r'\b(horrible|dreadful|atrocious|unacceptable|disappoint|fail|dissatisfy|frustrate)\b',
                r'\b(break|malfunction|crash|glitch|bug|defect|failure|mistake|wrong|not working)\b'
            ],
            'greeting_closing': [
                r'\b(hello|hi|hey|greetings|salutations|howdy|good morning|good afternoon)\b',
                r'\b(good evening|welcome|hi there|hey there|goodbye|bye|farewell|see you)\b',
                r'\b(so long|take care|until next time|thanks|thank you|appreciate|grateful)\b',
                r'\b(cheers|much obliged|sorry|apologize|regret|pardon|excuse|forgive|my bad|oops)\b'
            ]
        }
        
        # Compile patterns for efficiency
        self.compiled_patterns = {
            intent: [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
            for intent, patterns in self.intent_patterns.items()
        }
    
    def extract_linguistic_features(self, text: str) -> Dict[str, float]:
        """Extract features that help with intent classification."""
        text_lower = text.lower()
        words = text.split()
        word_count = len(words)
        
        features = {
            'text_length': len(text),
            'word_count': word_count,
            'avg_word_length': sum(len(w) for w in words) / word_count if word_count else 0,
            'question_score': 1.0 if text.endswith('?') else 0.0,
            'request_score': 0.0,
            'command_score': 0.0,
            'complaint_score': 0.0,
            'greeting_score': 0.0,
            'punctuation_ratio': sum(1 for c in text if c in string.punctuation) / len(text) if text else 0,
            'capitalization_ratio': sum(1 for c in text if c.isupper()) / len(text) if text else 0
        }
        
        # Calculate pattern-based scores
        for intent_type, patterns in self.compiled_patterns.items():
            score = 0.0
            for pattern in patterns:
                matches = pattern.findall(text_lower)
                if matches:
                    score += len(matches) * 0.5  # Weight each match
            features[f'{intent_type}_score'] = score / word_count if word_count else 0.0
        
        return features
    
    def clean_and_normalize(self, text: str) -> str:
        """Enhanced cleaning specifically for intent detection."""
        if not text:
            return ""
        
        # Basic cleaning
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Expand contractions for better understanding
        contractions = {
            "won't": "will not", "can't": "cannot", "n't": " not",
            "i'm": "i am", "you're": "you are", "it's": "it is",
            "that's": "that is", "what's": "what is", "here's": "here is",
            "there's": "there is", "we're": "we are", "they're": "they are"
        }
        
        text_lower = text.lower()
        for contraction, expansion in contractions.items():
            text_lower = text_lower.replace(contraction, expansion)
        
        # Preserve original case for entities but use cleaned version for intent
        cleaned = re.sub(r'[^\w\s\?.!,]', ' ', text_lower)
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        
        # Lemmatization if available
        if self.lemmatizer and len(cleaned.split()) <= 25:  # Increased limit for context
            try:
                words = cleaned.split()
                lemmatized = [self.lemmatizer.lemmatize(word) for word in words]
                cleaned = ' '.join(lemmatized)
            except Exception:
                pass  # Fall back to original if lemmatization fails
        
        return cleaned

class IntentClassifier:
    """Simplified intent classifier with broader categories."""
    
    def __init__(self):
        self.primary_classifier = None
        self.fallback_classifier = None
        self.device = "cpu"
        self.models_loaded = False
        
        # Simplified intent categories
        self.simplified_labels = [
            "express_feeling",        # Positive/negative feelings
            "provide_information",    # Sharing facts or details
            "request_action",         # Asking for something to be done
            "complain_criticize",     # Expressing dissatisfaction
            "greeting_closing"        # Opening/closing conversations
        ]
        
        # Enhanced pattern-based fallback rules
        self.pattern_rules = {
            "express_feeling": [
                r"\b(love|like|hate|dislike|happy|sad|angry|excited|nervous|afraid|joy|sorrow|fear)\b",
                r"\b(anger|surprise|disgust|anticipation|trust|pleased|delighted|thrilled|ecstatic)\b"
            ],
            "provide_information": [
                r"\b(inform|tell|share|state|declare|announce|report|mention|note|explain|describe)\b",
                r"\b(fact|detail|information|data|statistic|figure|number|value|clarify|elaborate)\b"
            ],
            "request_action": [
                r"\b(please|request|ask|help|assist|do|make|create|give|provide|show|find|need|want)\b",
                r"\b(can you|could you|would you|will you|I need|I want|how to|what should|guide me)\b"
            ],
            "complain_criticize": [
                r"\b(complain|criticize|problem|issue|error|wrong|broken|not working|failed|hate)\b",
                r"\b(terrible|awful|worst|disappoint|let down|dissatisfy|frustrate|anger|defect)\b"
            ],
            "greeting_closing": [
                r"\b(hello|hi|hey|greetings|good morning|good afternoon|good evening|welcome)\b",
                r"\b(thanks|thank you|appreciate|grateful|goodbye|bye|farewell|sorry|apologize)\b"
            ]
        }
        
        # Compile patterns
        self.compiled_rules = {}
        for intent, patterns in self.pattern_rules.items():
            self.compiled_rules[intent] = [re.compile(p, re.IGNORECASE) for p in patterns]
    
    def _load_models(self):
        """Load lightweight models optimized for 8GB RAM systems."""
        if not TRANSFORMERS_AVAILABLE:
            logger.error("Cannot load models: transformers not available")
            return
        
        try:
            # Primary model - lightweight and fast for low-resource systems
            """logger.info("Loading primary intent model...")
            self.primary_classifier = pipeline(
                "zero-shot-classification",
                model="facebook/bart-large-mnli",  # Better accuracy
                device=-1,
                truncation=True,
                max_length=256
            )"""
            
            # Fallback model - smaller model as backup
            logger.info("Loading fallback intent model...")
            self.fallback_classifier = pipeline(
                "zero-shot-classification", 
                model="typeform/distilbert-base-uncased-mnli",
                device=-1,
                truncation=True,
                max_length=256
            )
            
            self.models_loaded = True
            logger.info("Intent models loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load intent models: {e}")
            # Try loading just the smallest model
            try:
                logger.info("Trying ultra-lightweight model...")
                self.primary_classifier = pipeline(
                    "zero-shot-classification",
                    model="valhalla/distilbart-mnli-12-1",
                    device=-1,
                    truncation=True,
                    max_length=128
                )
                self.models_loaded = True
                logger.info("Ultra-lightweight model loaded")
            except Exception as e2:
                logger.error(f"Failed to load any intent model: {e2}")
                self.models_loaded = False
    
    def _pattern_based_detection(self, text: str) -> Tuple[str, float]:
        """Fallback pattern-based intent detection."""
        text_lower = text.lower().strip()
        scores = defaultdict(float)
        
        for intent, patterns in self.compiled_rules.items():
            for pattern in patterns:
                matches = pattern.findall(text_lower)
                if matches:
                    scores[intent] += len(matches) * 0.5  # More weight per match
        
        # Boost scores based on position (beginning of text is more important)
        for intent, patterns in self.compiled_rules.items():
            for pattern in patterns:
                if pattern.search(text_lower[:30]):  # First 30 chars
                    scores[intent] += 0.5
        
        if scores:
            best_intent = max(scores.items(), key=lambda x: x[1])
            confidence = min(best_intent[1], 0.85)  # Cap at 0.85 for pattern-based
            return best_intent[0], confidence
        
        return "provide_information", 0.4  # Default to information providing
    
    def _ensemble_prediction(self, text: str) -> Tuple[str, float]:
        """Combine multiple model predictions for better accuracy."""
        predictions = []
        weights = []
        
        # Try primary model with simplified labels
        if self.primary_classifier:
            try:
                result = self.primary_classifier(text, self.simplified_labels, multi_label=False)
                if result and 'labels' in result and 'scores' in result:
                    predictions.append((result['labels'][0], float(result['scores'][0])))
                    weights.append(0.8)  # Highest weight for primary model
            except Exception as e:
                logger.warning(f"Primary model failed: {e}")
        
        # Try fallback model with simplified labels
        if self.fallback_classifier:
            try:
                result = self.fallback_classifier(text, self.simplified_labels, multi_label=False)
                if result and 'labels' in result and 'scores' in result:
                    predictions.append((result['labels'][0], float(result['scores'][0])))
                    weights.append(0.6)  # Medium weight for fallback
            except Exception as e:
                logger.warning(f"Fallback model failed: {e}")
        
        # Pattern-based prediction
        pattern_pred = self._pattern_based_detection(text)
        predictions.append(pattern_pred)
        weights.append(0.3)  # Lowest weight for pattern-based
        
        if not predictions:
            return "provide_information", 0.4  # Default fallback
        
        # Weighted ensemble
        intent_scores = defaultdict(float)
        total_weight = 0.0
        
        for (intent, confidence), weight in zip(predictions, weights):
            intent_scores[intent] += confidence * weight
            total_weight += weight
        
        if intent_scores:
            best_intent = max(intent_scores.items(), key=lambda x: x[1])
            final_confidence = best_intent[1] / total_weight if total_weight > 0 else 0.0
            return best_intent[0], min(final_confidence, 1.0)
        
        return "provide_information", 0.4

    def predict(self, text: str) -> Tuple[str, float]:
        """Main prediction method with ensemble approach."""
        if not text or not text.strip():
            return "unknown", 0.0
        
        if not self.models_loaded:
            self._load_models()
        
        # Use ensemble if models are available, otherwise fall back to patterns
        if self.models_loaded and (self.primary_classifier or self.fallback_classifier):
            return self._ensemble_prediction(text)
        else:
            logger.warning("Falling back to pattern-based detection")
            return self._pattern_based_detection(text)

class IntentDetector:
    """Enhanced thread-safe intent detection with simplified categories."""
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
        
        self.classifier_engine = IntentClassifier()
        self.preprocessor = IntentPreprocessor()
        self.max_retries = 3
        self.retry_delay = 1.0
        
        # Performance tracking
        self.prediction_cache = {}
        self.cache_lock = threading.Lock()
        self.performance_stats = {
            'total_predictions': 0,
            'cache_hits': 0,
            'pattern_fallbacks': 0,
            'model_predictions': 0,
            'failed_predictions': 0
        }
        
        # Context-aware improvements
        self.context_memory = []  # Store recent predictions for context
        self.max_context_size = 10
        
        self.initialized = True
        logger.info("Simplified Intent Detector initialized successfully.")

    def _get_cache_key(self, text: str) -> str:
        """Generate cache key for text."""
        return hashlib.md5(text.encode('utf-8')).hexdigest()

    def _update_context(self, text: str, intent: str, confidence: float):
        """Update context memory for better predictions."""
        context_entry = {
            'text': text[:100],  # Store truncated text
            'intent': intent,
            'confidence': confidence,
            'timestamp': time.time()
        }
        
        self.context_memory.append(context_entry)
        if len(self.context_memory) > self.max_context_size:
            self.context_memory.pop(0)

    def _apply_context_boost(self, text: str, intent: str, confidence: float) -> Tuple[str, float]:
        """Apply context-based confidence boosting."""
        if not self.context_memory:
            return intent, confidence
        
        # Look for similar recent intents
        recent_intents = [ctx['intent'] for ctx in self.context_memory[-3:]]  # Last 3 predictions
        intent_frequency = Counter(recent_intents)
        
        # Boost confidence if this intent appeared recently
        if intent in intent_frequency and intent_frequency[intent] >= 2:
            confidence = min(confidence * 1.15, 1.0)  # Slightly stronger boost
        
        # Check for conversation flow patterns
        if len(self.context_memory) >= 2:
            last_intent = self.context_memory[-1]['intent']
            
            # Enhanced conversation flows
            flow_boosts = {
                ('greeting_closing', 'request_action'): 1.1,
                ('request_action', 'provide_information'): 1.1,
                ('complain_criticize', 'request_action'): 1.15,
                ('provide_information', 'greeting_closing'): 1.1,
                ('express_feeling', 'provide_information'): 1.05,
                ('provide_information', 'request_action'): 1.1
            }
            
            flow_key = (last_intent, intent)
            if flow_key in flow_boosts:
                confidence = min(confidence * flow_boosts[flow_key], 1.0)
        
        return intent, confidence

    @lru_cache(maxsize=2000)
    def _cached_predict(self, text: str) -> Tuple[str, float]:
        """Cached prediction with enhanced processing."""
        processed_text = self.preprocessor.clean_and_normalize(text)
        features = self.preprocessor.extract_linguistic_features(text)
        
        # Get base prediction
        intent, confidence = self.classifier_engine.predict(processed_text)
        
        # Apply feature-based confidence adjustment
        confidence = self._adjust_confidence_by_features(confidence, features, intent)
        
        # Apply context boosting
        intent, confidence = self._apply_context_boost(text, intent, confidence)
        
        # Update context and stats
        self._update_context(text, intent, confidence)
        self.performance_stats['total_predictions'] += 1
        
        if hasattr(self.classifier_engine, 'models_loaded') and self.classifier_engine.models_loaded:
            self.performance_stats['model_predictions'] += 1
        else:
            self.performance_stats['pattern_fallbacks'] += 1
        
        return intent, confidence

    def _adjust_confidence_by_features(self, confidence: float, features: Dict[str, Any], intent: str) -> float:
        """Adjust confidence based on text features and task type."""
        calibrated = confidence
        
        # Adjust based on text length
        if features['word_count'] < 3:  # Very short text
            calibrated *= 0.85
        elif features['word_count'] > 50:  # Very long text
            calibrated *= 0.95
            
        # Intent-specific adjustments
        if intent == "request_action":
            if features['request_score'] > 0:
                calibrated *= 1.15  # Boost if request patterns detected
        elif intent == "complain_criticize":
            if features['complaint_score'] > 0:
                calibrated *= 1.2  # Strong boost for complaint patterns
        elif intent == "greeting_closing":
            if features['greeting_score'] > 0:
                calibrated *= 1.15
                
        # Boost for questions
        if features['question_score'] > 0 and intent == "request_action":
            calibrated = min(calibrated * 1.1, 1.0)
                
        return min(max(calibrated, 0.0), 1.0)

    def predict_with_explanation(self, text: str) -> Dict[str, any]:
        """Predict intent with detailed explanation for debugging."""
        processed_text = self.preprocessor.clean_and_normalize(text)
        features = self.preprocessor.extract_linguistic_features(text)
        
        # Get prediction
        intent, confidence = self._cached_predict(text)
        
        # Pattern analysis
        pattern_matches = {}
        for intent_type, patterns in self.preprocessor.compiled_patterns.items():
            matches = []
            for pattern in patterns:
                found = pattern.findall(text.lower())
                if found:
                    matches.extend(found)
            if matches:
                pattern_matches[intent_type] = matches
        
        return {
            "intent": intent,
            "confidence": confidence,
            "explanation": {
                "original_text": text,
                "processed_text": processed_text,
                "features": features,
                "pattern_matches": pattern_matches,
                "context_history": [ctx['intent'] for ctx in self.context_memory[-3:]],
                "prediction_method": "model_ensemble" if self.classifier_engine.models_loaded else "pattern_based"
            }
        }

# Global instances
_detector_instance: Optional[IntentDetector] = None
_detector_lock = threading.Lock()

def _get_detector() -> IntentDetector:
    global _detector_instance
    if _detector_instance is None:
        with _detector_lock:
            if _detector_instance is None:
                _detector_instance = IntentDetector()
    return _detector_instance

def detect_intent(text_input: str) -> Tuple[str, float]:
    """Enhanced intent detection with preprocessing and ensemble methods."""
    if not isinstance(text_input, str) or not text_input.strip():
        return "unknown", 0.0
    
    try:
        detector = _get_detector()
        return detector._cached_predict(text_input)
    except Exception as e:
        logger.error(f"Unexpected error in detect_intent: {e}", exc_info=True)
        return "error", 0.0

def detect_intent_with_explanation(text_input: str) -> Dict[str, any]:
    """Get intent prediction with detailed explanation."""
    if not isinstance(text_input, str) or not text_input.strip():
        return {"intent": "unknown", "confidence": 0.0, "explanation": {"error": "Invalid input"}}
    
    try:
        detector = _get_detector()
        return detector.predict_with_explanation(text_input)
    except Exception as e:
        logger.error(f"Error in detect_intent_with_explanation: {e}", exc_info=True)
        return {"intent": "error", "confidence": 0.0, "explanation": {"error": str(e)}}

def get_intent_statistics() -> Dict[str, any]:
    """Get performance statistics for intent detection."""
    try:
        detector = _get_detector()
        stats = detector.performance_stats.copy()
        
        # Calculate rates
        total = stats['total_predictions']
        if total > 0:
            stats['cache_hit_rate'] = detector._cached_predict.cache_info().hits / total
            stats['model_usage_rate'] = stats['model_predictions'] / total
            stats['pattern_fallback_rate'] = stats['pattern_fallbacks'] / total
        
        stats['cache_info'] = detector._cached_predict.cache_info()._asdict()
        stats['models_loaded'] = detector.classifier_engine.models_loaded
        
        return stats
    except Exception as e:
        logger.error(f"Error getting intent statistics: {e}")
        return {"error": str(e)}

def clear_intent_cache():
    """Clear the intent detection cache."""
    try:
        detector = _get_detector()
        detector._cached_predict.cache_clear()
        logger.info("Intent detection cache cleared")
    except Exception as e:
        logger.error(f"Error clearing intent cache: {e}")

def configure_intent_detector(**kwargs):
    """Configure intent detector parameters."""
    try:
        detector = _get_detector()
        valid_configs = ['max_retries', 'retry_delay', 'max_context_size']
        
        applied = {}
        for key, value in kwargs.items():
            if key in valid_configs and hasattr(detector, key):
                setattr(detector, key, value)
                applied[key] = value
        
        # Special handling for labels
        if 'candidate_labels' in kwargs:
            detector.classifier_engine.simplified_labels = kwargs['candidate_labels']
            applied['candidate_labels'] = len(kwargs['candidate_labels'])
        
        logger.info(f"Intent detector configured: {applied}")
        return {"configured": applied}
    except Exception as e:
        logger.error(f"Error configuring intent detector: {e}")
        return {"error": str(e)}

def health_check() -> Dict[str, any]:
    """Enhanced health check with detailed diagnostics."""
    try:
        detector = _get_detector()
        
        # Test basic functionality
        test_intent, test_confidence = detect_intent("Can you help me with this problem?")
        
        # Check model status
        models_loaded = detector.classifier_engine.models_loaded
        primary_available = detector.classifier_engine.primary_classifier is not None
        fallback_available = detector.classifier_engine.fallback_classifier is not None
        
        # Determine overall status
        if models_loaded and test_intent == "request_action" and test_confidence > 0.5:
            status = "healthy"
        elif test_intent != "error":
            status = "degraded"  # Pattern-based working but no models
        else:
            status = "unhealthy"
        
        return {
            "status": status,
            "models": {
                "primary_model_loaded": primary_available,
                "fallback_model_loaded": fallback_available,
                "pattern_based_available": True
            },
            "test_result": {
                "intent": test_intent,
                "confidence": test_confidence
            },
            "performance": get_intent_statistics(),
            "transformers_available": TRANSFORMERS_AVAILABLE,
            "nltk_available": NLTK_AVAILABLE
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {"status": "unhealthy", "error": str(e)}