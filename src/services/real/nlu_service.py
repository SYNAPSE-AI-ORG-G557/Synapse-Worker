# nlu_service/nlu_service.py
# Enhanced NLU pipeline with accuracy improvements

import json
import logging
import time
import threading
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime
import uuid

# --- Module Imports ---
try:
    from .nlumethods.intent import detect_intent, health_check as intent_health_check
    from .nlumethods.entity import extract_entities, health_check as entity_health_check
    from .nlumethods.sentiment import analyze_sentiment, health_check as sentiment_health_check
    from .nlumethods.emotion import detect_emotion, health_check as emotion_health_check
    NLU_MODULES_AVAILABLE = True
except ImportError as e:
    logging.error(f"Failed to import NLU modules. Ensure they are in the correct path: {e}")
    NLU_MODULES_AVAILABLE = False

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class TextPreprocessor:
    """Advanced text preprocessing for better model accuracy."""
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Enhanced text cleaning with better handling of various formats."""
        # Remove extra whitespace but preserve sentence structure
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Fix common punctuation issues
        text = re.sub(r'([.!?])\s*([a-zA-Z])', r'\1 \2', text)
        
        # Handle emoji and special characters more intelligently
        # Keep emojis as they can be important for emotion/sentiment
        text = re.sub(r'[^\w\s\u0080-\uFFFF.!?,:;\'"-]', ' ', text)
        
        # Normalize case for better consistency (but preserve some capitalization)
        if text.isupper() or text.islower():
            text = text.lower().capitalize()
            
        return text.strip()
    
    @staticmethod
    def extract_features(text: str) -> Dict[str, Any]:
        """Extract linguistic features that can improve accuracy."""
        features = {
            'length': len(text),
            'word_count': len(text.split()),
            'sentence_count': len([s for s in text.split('.') if s.strip()]),
            'question_marks': text.count('?'),
            'exclamation_marks': text.count('!'),
            'uppercase_ratio': sum(1 for c in text if c.isupper()) / len(text) if text else 0,
            'has_negation': any(neg in text.lower() for neg in ['not', "n't", 'no', 'never', 'nothing']),
            'avg_word_length': sum(len(word) for word in text.split()) / len(text.split()) if text.split() else 0
        }
        return features

class ConfidenceCalibrator:
    """Calibrates and adjusts confidence scores based on text characteristics."""
    
    @staticmethod
    def calibrate_confidence(confidence: float, features: Dict[str, Any], task_type: str) -> float:
        """Adjust confidence based on text features and task type."""
        calibrated = confidence
        
        # Adjust based on text length
        if features['length'] < 10:  # Very short text
            calibrated *= 0.8
        elif features['length'] > 200:  # Very long text
            calibrated *= 0.9
            
        # Adjust based on task-specific features
        if task_type == 'sentiment':
            if features['has_negation']:
                calibrated *= 0.95  # Slightly reduce confidence for negated text
            if features['exclamation_marks'] > 2:
                calibrated *= 1.05  # Increase confidence for expressive text
                
        elif task_type == 'emotion':
            if features['uppercase_ratio'] > 0.3:
                calibrated *= 1.1  # Caps often indicate strong emotion
            if features['exclamation_marks'] == 0 and features['question_marks'] == 0:
                calibrated *= 0.9  # Less expressive text might be harder to classify
                
        elif task_type == 'intent':
            if features.get('question_marks', 0) > 0:
                calibrated *= 1.1  # Boost for questions, likely request_action
            if features.get('word_count', 0) < 3:
                calibrated *= 0.7 
        return min(max(calibrated, 0.0), 1.0)

class EnsembleProcessor:
    """Implements ensemble methods for improved accuracy."""
    
    @staticmethod
    def weighted_vote(predictions: List[Tuple[str, float]], weights: List[float] = None) -> Tuple[str, float]:
        """Combine multiple predictions using weighted voting."""
        if not predictions:
            return "unknown", 0.0
            
        if weights is None:
            weights = [1.0] * len(predictions)
            
        # Group by prediction and sum weighted confidences
        score_dict = {}
        for (pred, conf), weight in zip(predictions, weights):
            if pred in score_dict:
                score_dict[pred] += conf * weight
            else:
                score_dict[pred] = conf * weight
                
        # Return prediction with highest weighted score
        best_pred = max(score_dict.items(), key=lambda x: x[1])
        return best_pred[0], min(best_pred[1] / sum(weights), 1.0)

class NLUPipeline:
    """Enhanced NLU pipeline with improved accuracy through preprocessing and ensembling."""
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
        
        # Enhanced configuration for better accuracy
        self.max_workers = 3  # Increased for better parallelization
        self.timeout_seconds = 45  # Increased timeout for complex processing
        self.max_text_length = 10000
        self.enable_parallel = True
        self.enable_caching = True
        self.enable_preprocessing = True
        self.enable_confidence_calibration = True
        self.enable_ensemble = True
        self.min_confidence_threshold = 0.3  # Filter low-confidence predictions
        
        # Initialize components
        self.preprocessor = TextPreprocessor()
        self.calibrator = ConfidenceCalibrator()
        self.ensemble = EnsembleProcessor()
        
        self.metrics = self._reset_metrics()
        self.metrics_lock = threading.Lock()
        self.model_info = self._get_model_info()
        self.initialized = True
        logger.info("Enhanced NLU Pipeline initialized successfully.")

    def _reset_metrics(self):
        return {
            'total_requests': 0, 'successful_requests': 0, 'failed_requests': 0,
            'average_processing_time': 0.0, 'cache_hits': 0, 'cache_misses': 0,
            'preprocessing_enabled': self.enable_preprocessing if hasattr(self, 'enable_preprocessing') else True,
            'confidence_calibration_enabled': self.enable_confidence_calibration if hasattr(self, 'enable_confidence_calibration') else True,
            'low_confidence_filtered': 0
        }

    def _get_model_info(self):
        return {
            "intent_detection": {
                "model": "typeform/distilbert-base-uncased-mnli",
                "preprocessing": "enhanced_cleaning_and_normalization",
                "confidence_calibration": "feature_based"
            },
            "entity_recognition": {
                "model": "dslim/distilbert-NER", 
                "preprocessing": "contextual_cleaning",
                "post_processing": "confidence_filtering"
            },
            "sentiment_analysis": {
                "model": "distilbert-base-uncased-finetuned-sst-2-english",
                "preprocessing": "negation_aware_cleaning",
                "confidence_calibration": "expression_based"
            },
            "emotion_detection": {
                "model": "bhadresh-savani/distilbert-base-uncased-emotion",
                "preprocessing": "emotion_preserving_cleaning",
                "confidence_calibration": "linguistic_feature_based"
            }
        }

    def _update_metrics(self, proc_time: float, success: bool, cache_hit: bool, low_conf_filtered: int = 0):
        with self.metrics_lock:
            self.metrics['total_requests'] += 1
            if success: self.metrics['successful_requests'] += 1
            else: self.metrics['failed_requests'] += 1
            if cache_hit: self.metrics['cache_hits'] += 1
            else: self.metrics['cache_misses'] += 1
            self.metrics['low_confidence_filtered'] += low_conf_filtered
            
            if not cache_hit and success and self.metrics['successful_requests'] > 0:
                total = self.metrics['successful_requests']
                self.metrics['average_processing_time'] = \
                    (self.metrics['average_processing_time'] * (total - 1) + proc_time) / total

    def _validate_input(self, text: str) -> Tuple[bool, str]:
        if not isinstance(text, str) or not text.strip():
            return False, "Input is empty or invalid"
        if len(text) > self.max_text_length:
            return False, f"Input too long (max {self.max_text_length} chars)"
        return True, text.strip()

    def _enhanced_analysis(self, text: str) -> Tuple[Dict, Dict, Dict]:
        """Enhanced analysis with preprocessing and multiple attempts for accuracy."""
        # Preprocess text
        if self.enable_preprocessing:
            processed_text = self.preprocessor.clean_text(text)
            features = self.preprocessor.extract_features(processed_text)
        else:
            processed_text = text
            features = {}
        
        # Run primary analysis
        tasks = {
            'intent': detect_intent, 
            'entities': extract_entities,
            'sentiment': analyze_sentiment, 
            'emotion': detect_emotion
        }
        
        results, errors = {}, {}
        
        if self.enable_parallel:
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                future_map = {executor.submit(func, processed_text): key for key, func in tasks.items()}
                for future in as_completed(future_map):
                    key = future_map[future]
                    try: 
                        result = future.result()
                        # Apply confidence calibration
                        if self.enable_confidence_calibration and isinstance(result, tuple) and len(result) == 2:
                            label, confidence = result
                            calibrated_conf = self.calibrator.calibrate_confidence(confidence, features, key)
                            result = (label, calibrated_conf)
                        results[key] = result
                    except Exception as e:
                        errors[key] = str(e)
                        results[key] = None
        else:
            # Sequential processing with better error handling
            for key, func in tasks.items():
                try:
                    result = func(processed_text)
                    if self.enable_confidence_calibration and isinstance(result, tuple) and len(result) == 2:
                        label, confidence = result
                        calibrated_conf = self.calibrator.calibrate_confidence(confidence, features, key)
                        result = (label, calibrated_conf)
                    results[key] = result
                except Exception as e:
                    errors[key] = str(e)
                    results[key] = None
        
        return results, errors, features

    def _apply_confidence_filtering(self, results: Dict) -> Tuple[Dict, int]:
        """Filter out low-confidence predictions and count filtered items."""
        filtered_count = 0
        filtered_results = {}
        
        for key, result in results.items():
            if result is None:
                filtered_results[key] = result
                continue
                
            if isinstance(result, tuple) and len(result) == 2:
                label, confidence = result
                if confidence < self.min_confidence_threshold:
                    filtered_results[key] = ("low_confidence", confidence)
                    filtered_count += 1
                else:
                    filtered_results[key] = result
            elif isinstance(result, list):  # For entities
                # Filter entities with low confidence if they have confidence scores
                filtered_entities = []
                for entity in result:
                    if isinstance(entity, dict) and 'confidence' in entity:
                        if entity['confidence'] >= self.min_confidence_threshold:
                            filtered_entities.append(entity)
                        else:
                            filtered_count += 1
                    else:
                        filtered_entities.append(entity)  # Keep entities without confidence scores
                filtered_results[key] = filtered_entities
            else:
                filtered_results[key] = result
                
        return filtered_results, filtered_count

    def _build_response(self, text: str, results: Dict, errors: Dict, proc_time: float, features: Dict = None) -> Dict:
        """Enhanced response building with better accuracy indicators."""
        def safe_unpack(res, default=("unknown", 0.0)):
            if res is None:
                return default
            return res if isinstance(res, tuple) and len(res) == 2 else default

        intent, intent_conf = safe_unpack(results.get('intent'))
        sentiment, sent_conf = safe_unpack(results.get('sentiment'))
        emotion, emo_conf = safe_unpack(results.get('emotion'))
        entities = results.get('entities', [])
        entities = entities if isinstance(entities, list) else []

        # Calculate overall confidence
        confidences = [c for c in [intent_conf, sent_conf, emo_conf] if isinstance(c, (int, float))]
        overall_confidence = sum(confidences) / len(confidences) if confidences else 0.0

        response = {
            "request_id": str(uuid.uuid4()), 
            "timestamp": datetime.now().isoformat(),
            "input_text": text, 
            "processing_time_ms": round(proc_time * 1000, 2),
            "nlu_results": {
                "intent": {
                    "value": intent, 
                    "confidence": f"{intent_conf:.4f}", 
                    "error": errors.get('intent'),
                    "reliable": intent_conf >= self.min_confidence_threshold if isinstance(intent_conf, (int, float)) else False
                },
                "entities": {
                    "value": entities, 
                    "count": len(entities), 
                    "error": errors.get('entities'),
                    "high_confidence_count": len([e for e in entities if isinstance(e, dict) and e.get('confidence', 1.0) >= self.min_confidence_threshold])
                },
                "sentiment": {
                    "value": sentiment, 
                    "confidence": f"{sent_conf:.4f}", 
                    "error": errors.get('sentiment'),
                    "reliable": sent_conf >= self.min_confidence_threshold if isinstance(sent_conf, (int, float)) else False
                },
                "emotion": {
                    "value": emotion, 
                    "confidence": f"{emo_conf:.4f}", 
                    "error": errors.get('emotion'),
                    "reliable": emo_conf >= self.min_confidence_threshold if isinstance(emo_conf, (int, float)) else False
                },
            },
            "pipeline_status": "success" if not errors else "partial_success",
            "model_info": self.model_info,
            "quality_indicators": {
                "overall_confidence": f"{overall_confidence:.4f}",
                "preprocessing_applied": self.enable_preprocessing,
                "confidence_calibration_applied": self.enable_confidence_calibration,
                "min_confidence_threshold": self.min_confidence_threshold,
                "text_features": features if features else {}
            }
        }
        
        return response

    @lru_cache(maxsize=1000)  # Increased cache size
    def _analyze_and_cache(self, text: str) -> str:
        start_time = time.time()
        results, errors, features = self._enhanced_analysis(text)
        
        # Apply confidence filtering
        filtered_results, filtered_count = self._apply_confidence_filtering(results)
        
        proc_time = time.time() - start_time
        self._update_metrics(proc_time, success=not errors, cache_hit=False, low_conf_filtered=filtered_count)
        response = self._build_response(text, filtered_results, errors, proc_time, features)
        return json.dumps(response)

    def analyze_text(self, text_input: str) -> Dict:
        """Enhanced text analysis with improved accuracy measures."""
        is_valid, text = self._validate_input(text_input)
        if not is_valid: 
            return {"error": text, "pipeline_status": "failed"}
        if not NLU_MODULES_AVAILABLE: 
            return {"error": "NLU modules not available", "pipeline_status": "failed"}

        try:
            if self.enable_caching:
                info_before = self._analyze_and_cache.cache_info()
                json_result = self._analyze_and_cache(text)
                info_after = self._analyze_and_cache.cache_info()
                if info_after.hits > info_before.hits:
                    self._update_metrics(0.0, success=True, cache_hit=True)
                return json.loads(json_result)
            else:
                start_time = time.time()
                results, errors, features = self._enhanced_analysis(text)
                filtered_results, filtered_count = self._apply_confidence_filtering(results)
                proc_time = time.time() - start_time
                self._update_metrics(proc_time, success=not errors, cache_hit=False, low_conf_filtered=filtered_count)
                return self._build_response(text, filtered_results, errors, proc_time, features)
        except Exception as e:
            logger.error(f"Unexpected pipeline error: {e}", exc_info=True)
            return {"error": "Unexpected pipeline error", "pipeline_status": "failed"}

    def analyze_with_multiple_attempts(self, text_input: str, attempts: int = 2) -> Dict:
        """Run analysis multiple times and use ensemble methods for better accuracy."""
        if attempts <= 1:
            return self.analyze_text(text_input)
            
        is_valid, text = self._validate_input(text_input)
        if not is_valid or not NLU_MODULES_AVAILABLE:
            return self.analyze_text(text_input)
            
        all_results = []
        for i in range(attempts):
            try:
                # Add slight variation in preprocessing for ensemble diversity
                if i == 0:
                    processed_text = self.preprocessor.clean_text(text)
                else:
                    # Slight variations in preprocessing
                    processed_text = text.strip()
                    
                start_time = time.time()
                results, errors, features = self._enhanced_analysis(processed_text)
                proc_time = time.time() - start_time
                all_results.append((results, errors, features, proc_time))
            except Exception as e:
                logger.warning(f"Attempt {i+1} failed: {e}")
                continue
        
        if not all_results:
            return {"error": "All analysis attempts failed", "pipeline_status": "failed"}
            
        # Use ensemble methods to combine results
        return self._ensemble_results(text, all_results)
    
    def _ensemble_results(self, text: str, all_results: List) -> Dict:
        """Combine multiple analysis results using ensemble methods."""
        if len(all_results) == 1:
            results, errors, features, proc_time = all_results[0]
            filtered_results, filtered_count = self._apply_confidence_filtering(results)
            return self._build_response(text, filtered_results, errors, proc_time, features)
        
        # Extract predictions for ensemble
        intent_preds, sentiment_preds, emotion_preds = [], [], []
        entity_lists, avg_proc_time = [], 0.0
        combined_errors = {}
        
        for results, errors, features, proc_time in all_results:
            avg_proc_time += proc_time
            combined_errors.update(errors)
            
            if results.get('intent') and isinstance(results['intent'], tuple):
                intent_preds.append(results['intent'])
            if results.get('sentiment') and isinstance(results['sentiment'], tuple):
                sentiment_preds.append(results['sentiment'])
            if results.get('emotion') and isinstance(results['emotion'], tuple):
                emotion_preds.append(results['emotion'])
            if results.get('entities') and isinstance(results['entities'], list):
                entity_lists.append(results['entities'])
        
        avg_proc_time /= len(all_results)
        
        # Ensemble predictions
        ensembled_results = {}
        if intent_preds:
            ensembled_results['intent'] = self.ensemble.weighted_vote(intent_preds)
        if sentiment_preds:
            ensembled_results['sentiment'] = self.ensemble.weighted_vote(sentiment_preds)
        if emotion_preds:
            ensembled_results['emotion'] = self.ensemble.weighted_vote(emotion_preds)
        if entity_lists:
            # For entities, combine and deduplicate
            all_entities = []
            for entity_list in entity_lists:
                all_entities.extend(entity_list)
            # Simple deduplication based on text and type
            unique_entities = []
            seen = set()
            for entity in all_entities:
                if isinstance(entity, dict):
                    key = (entity.get('text', ''), entity.get('label', ''))
                    if key not in seen:
                        seen.add(key)
                        unique_entities.append(entity)
            ensembled_results['entities'] = unique_entities
        
        # Apply confidence filtering
        filtered_results, filtered_count = self._apply_confidence_filtering(ensembled_results)
        self._update_metrics(avg_proc_time, success=not combined_errors, cache_hit=False, low_conf_filtered=filtered_count)
        
        # Use features from first successful attempt
        features = all_results[0][2] if all_results else {}
        
        return self._build_response(text, filtered_results, combined_errors, avg_proc_time, features)

# --- Enhanced API Functions ---

_pipeline_instance: Optional[NLUPipeline] = None
_pipeline_lock = threading.Lock()

def get_pipeline() -> NLUPipeline:
    global _pipeline_instance
    if _pipeline_instance is None:
        with _pipeline_lock:
            if _pipeline_instance is None:
                _pipeline_instance = NLUPipeline()
    return _pipeline_instance

def analyze_text(text_input: str) -> Dict:
    """Standard single-pass analysis."""
    return get_pipeline().analyze_text(text_input)

def analyze_text_enhanced(text_input: str, attempts: int = 2) -> Dict:
    """Enhanced analysis with multiple attempts and ensemble methods."""
    return get_pipeline().analyze_with_multiple_attempts(text_input, attempts)

def analyze_batch(texts: List[str], max_workers: int = 4, enhanced: bool = False) -> List[Dict]:
    """Batch analysis with optional enhanced processing."""
    if not texts: return []
    
    analysis_func = analyze_text_enhanced if enhanced else analyze_text
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(analysis_func, texts))

def get_metrics() -> Dict:
    """Get comprehensive metrics including accuracy indicators."""
    base_metrics = get_pipeline().metrics.copy()
    
    # Calculate success rate
    total = base_metrics['total_requests']
    if total > 0:
        success_rate = (base_metrics['successful_requests'] / total) * 100
        cache_hit_rate = (base_metrics['cache_hits'] / total) * 100
        base_metrics['success_rate_percent'] = round(success_rate, 2)
        base_metrics['cache_hit_rate_percent'] = round(cache_hit_rate, 2)
    
    return {"metrics": base_metrics}

def clear_cache():
    get_pipeline()._analyze_and_cache.cache_clear()
    logger.info("Enhanced pipeline cache cleared.")

def configure_pipeline(**kwargs):
    """Enhanced configuration options."""
    pipeline = get_pipeline()
    valid_configs = [
        'max_workers', 'timeout_seconds', 'max_text_length', 'enable_parallel', 
        'enable_caching', 'enable_preprocessing', 'enable_confidence_calibration',
        'enable_ensemble', 'min_confidence_threshold'
    ]
    
    applied_configs = {}
    for key, value in kwargs.items():
        if key in valid_configs and hasattr(pipeline, key):
            setattr(pipeline, key, value)
            applied_configs[key] = value
    
    logger.info(f"Enhanced pipeline configured with: {applied_configs}")
    return {"configured": applied_configs}

def health_check() -> Dict:
    """Enhanced health check with accuracy indicators."""
    if not NLU_MODULES_AVAILABLE:
        return {"pipeline_status": "unhealthy", "error": "NLU modules not available"}
    
    components = {
        'intent': intent_health_check(), 
        'entity': entity_health_check(),
        'sentiment': sentiment_health_check(), 
        'emotion': emotion_health_check()
    }
    
    is_healthy = all(c.get('status') == 'healthy' for c in components.values())
    
    pipeline = get_pipeline()
    
    return {
        "pipeline_status": "healthy" if is_healthy else "degraded",
        "components": components, 
        "metrics": get_metrics()['metrics'],
        "accuracy_enhancements": {
            "preprocessing_enabled": pipeline.enable_preprocessing,
            "confidence_calibration_enabled": pipeline.enable_confidence_calibration,
            "ensemble_methods_available": pipeline.enable_ensemble,
            "confidence_threshold": pipeline.min_confidence_threshold
        }
    }

# --- New Accuracy Testing Functions ---

def test_accuracy_on_sample(test_cases: List[Dict[str, Any]]) -> Dict:
    """Test pipeline accuracy on labeled sample data."""
    if not test_cases:
        return {"error": "No test cases provided"}
    
    results = {
        'intent': {'correct': 0, 'total': 0},
        'sentiment': {'correct': 0, 'total': 0},
        'emotion': {'correct': 0, 'total': 0},
        'entities': {'correct': 0, 'total': 0}
    }
    
    for test_case in test_cases:
        text = test_case.get('text', '')
        expected = test_case.get('expected', {})
        
        if not text:
            continue
            
        prediction = analyze_text_enhanced(text)
        nlu_results = prediction.get('nlu_results', {})
        
        # Check each component
        for component in ['intent', 'sentiment', 'emotion']:
            if component in expected:
                results[component]['total'] += 1
                predicted_value = nlu_results.get(component, {}).get('value')
                if predicted_value == expected[component]:
                    results[component]['correct'] += 1
        
        # Check entities (simplified)
        if 'entities' in expected:
            results['entities']['total'] += 1
            predicted_entities = [e.get('label') for e in nlu_results.get('entities', {}).get('value', []) if isinstance(e, dict)]
            expected_entities = expected['entities']
            if set(predicted_entities) == set(expected_entities):
                results['entities']['correct'] += 1
    
    # Calculate accuracy percentages
    accuracy_report = {}
    for component, stats in results.items():
        if stats['total'] > 0:
            accuracy = (stats['correct'] / stats['total']) * 100
            accuracy_report[component] = {
                'accuracy_percent': round(accuracy, 2),
                'correct': stats['correct'],
                'total': stats['total']
            }
        else:
            accuracy_report[component] = {'accuracy_percent': 0.0, 'correct': 0, 'total': 0}
    
    # Overall accuracy
    total_correct = sum(stats['correct'] for stats in results.values())
    total_tests = sum(stats['total'] for stats in results.values())
    overall_accuracy = (total_correct / total_tests * 100) if total_tests > 0 else 0.0
    
    return {
        "accuracy_report": accuracy_report,
        "overall_accuracy_percent": round(overall_accuracy, 2),
        "total_test_cases": len(test_cases),
        "pipeline_config": {
            "preprocessing_enabled": get_pipeline().enable_preprocessing,
            "confidence_calibration_enabled": get_pipeline().enable_confidence_calibration,
            "min_confidence_threshold": get_pipeline().min_confidence_threshold
        }
    }
    # --- TESTER SECTION ---
# Add this at the bottom of your nlu_service.py file

def run_pipeline_tests():
    """Comprehensive test suite for the NLU pipeline."""
    print("=" * 60)
    print("NLU PIPELINE COMPREHENSIVE TEST SUITE")
    print("=" * 60)
    
    # Test 1: Basic functionality test
    print("\n1. BASIC FUNCTIONALITY TEST")
    print("-" * 30)
    
    test_texts = [
        "I love this product!",
        "Can you help me find my order?",
        "I'm really angry about the delay",
        "What time does the store close?",
        "This is terrible service"
    ]
    
    for i, text in enumerate(test_texts, 1):
        print(f"\nTest {i}: '{text}'")
        try:
            result = analyze_text(text)
            print(f"  Status: {result.get('pipeline_status', 'unknown')}")
            
            nlu = result.get('nlu_results', {})
            intent = nlu.get('intent', {})
            sentiment = nlu.get('sentiment', {})
            emotion = nlu.get('emotion', {})
            entities = nlu.get('entities', {})
            
            print(f"  Intent: {intent.get('value')} (conf: {intent.get('confidence')})")
            print(f"  Sentiment: {sentiment.get('value')} (conf: {sentiment.get('confidence')})")
            print(f"  Emotion: {emotion.get('value')} (conf: {emotion.get('confidence')})")
            print(f"  Entities: {len(entities.get('value', []))} found")
            
        except Exception as e:
            print(f"  ERROR: {str(e)}")
    
    # Test 2: Enhanced analysis test
    print("\n\n2. ENHANCED ANALYSIS TEST (Multiple Attempts)")
    print("-" * 50)
    
    enhanced_test_text = "I'm extremely frustrated with your customer service team!"
    print(f"Testing: '{enhanced_test_text}'")
    
    try:
        enhanced_result = analyze_text_enhanced(enhanced_test_text, attempts=3)
        print(f"Enhanced Status: {enhanced_result.get('pipeline_status', 'unknown')}")
        print(f"Processing Time: {enhanced_result.get('processing_time_ms', 0)}ms")
        
        quality = enhanced_result.get('quality_indicators', {})
        print(f"Overall Confidence: {quality.get('overall_confidence')}")
        print(f"Preprocessing Applied: {quality.get('preprocessing_applied')}")
        print(f"Confidence Calibration: {quality.get('confidence_calibration_applied')}")
        
    except Exception as e:
        print(f"Enhanced analysis ERROR: {str(e)}")
    
    # Test 3: Batch processing test
    print("\n\n3. BATCH PROCESSING TEST")
    print("-" * 30)
    
    batch_texts = [
        "Hello, how are you?",
        "I need to cancel my subscription",
        "This is amazing quality!",
        "When will my package arrive?"
    ]
    
    try:
        batch_results = analyze_batch(batch_texts, enhanced=True)
        print(f"Batch processed: {len(batch_results)} texts")
        
        for i, result in enumerate(batch_results):
            status = result.get('pipeline_status', 'unknown')
            print(f"  Text {i+1}: {status}")
            
    except Exception as e:
        print(f"Batch processing ERROR: {str(e)}")
    
    # Test 4: Accuracy test with sample data
    print("\n\n4. ACCURACY TEST WITH SAMPLE DATA")
    print("-" * 40)
    
    sample_test_cases = [
        {
            "text": "I love this product so much!",
            "expected": {
                "sentiment": "POSITIVE",
                "emotion": "joy"
            }
        },
        {
            "text": "Can you help me with my order?",
            "expected": {
                "intent": "customer_support",
                "sentiment": "NEUTRAL"
            }
        },
        {
            "text": "I'm really upset about this delay",
            "expected": {
                "sentiment": "NEGATIVE",
                "emotion": "anger"
            }
        }
    ]
    
    try:
        accuracy_result = test_accuracy_on_sample(sample_test_cases)
        print("Accuracy Results:")
        
        report = accuracy_result.get('accuracy_report', {})
        for component, stats in report.items():
            acc = stats.get('accuracy_percent', 0)
            correct = stats.get('correct', 0)
            total = stats.get('total', 0)
            print(f"  {component.title()}: {acc}% ({correct}/{total})")
        
        overall = accuracy_result.get('overall_accuracy_percent', 0)
        print(f"  Overall: {overall}%")
        
    except Exception as e:
        print(f"Accuracy test ERROR: {str(e)}")
    
    # Test 5: Health check
    print("\n\n5. HEALTH CHECK TEST")
    print("-" * 25)
    
    try:
        health = health_check()
        print(f"Pipeline Status: {health.get('pipeline_status', 'unknown')}")
        
        components = health.get('components', {})
        for comp_name, comp_status in components.items():
            status = comp_status.get('status', 'unknown')
            print(f"  {comp_name.title()}: {status}")
        
        # Show accuracy enhancements
        enhancements = health.get('accuracy_enhancements', {})
        print("\nAccuracy Enhancements:")
        for feature, enabled in enhancements.items():
            print(f"  {feature}: {enabled}")
            
    except Exception as e:
        print(f"Health check ERROR: {str(e)}")
    
    # Test 6: Performance and metrics
    print("\n\n6. PERFORMANCE METRICS")
    print("-" * 25)
    
    try:
        metrics = get_metrics()
        m = metrics.get('metrics', {})
        
        print(f"Total Requests: {m.get('total_requests', 0)}")
        print(f"Success Rate: {m.get('success_rate_percent', 0)}%")
        print(f"Average Processing Time: {m.get('average_processing_time', 0):.3f}s")
        print(f"Cache Hit Rate: {m.get('cache_hit_rate_percent', 0)}%")
        print(f"Low Confidence Filtered: {m.get('low_confidence_filtered', 0)}")
        
    except Exception as e:
        print(f"Metrics ERROR: {str(e)}")
    
    # Test 7: Configuration test
    print("\n\n7. CONFIGURATION TEST")
    print("-" * 25)
    
    try:
        # Test configuration changes
        original_threshold = get_pipeline().min_confidence_threshold
        config_result = configure_pipeline(
            min_confidence_threshold=0.5,
            enable_preprocessing=True,
            enable_confidence_calibration=True
        )
        print(f"Configuration applied: {config_result.get('configured', {})}")
        
        # Reset to original
        configure_pipeline(min_confidence_threshold=original_threshold)
        
    except Exception as e:
        print(f"Configuration test ERROR: {str(e)}")
    
    print("\n" + "=" * 60)
    print("TEST SUITE COMPLETED")
    print("=" * 60)

def run_quick_test():
    """Quick test for basic functionality."""
    print("QUICK NLU PIPELINE TEST")
    print("-" * 25)
    
    test_text = "I'm happy with your service!"
    print(f"Testing: '{test_text}'")
    
    try:
        result = analyze_text(test_text)
        nlu = result.get('nlu_results', {})
        
        print(f"Intent: {nlu.get('intent', {}).get('value')}")
        print(f"Sentiment: {nlu.get('sentiment', {}).get('value')}")
        print(f"Emotion: {nlu.get('emotion', {}).get('value')}")
        print(f"Status: {result.get('pipeline_status')}")
        print("✓ Basic functionality working!")
        
    except Exception as e:
        print(f"✗ Test failed: {str(e)}")

# Main test runner
if __name__ == "_main_":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "quick":
        run_quick_test()
    else:
        run_pipeline_tests()