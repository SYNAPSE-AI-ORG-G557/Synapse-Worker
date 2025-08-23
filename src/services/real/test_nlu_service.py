# test_nlu_service.py
# Comprehensive test module with detailed reporting

import unittest
import os
import sys
import time
import json
import csv
import random
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import functions from the current module
from src.services.real.nlu_service import (
    analyze_text,
    analyze_text_enhanced,
    analyze_batch,
    get_metrics,
    clear_cache,
    configure_pipeline,
    health_check
)

# ... [Keep the SAMPLE_TEST_CASES and EDGE_CASES definitions exactly as they are] ...
SAMPLE_TEST_CASES = [
    # Expressing happiness (original)
    {
        "text": "I absolutely love this new phone! The camera quality is amazing.",
        "expected": {
            "intent": "express_feeling",
            "sentiment": "POSITIVE",
            "emotion": "joy",
            "entities": ["PRODUCT"]
        }
    },
    # Asking for help (original)
    {
        "text": "Can you help me reset my password? I can't access my account.",
        "expected": {
            "intent": "request_action",
            "sentiment": "NEUTRAL",
            "emotion": "neutral",
            "entities": ["ACTION"]
        }
    },
    # Complaint (original)
    {
        "text": "Your customer service is terrible! I've been waiting for 2 hours!",
        "expected": {
            "intent": "complain_criticize",
            "sentiment": "NEGATIVE",
            "emotion": "anger",
            "entities": ["SERVICE"]
        }
    },
    # Reporting information (original)
    {
        "text": "According to the report, sales increased by 15% last quarter.",
        "expected": {
            "intent": "provide_information",
            "sentiment": "NEUTRAL",
            "emotion": "neutral",
            "entities": ["METRIC"]
        }
    },
    # Greeting (original)
    {
        "text": "Good morning! How are you doing today?",
        "expected": {
            "intent": "greeting_closing",
            "sentiment": "POSITIVE",
            "emotion": "joy"
        }
    },
    # Expressing anxiety (original)
    {
        "text": "I'm feeling anxious about the upcoming presentation.",
        "expected": {
            "intent": "express_feeling",
            "sentiment": "NEGATIVE",
            "emotion": "fear"
        }
    },
    # Weather inquiry
    {
        "text": "What's the weather like tomorrow in New York?",
        "expected": {
            "intent": "request_information",
            "sentiment": "NEUTRAL",
            "emotion": "neutral",
            "entities": ["LOCATION", "DATE"]
        }
    },
    # Order complaint
    {
        "text": "My order hasn't arrived and it's already 3 days late!",
        "expected": {
            "intent": "complain_criticize",
            "sentiment": "NEGATIVE",
            "emotion": "frustration",
            "entities": ["ORDER"]
        }
    },
    # Reminder setup
    {
        "text": "Can you remind me to call John at 5 PM tomorrow?",
        "expected": {
            "intent": "set_reminder",
            "sentiment": "NEUTRAL",
            "emotion": "anticipation",
            "entities": ["PERSON", "TIME", "DATE"]
        }
    },
    # Positive recommendation
    {
        "text": "This new AI assistant is incredibly helpful! I highly recommend it.",
        "expected": {
            "intent": "express_feeling",
            "sentiment": "POSITIVE",
            "emotion": "joy",
            "entities": ["PRODUCT"]
        }
    },
    # Mixed feedback
    {
        "text": "The phone is great, but the battery life is disappointing.",
        "expected": {
            "intent": "give_feedback",
            "sentiment": "MIXED",
            "emotion": "mixed",
            "entities": ["PRODUCT", "FEATURE"]
        }
    },
    # Opinion request
    {
        "text": "Do you think investing in crypto is safe right now?",
        "expected": {
            "intent": "request_opinion",
            "sentiment": "NEUTRAL",
            "emotion": "neutral",
            "entities": ["TOPIC"]
        }
    },
    # Farewell
    {
        "text": "Thanks for your help! Talk to you later.",
        "expected": {
            "intent": "greeting_closing",
            "sentiment": "POSITIVE",
            "emotion": "gratitude"
        }
    },
    # Urgent account issue
    {
        "text": "I can't log into my account! Please fix this immediately!",
        "expected": {
            "intent": "request_action",
            "sentiment": "NEGATIVE",
            "emotion": "anger",
            "entities": ["ACCOUNT"]
        }
    },
    # Advice request
    {
        "text": "What would be the best way to improve my coding skills quickly?",
        "expected": {
            "intent": "request_advice",
            "sentiment": "NEUTRAL",
            "emotion": "anticipation"
        }
    },
    # Technical issue
    {
        "text": "My laptop keeps overheating when I run heavy programs.",
        "expected": {
            "intent": "complain_criticize",
            "sentiment": "NEGATIVE",
            "emotion": "frustration",
            "entities": ["DEVICE", "ISSUE"]
        }
    },
    # Anticipation of features
    {
        "text": "I can't wait to try the new features in the update!",
        "expected": {
            "intent": "express_feeling",
            "sentiment": "POSITIVE",
            "emotion": "anticipation"
        }
    },
    # Factual inquiry
    {
        "text": "Who won the last World Cup in football?",
        "expected": {
            "intent": "request_information",
            "sentiment": "NEUTRAL",
            "emotion": "neutral",
            "entities": ["EVENT", "SPORT"]
        }
    },
    # Stress expression
    {
        "text": "I'm so stressed out with all these deadlines!",
        "expected": {
            "intent": "express_feeling",
            "sentiment": "NEGATIVE",
            "emotion": "stress"
        }
    },
    # Technical troubleshooting
    {
        "text": "Why does my laptop keep freezing every 20 minutes? I lost 3 hours of work!",
        "expected": {
            "intent": "request_troubleshooting",
            "sentiment": "NEGATIVE",
            "emotion": "frustration",
            "entities": ["DEVICE", "TIME_DURATION"]
        }
    },
    # Medical reminder
    {
        "text": "Remind me to call Dr. Patel at 2:30 PM today about my lab results.",
        "expected": {
            "intent": "schedule_reminder",
            "sentiment": "NEUTRAL",
            "emotion": "anticipation",
            "entities": ["PERSON", "TIME", "MEDICAL_TERM"]
        }
    },
    # Multi-command request
    {
        "text": "First, how's traffic to JFK? Second, rebook my meeting from 3PM to 4PM.",
        "expected": {
            "intent": "multi_request",
            "sentiment": "NEUTRAL",
            "emotion": "urgency",
            "entities": ["LOCATION", "EVENT"]
        }
    },
    # Emotional disclosure
    {
        "text": "I've been feeling isolated since moving to Seattle last month.",
        "expected": {
            "intent": "express_feeling",
            "sentiment": "NEGATIVE",
            "emotion": "loneliness",
            "entities": ["LOCATION", "TIME_DURATION"]
        }
    },
    # Technical instructions
    {
        "text": "Walk me through resetting my router - the blinking orange light won't stop.",
        "expected": {
            "intent": "request_instructions",
            "sentiment": "NEUTRAL",
            "emotion": "confusion",
            "entities": ["DEVICE", "STATUS_INDICATOR"]
        }
    },
    # Follow-up inquiry
    {
        "text": "Regarding yesterday's outage: what's the compensation policy?",
        "expected": {
            "intent": "request_policy_info",
            "sentiment": "NEUTRAL",
            "emotion": "expectation",
            "entities": ["INCIDENT_REF", "FINANCIAL_TERM"]
        }
    },
    # Subscription change
    {
        "text": "Switch my newsletter subscription from weekly to monthly starting August.",
        "expected": {
            "intent": "update_preferences",
            "sentiment": "POSITIVE",
            "emotion": "satisfaction",
            "entities": ["SUBSCRIPTION", "DATE"]
        }
    },
    # Financial concern
    {
        "text": "That duplicate $79.99 charge from Amazon on 7/15 seems fraudulent.",
        "expected": {
            "intent": "report_problem",
            "sentiment": "NEGATIVE",
            "emotion": "concern",
            "entities": ["AMOUNT", "ORGANIZATION", "DATE"]
        }
    },
    # Contextual gratitude
    {
        "text": "Thanks for remembering my mom's birthday! What flowers should I send?",
        "expected": {
            "intent": "multi_request",  # express_gratitude + request_recommendation
            "sentiment": "POSITIVE",
            "emotion": "appreciation",
            "entities": ["RELATION", "OCCASION", "PRODUCT_TYPE"]
        }
    },
    # Proactive assistance
    {
        "text": "Based on my meeting with the UX team tomorrow, prep research summaries.",
        "expected": {
            "intent": "anticipatory_request",
            "sentiment": "NEUTRAL",
            "emotion": "professionalism",
            "entities": ["TEAM", "DATE", "DOCUMENT_TYPE"]
        }
    }
]
EDGE_CASES = [
    "",  # Empty string
    "   ",  # Whitespace only
    "A",  # Very short input
    "This is a test " * 100,  # Very long input
    "!@#$%^&*()_+",  # Special characters only
    "1234567890",  # Numbers only
    "I'm not unhappy with the service",  # Negation
    "The product is both good and bad",  # Mixed sentiment
    "I need help NOW!",  # Urgent language
    "The meeting is at 3:30 PM tomorrow",  # Time/date info
]
class TestReporter:
    """Handles test reporting and file generation"""
    def __init__(self):
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.report_dir = "test_reports"
        os.makedirs(self.report_dir, exist_ok=True)
        self.report_data = {
            "overall": {},
            "test_cases": [],
            "edge_cases": [],
            "performance": {},
            "health": {}
        }
    
    def add_test_case(self, text, expected, actual, matches):
        """Add a test case result to the report"""
        self.report_data["test_cases"].append({
            "input": text,
            "expected": expected,
            "actual": actual,
            "matches": matches
        })
    
    def add_edge_case(self, text, result):
        """Add an edge case result to the report"""
        self.report_data["edge_cases"].append({
            "input": text,
            "result": result
        })
    
    def add_performance_metrics(self, metrics):
        """Add performance metrics to the report"""
        self.report_data["performance"] = metrics
    
    def add_health_check(self, health):
        """Add health check results to the report"""
        self.report_data["health"] = health
    
    def add_overall_results(self, accuracy, duration):
        """Add overall test results to the report"""
        self.report_data["overall"] = {
            "accuracy": accuracy,
            "duration": duration,
            "timestamp": self.timestamp
        }
    
    def save_reports(self):
        """Save reports in JSON and CSV formats"""
        # Save JSON report
        json_path = os.path.join(self.report_dir, f"nlu_test_report_{self.timestamp}.json")
        with open(json_path, "w") as f:
            json.dump(self.report_data, f, indent=2)
        
        # Save CSV report for test cases
        csv_path = os.path.join(self.report_dir, f"nlu_test_cases_{self.timestamp}.csv")
        with open(csv_path, "w", newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                "Input Text", "Expected Intent", "Actual Intent", "Intent Match",
                "Expected Sentiment", "Actual Sentiment", "Sentiment Match",
                "Expected Emotion", "Actual Emotion", "Emotion Match",
                "Expected Entities", "Actual Entities", "Entities Match"
            ])
            
            for case in self.report_data["test_cases"]:
                expected = case["expected"]
                actual = case["actual"]
                matches = case["matches"]
                
                writer.writerow([
                    case["input"][:100] + "..." if len(case["input"]) > 100 else case["input"],  # Truncate long text
                    expected.get("intent", ""),
                    actual.get("intent", ""),
                    matches.get("intent", False),
                    expected.get("sentiment", ""),
                    actual.get("sentiment", ""),
                    matches.get("sentiment", False),
                    expected.get("emotion", ""),
                    actual.get("emotion", ""),
                    matches.get("emotion", False),
                    ", ".join(expected.get("entities", [])),
                    ", ".join(actual.get("entities", [])),
                    matches.get("entities", False)
                ])
        
        print(f"\nReports saved to:")
        print(f"  JSON: {json_path}")
        print(f"  CSV: {csv_path}")

class TestNLUPipeline(unittest.TestCase):
    reporter = TestReporter()
    
    @classmethod
    def setUpClass(cls):
        """Run once before all tests"""
        print("\n===== Setting up NLU Pipeline Tests =====")
        cls.start_time = time.time()
        cls.accuracy_result = {"overall_accuracy_percent": "N/A"}  # Default value
        
        # Clear cache before starting tests
        clear_cache()
        
        # Configure pipeline for testing
        configure_pipeline(
            enable_caching=True,
            min_confidence_threshold=0.4,
            enable_preprocessing=True
        )
        
        # Run health check
        health_status = health_check()
        print("Health Status:", json.dumps(health_status, indent=2))
        cls.healthy = health_status.get('pipeline_status') == 'healthy'
        cls.reporter.add_health_check(health_status)
        
        print("=" * 50)
    
    @classmethod
    def tearDownClass(cls):
        """Run after all tests"""
        duration = time.time() - cls.start_time
        print(f"\nTotal test duration: {duration:.2f} seconds")
        cls.reporter.add_overall_results(cls.accuracy_result, duration)
        cls.reporter.save_reports()
    
    def setUp(self):
        """Run before each test"""
        self.test_start_time = time.time()
    
    def tearDown(self):
        """Run after each test"""
        duration = time.time() - self.test_start_time
        print(f"Test completed in {duration:.3f}s")
    
    def test_basic_functionality(self):
        """Test basic pipeline functionality"""
        print("\n[TEST] Basic Functionality")
        text = "I love this product!"
        result = analyze_text(text)
        
        # Check response structure
        self.assertIn('nlu_results', result)
        self.assertIn('pipeline_status', result)
        self.assertEqual(result['pipeline_status'], 'success')
        
        # Check components
        nlu = result['nlu_results']
        self.assertTrue(nlu['intent']['reliable'])
        self.assertTrue(nlu['sentiment']['reliable'])
        self.assertTrue(nlu['emotion']['reliable'])
        
        print(f"Intent: {nlu['intent']['value']} (Confidence: {nlu['intent']['confidence']})")
        print(f"Sentiment: {nlu['sentiment']['value']}")
        print(f"Emotion: {nlu['emotion']['value']}")
    
    def test_enhanced_analysis(self):
        """Test enhanced analysis with multiple attempts"""
        print("\n[TEST] Enhanced Analysis")
        text = "I'm extremely frustrated with this broken device!"
        result = analyze_text_enhanced(text, attempts=3)
        
        # Check response structure
        self.assertIn('nlu_results', result)
        self.assertEqual(result['pipeline_status'], 'success')
        
        # Check components
        nlu = result['nlu_results']
        self.assertEqual(nlu['intent']['value'], 'complain_criticize')
        self.assertEqual(nlu['sentiment']['value'], 'NEGATIVE')
        self.assertEqual(nlu['emotion']['value'], 'anger')
        
        print(f"Text: {text}")
        print(f"Intent: {nlu['intent']['value']}")
        print(f"Confidence: {nlu['intent']['confidence']}")
    
    def test_batch_processing(self):
        """Test batch processing functionality"""
        print("\n[TEST] Batch Processing")
        texts = [
            "How do I return this item?",
            "The quality is excellent, highly recommended!",
            "I'm disappointed with my purchase",
            "What's the weather forecast for tomorrow?"
        ]
        
        results = analyze_batch(texts)
        
        # Verify results count
        self.assertEqual(len(results), len(texts))
        
        # Verify each result
        for i, (text, result) in enumerate(zip(texts, results)):
            self.assertEqual(result['pipeline_status'], 'success')
            print(f"\nResult {i+1} for: '{text}'")
            print(f"Intent: {result['nlu_results']['intent']['value']}")
            print(f"Sentiment: {result['nlu_results']['sentiment']['value']}")
    
    def test_edge_cases(self):
        """Test edge cases and problematic inputs"""
        print("\n[TEST] Edge Cases")
        
        for i, text in enumerate(EDGE_CASES):
            print(f"\nEdge case {i+1}: '{text}'")
            result = analyze_text(text)
            
            # Validate structure
            self.assertIn('pipeline_status', result)
            
            # For empty/whitespace, we expect failed status
            if not text.strip():
                self.assertEqual(result['pipeline_status'], 'failed')
                self.assertIn('error', result)
                print("Status: failed (expected)")
            else:
                self.assertIn('nlu_results', result)
                print(f"Status: {result['pipeline_status']}")
                
                # Check reliability for non-empty text
                if len(text) > 2:
                    nlu = result['nlu_results']
                    self.assertTrue(nlu['intent']['reliable'] or 
                                   nlu['intent']['value'] == 'unknown')
            
            # Add to reporter
            self.reporter.add_edge_case(text, result)
    
    def test_accuracy(self):
        """Test accuracy with sample test cases"""
        if not self.healthy:
            self.skipTest("Skipping accuracy test - pipeline not healthy")
            
        print("\n[TEST] Accuracy Measurement")
        detailed_results = []
        
        for test_case in SAMPLE_TEST_CASES:
            text = test_case.get('text', '')
            expected = test_case.get('expected', {})
            
            if not text:
                continue
                
            # Run analysis
            result = analyze_text_enhanced(text, attempts=2)
            nlu = result.get('nlu_results', {})
            
            # Extract actual results
            actual = {
                "intent": nlu.get('intent', {}).get('value', ''),
                "sentiment": nlu.get('sentiment', {}).get('value', ''),
                "emotion": nlu.get('emotion', {}).get('value', ''),
                "entities": [e.get('label', '') for e in nlu.get('entities', {}).get('value', []) 
                             if isinstance(e, dict)]
            }
            
            # Calculate matches
            matches = {
                "intent": actual["intent"] == expected.get("intent", ""),
                "sentiment": actual["sentiment"] == expected.get("sentiment", ""),
                "emotion": actual["emotion"] == expected.get("emotion", ""),
                "entities": set(actual.get("entities", [])) == set(expected.get("entities", []))
            }
            
            # Print results
            print(f"\nText: {text}")
            print(f"Expected: {expected}")
            print(f"Actual: {actual}")
            print(f"Matches: {matches}")
            
            # Add to detailed results
            detailed_results.append({
                "input": text,
                "expected": expected,
                "actual": actual,
                "matches": matches
            })
            
            # Add to reporter
            self.reporter.add_test_case(text, expected, actual, matches)
        
        # Calculate accuracy
        accuracy_counts = {
            'intent': {'correct': 0, 'total': 0},
            'sentiment': {'correct': 0, 'total': 0},
            'emotion': {'correct': 0, 'total': 0},
            'entities': {'correct': 0, 'total': 0}
        }
        
        for result in detailed_results:
            for component in ['intent', 'sentiment', 'emotion', 'entities']:
                if component in result['expected']:
                    accuracy_counts[component]['total'] += 1
                    if result['matches'].get(component, False):
                        accuracy_counts[component]['correct'] += 1
        
        # Calculate accuracy percentages
        accuracy_report = {}
        for component, counts in accuracy_counts.items():
            if counts['total'] > 0:
                accuracy = (counts['correct'] / counts['total']) * 100
                accuracy_report[component] = {
                    'accuracy_percent': round(accuracy, 2),
                    'correct': counts['correct'],
                    'total': counts['total']
                }
            else:
                accuracy_report[component] = {'accuracy_percent': 0.0, 'correct': 0, 'total': 0}
        
        # Overall accuracy
        total_correct = sum(c['correct'] for c in accuracy_counts.values())
        total_tests = sum(c['total'] for c in accuracy_counts.values())
        overall_accuracy = (total_correct / total_tests * 100) if total_tests > 0 else 0.0
        
        # Save accuracy results
        self.accuracy_result = {
            "accuracy_report": accuracy_report,
            "overall_accuracy_percent": round(overall_accuracy, 2)
        }
        
        # Print summary
        print("\nAccuracy Summary:")
        for component, stats in accuracy_report.items():
            acc = stats['accuracy_percent']
            correct = stats['correct']
            total = stats['total']
            print(f"  {component.title()}: {acc}% ({correct}/{total})")
        print(f"  Overall: {overall_accuracy:.2f}%")
        
        # Save report to file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        with open(f"accuracy_details_{timestamp}.json", "w") as f:
            json.dump({
                "detailed_results": detailed_results,
                "accuracy_summary": self.accuracy_result
            }, f, indent=2)
    
    def test_configuration(self):
        """Test pipeline configuration changes"""
        print("\n[TEST] Configuration")
        
        # Get current config
        health_before = health_check()
        original_threshold = health_before['accuracy_enhancements']['confidence_threshold']
        original_preprocessing = health_before['accuracy_enhancements']['preprocessing_enabled']
        original_calibration = health_before['accuracy_enhancements']['confidence_calibration_enabled']
        
        # Restore original configuration after test
        self.addCleanup(
            configure_pipeline,
            min_confidence_threshold=original_threshold,
            enable_preprocessing=original_preprocessing,
            enable_confidence_calibration=original_calibration
        )
        
        # Change configuration
        configure_pipeline(
            min_confidence_threshold=0.6,
            enable_preprocessing=False,
            enable_confidence_calibration=False
        )
        
        # Verify changes
        health_after = health_check()
        self.assertEqual(health_after['accuracy_enhancements']['confidence_threshold'], 0.6)
        self.assertFalse(health_after['accuracy_enhancements']['preprocessing_enabled'])
        self.assertFalse(health_after['accuracy_enhancements']['confidence_calibration_enabled'])
        
        print("New configuration applied successfully")
    
    def test_performance_metrics(self):
        """Test performance metrics collection"""
        print("\n[TEST] Performance Metrics")
        
        # Run some analyses to generate metrics
        for text in ["Hello world", "How are you?", "I need help"]:
            analyze_text(text)
        
        # Get metrics
        metrics = get_metrics().get('metrics', {})
        self.reporter.add_performance_metrics(metrics)
        
        # Verify metrics structure
        self.assertGreater(metrics.get('total_requests', 0), 0)
        self.assertGreaterEqual(metrics.get('successful_requests', 0), 0)
        self.assertGreaterEqual(metrics.get('cache_hits', 0), 0)
        
        print("\nCurrent Metrics:")
        print(f"Total Requests: {metrics.get('total_requests', 'N/A')}")
        print(f"Successful Requests: {metrics.get('successful_requests', 'N/A')}")
        print(f"Cache Hit Rate: {metrics.get('cache_hit_rate_percent', 'N/A')}%")
        print(f"Average Processing Time: {metrics.get('average_processing_time', 'N/A'):.3f}s")
    
    def test_stress_performance(self):
        """Test pipeline performance under load"""
        if not self.healthy:
            self.skipTest("Skipping stress test - pipeline not healthy")
            
        print("\n[TEST] Stress Performance")
        
        # Generate random test data
        test_phrases = [
            "I love this product",
            "How do I return an item?",
            "The service was terrible",
            "Can you help me with my account?",
            "What's the status of my order?",
            "I'm very happy with the results",
            "This is the worst experience ever",
            "Please cancel my subscription",
            "Where is my package?",
            "The quality exceeds my expectations"
        ]
        
        # Create large batch
        test_batch = [random.choice(test_phrases) for _ in range(100)]
        
        # Run batch processing
        start_time = time.time()
        results = analyze_batch(test_batch)
        duration = time.time() - start_time
        
        # Verify results
        self.assertEqual(len(results), len(test_batch))
        success_count = sum(1 for r in results if r.get('pipeline_status') == 'success')
        success_rate = (success_count / len(test_batch)) * 100
        
        print(f"Processed {len(test_batch)} requests in {duration:.2f} seconds")
        print(f"Success rate: {success_rate:.1f}%")
        print(f"Throughput: {len(test_batch)/duration:.2f} requests/second")
        
        # Performance requirements
        self.assertLess(duration, 30)  # Should process in <30 seconds
        self.assertGreater(success_rate, 90)  # Success rate >90%

if __name__ == '__main__':
    # Create test suite
    suite = unittest.TestSuite()
    
    # Add tests in logical order
    suite.addTest(TestNLUPipeline('test_basic_functionality'))
    suite.addTest(TestNLUPipeline('test_enhanced_analysis'))
    suite.addTest(TestNLUPipeline('test_batch_processing'))
    suite.addTest(TestNLUPipeline('test_edge_cases'))
    suite.addTest(TestNLUPipeline('test_configuration'))
    suite.addTest(TestNLUPipeline('test_performance_metrics'))
    suite.addTest(TestNLUPipeline('test_accuracy'))
    suite.addTest(TestNLUPipeline('test_stress_performance'))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print final metrics
    if result.wasSuccessful():
        print("\n===== FINAL METRICS =====")
        metrics = get_metrics().get('metrics', {})
        for k, v in metrics.items():
            print(f"{k.replace('_', ' ').title()}: {v}")
        
        # Health check
        health = health_check()
        print("\nHealth Status:", health.get('pipeline_status', 'unknown'))
        print("=" * 50)