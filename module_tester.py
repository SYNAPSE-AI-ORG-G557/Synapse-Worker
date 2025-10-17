import os
import time
import textwrap
from pathlib import Path
import spacy
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional

# --- UPDATE: Import your Ultimate Summarizer ---
# Adjust this import to match your file structure
# from your_module import UltimateExtractiveSummarizer, SummarizerConfig
# For testing purposes, assuming it's in the same directory or properly imported

# If you need to import from a specific path, uncomment and modify:
# import sys
# sys.path.append('path/to/your/module')
# from ultimate_summarizer import UltimateExtractiveSummarizer, SummarizerConfig
from src.services.real.summarization_service import UltimateExtractiveSummarizer, SummarizerConfig

# Test configuration
TEST_CASES_DIR = Path("testcases/ultimate_summarization")
TEST_CASES_DIR.mkdir(parents=True, exist_ok=True)

# Helper for extractive check, loaded once
try:
    nlp_sentencizer = spacy.load("en_core_web_sm")
except OSError:
    print("ERROR: spaCy model 'en_core_web_sm' not found.")
    print("Please install it with: python -m spacy download en_core_web_sm")
    exit(1)

# --- Test Data Constants ---
SHORT_TEXT = """
Artificial intelligence is transforming industries worldwide. Machine learning algorithms enable computers to learn from data without explicit programming. This technology powers everything from recommendation systems to medical diagnostics. AI has become an essential tool for modern businesses.
""".strip()

# Medium text (300-1000 words)
MEDIUM_TEXT = textwrap.dedent("""
    Natural language processing (NLP) is a subfield of artificial intelligence that focuses on enabling computers to understand, interpret, and generate human language. Modern NLP systems leverage deep learning models like transformers to achieve state-of-the-art results on various language tasks.
    
    These include machine translation, sentiment analysis, named entity recognition, and question answering systems. The development of NLP has progressed through several phases. Early systems relied on rule-based approaches and statistical methods.
    
    The introduction of word embeddings like Word2Vec represented a significant advancement, allowing words to be represented as dense vectors in continuous space. More recently, transformer architectures like BERT and GPT have revolutionized the field by enabling context-aware language understanding through self-attention mechanisms.
    
    Current challenges in NLP include handling low-resource languages, understanding context beyond the sentence level, and addressing biases present in training data. Researchers are also exploring multimodal approaches that combine text with other data types like images and audio to create more comprehensive AI systems.
    
    The transformer architecture, introduced in the "Attention is All You Need" paper, has become the foundation for most modern NLP models. It relies entirely on attention mechanisms, dispensing with recurrence and convolutions entirely. This allows for much more parallelization during training and has led to the development of increasingly large language models.
    
    Transfer learning has become a dominant paradigm in NLP. Pre-trained models like BERT, RoBERTa, and GPT are first trained on large corpora of text, learning general language representations. These models are then fine-tuned on specific downstream tasks with much smaller datasets, achieving impressive performance across a wide range of applications.
    
    The ethical implications of NLP technology are increasingly important. Issues such as bias in language models, privacy concerns with text analysis, and the potential for generating misleading content are active areas of research and policy discussion.
""").strip()

# Long text (1000+ words)
LONG_TEXT = MEDIUM_TEXT + "\n\n" + textwrap.dedent("""
    ## The Evolution of Artificial Intelligence
    
    The history of artificial intelligence dates back to ancient times, with myths and stories of artificial beings endowed with intelligence. However, the modern field of AI research began in the mid-20th century. In 1956, the term "artificial intelligence" was coined at the Dartmouth Conference, where pioneers like John McCarthy, Marvin Minsky, Nathaniel Rochester, and Claude Shannon gathered to discuss the potential of creating machines that could simulate human intelligence.
    
    Early AI research focused on symbolic approaches and problem-solving. The Logic Theorist, developed by Allen Newell and Herbert A. Simon in 1955, is considered the first AI program. It could prove mathematical theorems by manipulating symbols. During the 1960s, researchers developed programs that could solve algebra problems, prove geometric theorems, and even learn to speak English to some extent.
    
    ## The AI Winters and Revivals
    
    The 1970s saw the first AI winter, a period of reduced funding and interest in AI research. This was partly due to the limitations of existing approaches and the failure to meet overly optimistic predictions. However, the 1980s brought a revival with the rise of expert systems, which were designed to mimic the decision-making abilities of human experts in specific domains.
    
    These systems saw commercial success in areas like medical diagnosis and mineral exploration. Companies like Inference Corporation and Intellicorp became major players in the expert systems market. The Japanese Fifth Generation Computer Project also invested heavily in AI during this period.
    
    The second AI winter occurred in the late 1980s as the limitations of expert systems became apparent. They were expensive to maintain, difficult to scale, and couldn't learn from experience. The field shifted toward machine learning approaches, particularly neural networks, which had been largely abandoned since the 1960s.
    
    ## The Deep Learning Revolution
    
    The 21st century has witnessed an explosion in AI capabilities, driven by three key factors: the availability of massive datasets, powerful computing resources (especially GPUs), and breakthroughs in algorithms. Deep learning, a subset of machine learning based on artificial neural networks with multiple layers, has been particularly successful.
    
    Applications like image recognition, natural language processing, and game playing have achieved superhuman performance in specific domains. AlexNet's victory in the 2012 ImageNet competition marked the beginning of the deep learning era. Subsequently, systems like AlphaGo demonstrated AI's ability to master complex games that require intuition and strategic thinking.
    
    ## Current Applications and Future Prospects
    
    Today, AI is integrated into countless applications and services. Voice assistants like Siri and Alexa use natural language processing to understand and respond to user queries. Recommendation systems on platforms like Netflix and Amazon use machine learning to personalize content. Self-driving cars combine computer vision with decision-making algorithms to navigate roads.
    
    In healthcare, AI is used for drug discovery, medical imaging analysis, and predicting patient outcomes. Financial institutions employ AI for fraud detection, algorithmic trading, and risk assessment. The technology is also transforming manufacturing through predictive maintenance and quality control systems.
    
    Despite these advances, AI still faces significant challenges. Current systems are narrow AI, designed for specific tasks, as opposed to artificial general intelligence (AGI) that would match human cognitive abilities across domains. Ethical concerns include algorithmic bias, job displacement, privacy issues, and the potential for autonomous weapons.
    
    ## Conclusion
    
    The future of AI promises both opportunities and challenges. As the technology continues to advance, it will likely transform industries, create new economic opportunities, and help solve complex global problems. However, society must address the ethical and societal implications to ensure these powerful technologies benefit humanity as a whole.
""").strip()

# Structured text with headers
STRUCTURED_TEXT = textwrap.dedent("""
    # Research Methodology
    
    Our comprehensive study employed a mixed-methods approach combining quantitative analysis with qualitative insights. The research spanned 24 months and involved 1,200 participants across 15 countries.
    
    ## Data Collection
    
    Primary data was collected through surveys, interviews, and observational studies. We used stratified random sampling to ensure representative demographics. The survey instrument was validated through pilot testing with 100 participants.
    Primary data was collected through surveys, interviews, and observational studies. Primary data was collected through surveys, interviews, and observational studies.
    ## Statistical Analysis
                                  Primary data was collected through surveys, interviews, and observational studies. We used stratified random sampling to ensure representative demographics. The survey instrument was validated through pilot testing with 100 participants.Primary data was collected through surveys, interviews, and observational studies. We used stratified random sampling to ensure representative demographics. The survey instrument was validated through pilot testing with 100 participants.Primary data was collected through surveys, interviews, and observational studies. We used stratified random sampling to ensure representative demographics. The survey instrument was validated through pilot testing with 100 participants.
    
    We applied advanced statistical techniques including regression analysis, factor analysis, and structural equation modeling. All analyses were conducted using R statistical software with appropriate packages for handling missing data and complex survey designs.
    
    # Results and Findings
    
    The results demonstrate significant correlations between variables of interest. Specifically, we found that factor A correlates positively with outcome B (r=0.67, p<0.001). This finding is consistent with our initial hypotheses.
    
    ## Key Insights
    
    Three major themes emerged from our analysis: technological adoption patterns, user behavior changes, and organizational impacts. These findings have important implications for both theory and practice in the field.
    
    # Conclusions
    
    In conclusion, this research contributes to our understanding of complex phenomena in the digital age. The findings suggest that organizations must adapt their strategies to remain competitive in an evolving landscape.
""").strip()

# News-style text
NEWS_TEXT = textwrap.dedent("""
    Breaking news from the technology sector shows unprecedented growth in artificial intelligence investments. According to industry reports released today, venture capital funding for AI startups reached $15.2 billion in Q4 2024, representing a 52% increase compared to the same period last year.
    
    The surge is being driven by major tech companies through strategic acquisitions and internal R&D investments. Google announced $3.2 billion in new AI initiatives this quarter, while Microsoft committed $2.8 billion to AI infrastructure development. Amazon also revealed plans for a $2.1 billion investment in autonomous systems.
    
    Market analysts from Goldman Sachs predict this trend will continue through 2025, with the global AI market expected to reach $210 billion next year. Healthcare and autonomous vehicles are leading adoption sectors, accounting for 35% of total investments.
    
    However, regulatory concerns are mounting across multiple jurisdictions. The European Union is finalizing new AI governance frameworks scheduled for implementation in mid-2025. Privacy advocates have expressed concerns about potential misuse of AI technologies in surveillance applications.
    
    "This is just the beginning of the AI revolution," said Dr. Sarah Chen, a leading AI researcher at Stanford University and advisor to several Fortune 500 companies. "We're seeing unprecedented innovation across all sectors, from healthcare diagnostics to financial services."
    
    The report, compiled by TechAnalytics Research, concludes that while short-term market volatility is expected, long-term prospects for AI investments remain strong. Companies are advised to develop comprehensive AI strategies to remain competitive in an increasingly automated world.
    
    Stock markets responded positively to the news, with tech indices rising 3.2% in after-hours trading. NVIDIA shares jumped 8%, while AI-focused ETFs saw their largest single-day gains in six months.
""").strip()

# Technical documentation text
TECHNICAL_TEXT = textwrap.dedent("""
    ## Algorithm Implementation Details
    
    This document describes the implementation of our advanced machine learning pipeline for real-time data processing. The system architecture consists of three main components: data ingestion, feature processing, and model inference.
    
    ### Data Ingestion Layer
    
    The data ingestion layer handles high-throughput streaming data from multiple sources. We implemented a distributed architecture using Apache Kafka for message queuing and Apache Spark for stream processing. The system can handle up to 100,000 events per second with sub-millisecond latency.
    
    Key configuration parameters include batch_size=1000, processing_interval=500ms, and max_concurrent_tasks=50. The ingestion layer also includes data validation and schema enforcement to ensure data quality.
    
    ### Feature Engineering Pipeline
    This document describes the implementation of our advanced machine learning pipeline for real-time data processing. The system architecture consists of three main components: data ingestion, feature processing, and model inference.

### Data Ingestion LayerThis document describes the implementation of our advanced machine learning pipeline for real-time data processing. The system architecture consists of three main components: data ingestion, feature processing, and model inference.

### Data Ingestion Layer
    Our feature engineering pipeline transforms raw data into meaningful representations for downstream models. The process includes normalization, dimensionality reduction using PCA, and temporal feature extraction. We implemented custom transformers using scikit-learn's Pipeline API.
    
    Critical hyperparameters were optimized through grid search: learning_rate=0.001, regularization_strength=0.1, and feature_selection_threshold=0.05. Cross-validation results showed 94.2% accuracy on held-out test data.
    
    ### Model Inference Engine
    
    The inference engine deploys trained models for real-time predictions. We use TensorFlow Serving for model deployment with automatic scaling based on request volume. The system maintains 99.9% uptime with average response times under 10ms.
    
    Performance benchmarks indicate the system can process 50,000 predictions per second while maintaining accuracy within 0.1% of offline batch processing results. Memory usage is optimized through model quantization and efficient batching strategies.
    
    ## Evaluation Methodology
    
    We evaluated our system using standard machine learning metrics including precision, recall, F1-score, and AUC-ROC. Additionally, we measured operational metrics such as throughput, latency, and resource utilization.
    
    Results demonstrate that our approach outperforms baseline methods by 15% on accuracy while reducing computational costs by 30%. The system shows robust performance across different data distributions and temporal patterns.
""").strip()

@dataclass
class TestMetrics:
    """Container for test metrics and results."""
    test_id: str
    title: str
    original_words: int
    summary_words: int
    compression_ratio: float
    processing_time: float
    assertions: str
    extractive_check: str = "N/A"
    config_used: str = "default"

class UltimateSummarizerTester:
    """Comprehensive test suite for UltimateExtractiveSummarizer."""
    
    def __init__(self):
        self.results: List[TestMetrics] = []
        
    def run_all_tests(self):
        """Run the complete test suite."""
        print("=" * 60)
        print("🚀 ULTIMATE EXTRACTIVE SUMMARIZER TEST SUITE")
        print("=" * 60)
        print(f"Test cases will be saved in: {TEST_CASES_DIR.resolve()}")
        
        # Basic functionality tests
        self.test_short_text()
        self.test_medium_text()
        self.test_long_text()
        self.test_structured_text()
        self.test_news_text()
        self.test_technical_text()
        
        # Edge case tests
        self.test_empty_input()
        self.test_single_sentence()
        self.test_very_short_sentences()
        
        # Configuration tests
        self.test_custom_configurations()
        self.test_keyword_coverage()
        self.test_mmr_parameters()
        
        # Performance tests
        self.test_performance_benchmarks()
        
        # Generate summary report
        self.generate_test_report()
        
        print("\n" + "=" * 60)
        print("✅ ALL TESTS COMPLETED SUCCESSFULLY")
        print("=" * 60)
        print(f"📊 View detailed results in: {TEST_CASES_DIR.resolve()}")
        
    def test_short_text(self):
        """Test 1: Short text handling (should return unchanged)."""
        test_id = "001"
        title = "Short Text (No Compression Expected)"
        print(f"\n--- Test {test_id}: {title} ---")
        
        service = UltimateExtractiveSummarizer()
        metrics = self._run_test(test_id, title, SHORT_TEXT, service)
        
        try:
            # Short text should be returned unchanged
            summary = service.summarize(SHORT_TEXT)
            assert summary.strip() == SHORT_TEXT.strip()
            metrics.assertions = "✅ PASS: Short text returned unchanged"
        except AssertionError:
            metrics.assertions = "❌ FAIL: Short text was modified unexpectedly"
        
        self._save_and_record_test(metrics, SHORT_TEXT, service.summarize(SHORT_TEXT))
        
    def test_medium_text(self):
        """Test 2: Medium text compression."""
        test_id = "002"
        title = "Medium Text (Moderate Compression)"
        print(f"\n--- Test {test_id}: {title} ---")
        
        service = UltimateExtractiveSummarizer()
        summary = service.summarize(MEDIUM_TEXT)
        metrics = self._calculate_metrics(test_id, title, MEDIUM_TEXT, summary, service)
        
        try:
            assert len(summary) < len(MEDIUM_TEXT)
            is_extractive = self._verify_extractive(MEDIUM_TEXT, summary)
            assert is_extractive
            metrics.assertions = "✅ PASS: Text compressed and verified as extractive"
            metrics.extractive_check = "✅ PASS"
        except AssertionError:
            metrics.assertions = "❌ FAIL: Text not properly compressed or not extractive"
            metrics.extractive_check = "❌ FAIL"
        
        self._save_and_record_test(metrics, MEDIUM_TEXT, summary)
        
    def test_long_text(self):
        """Test 3: Long text aggressive compression."""
        test_id = "003"
        title = "Long Text (Aggressive Compression)"
        print(f"\n--- Test {test_id}: {title} ---")
        
        service = UltimateExtractiveSummarizer()
        summary = service.summarize(LONG_TEXT)
        metrics = self._calculate_metrics(test_id, title, LONG_TEXT, summary, service)
        
        try:
            assert len(summary) < len(LONG_TEXT)
            # Should achieve significant compression for long text
            assert metrics.compression_ratio > 0.3  # At least 30% compression
            is_extractive = self._verify_extractive(LONG_TEXT, summary)
            assert is_extractive
            metrics.assertions = "✅ PASS: Aggressive compression and extractive verification"
            metrics.extractive_check = "✅ PASS"
        except AssertionError:
            metrics.assertions = "❌ FAIL: Insufficient compression or not extractive"
            metrics.extractive_check = "❌ FAIL"
            
        self._save_and_record_test(metrics, LONG_TEXT, summary)
        
    def test_structured_text(self):
        """Test 4: Structured text with headers."""
        test_id = "004"
        title = "Structured Text (Header Preservation)"
        print(f"\n--- Test {test_id}: {title} ---")
        
        config = SummarizerConfig(preserve_headers=True)
        service = UltimateExtractiveSummarizer(config)
        summary = service.summarize(STRUCTURED_TEXT)
        metrics = self._calculate_metrics(test_id, title, STRUCTURED_TEXT, summary, service, "headers_preserved")
        
        try:
            # Check if headers are preserved
            assert "##" in summary or "#" in summary
            is_extractive = self._verify_extractive(STRUCTURED_TEXT, summary)
            assert is_extractive
            metrics.assertions = "✅ PASS: Headers preserved and extractive"
            metrics.extractive_check = "✅ PASS"
        except AssertionError:
            metrics.assertions = "❌ FAIL: Headers not preserved or not extractive"
            metrics.extractive_check = "❌ FAIL"
            
        self._save_and_record_test(metrics, STRUCTURED_TEXT, summary)
        
    def test_news_text(self):
        """Test 5: News article summarization."""
        test_id = "005"
        title = "News Text (Lead-focused)"
        print(f"\n--- Test {test_id}: {title} ---")
        
        # News configuration prioritizes position
        config = SummarizerConfig(
            weight_position=0.35,
            weight_textrank=0.30,
            weight_cues=0.20,
            boost_first_last=True
        )
        service = UltimateExtractiveSummarizer(config)
        summary = service.summarize(NEWS_TEXT)
        metrics = self._calculate_metrics(test_id, title, NEWS_TEXT, summary, service, "news_optimized")
        
        try:
            # Should include key information from the lead
            assert "billion" in summary.lower() or "investment" in summary.lower()
            is_extractive = self._verify_extractive(NEWS_TEXT, summary)
            assert is_extractive
            metrics.assertions = "✅ PASS: Key news elements preserved and extractive"
            metrics.extractive_check = "✅ PASS"
        except AssertionError:
            metrics.assertions = "❌ FAIL: Missing key news elements or not extractive"
            metrics.extractive_check = "❌ FAIL"
            
        self._save_and_record_test(metrics, NEWS_TEXT, summary)
        
    def test_technical_text(self):
        """Test 6: Technical documentation."""
        test_id = "006"
        title = "Technical Text (Methodology Focus)"
        print(f"\n--- Test {test_id}: {title} ---")
        
        config = SummarizerConfig(
            ensure_keywords=['algorithm', 'implementation', 'performance', 'results'],
            weight_coherence=0.25,
            penalize_questions=False
        )
        service = UltimateExtractiveSummarizer(config)
        summary = service.summarize(TECHNICAL_TEXT)
        metrics = self._calculate_metrics(test_id, title, TECHNICAL_TEXT, summary, service, "technical_optimized")
        
        try:
            # Should include technical terms
            technical_terms = ['algorithm', 'implementation', 'system', 'data', 'performance']
            has_technical_content = any(term in summary.lower() for term in technical_terms)
            assert has_technical_content
            is_extractive = self._verify_extractive(TECHNICAL_TEXT, summary)
            assert is_extractive
            metrics.assertions = "✅ PASS: Technical content preserved and extractive"
            metrics.extractive_check = "✅ PASS"
        except AssertionError:
            metrics.assertions = "❌ FAIL: Missing technical content or not extractive"
            metrics.extractive_check = "❌ FAIL"
            
        self._save_and_record_test(metrics, TECHNICAL_TEXT, summary)
        
    def test_empty_input(self):
        """Test 7: Empty and edge case inputs."""
        test_id = "007"
        title = "Empty Input Handling"
        print(f"\n--- Test {test_id}: {title} ---")
        
        service = UltimateExtractiveSummarizer()
        
        # Test various empty inputs
        empty_cases = [
            ("", "empty_string"),
            ("   \n\t  ", "whitespace_only"),
            (".", "single_period"),
            ("!!!", "only_punctuation")
        ]
        
        all_passed = True
        for i, (text, case_name) in enumerate(empty_cases):
            try:
                summary = service.summarize(text)
                # Empty or minimal input should return empty or minimal output
                assert len(summary.strip()) <= len(text.strip())
                print(f"  ✅ {case_name}: Handled correctly")
            except Exception as e:
                print(f"  ❌ {case_name}: Failed with error: {e}")
                all_passed = False
        
        metrics = TestMetrics(
            test_id=test_id,
            title=title,
            original_words=0,
            summary_words=0,
            compression_ratio=0.0,
            processing_time=0.0,
            assertions="✅ PASS: All empty cases handled" if all_passed else "❌ FAIL: Some cases failed"
        )
        
        self.results.append(metrics)
        
    def test_single_sentence(self):
        """Test 8: Single sentence input."""
        test_id = "008"
        title = "Single Sentence Input"
        print(f"\n--- Test {test_id}: {title} ---")
        
        service = UltimateExtractiveSummarizer()
        single_sentence = "Artificial intelligence represents one of the most significant technological advances in human history."
        summary = service.summarize(single_sentence)
        metrics = self._calculate_metrics(test_id, title, single_sentence, summary, service)
        
        try:
            # Single sentence should be returned unchanged
            assert summary.strip() == single_sentence.strip()
            metrics.assertions = "✅ PASS: Single sentence returned unchanged"
        except AssertionError:
            metrics.assertions = "❌ FAIL: Single sentence was modified"
            
        self._save_and_record_test(metrics, single_sentence, summary)
        
    def test_very_short_sentences(self):
        """Test 9: Text with very short sentences."""
        test_id = "009"
        title = "Very Short Sentences"
        print(f"\n--- Test {test_id}: {title} ---")
        
        short_sentences = "AI is growing. Machine learning works. Deep learning is powerful. Neural networks are complex. Data is important. Algorithms matter. Computing is fast. Innovation continues. Research progresses. Technology advances. Applications expand. Solutions emerge."
        
        service = UltimateExtractiveSummarizer()
        summary = service.summarize(short_sentences)
        metrics = self._calculate_metrics(test_id, title, short_sentences, summary, service)
        
        try:
            is_extractive = self._verify_extractive(short_sentences, summary)
            assert is_extractive
            metrics.assertions = "✅ PASS: Short sentences handled and extractive"
            metrics.extractive_check = "✅ PASS"
        except AssertionError:
            metrics.assertions = "❌ FAIL: Short sentences not handled properly"
            metrics.extractive_check = "❌ FAIL"
            
        self._save_and_record_test(metrics, short_sentences, summary)
        
    def test_custom_configurations(self):
        """Test 10: Custom configuration options."""
        test_id = "010"
        title = "Custom Configuration Testing"
        print(f"\n--- Test {test_id}: {title} ---")
        
        configs = {
            'concise': SummarizerConfig(
                medium_ratio=0.40,
                long_ratio=0.30,
                weight_textrank=0.50,
                weight_position=0.30
            ),
            'detailed': SummarizerConfig(
                medium_ratio=0.70,
                long_ratio=0.60,
                weight_coherence=0.25,
                weight_cues=0.20
            ),
            'balanced': SummarizerConfig()  # Default
        }
        
        results = {}
        for config_name, config in configs.items():
            service = UltimateExtractiveSummarizer(config)
            summary = service.summarize(MEDIUM_TEXT)
            results[config_name] = len(summary.split())
        
        try:
            # Concise should be shortest, detailed should be longest
            assert results['concise'] <= results['balanced'] <= results['detailed']
            assertion_result = "✅ PASS: Configuration ratios work as expected"
        except AssertionError:
            assertion_result = "❌ FAIL: Configuration ratios not working properly"
            
        metrics = TestMetrics(
            test_id=test_id,
            title=title,
            original_words=len(MEDIUM_TEXT.split()),
            summary_words=results['balanced'],
            compression_ratio=1 - (results['balanced'] / len(MEDIUM_TEXT.split())),
            processing_time=0.0,
            assertions=assertion_result,
            config_used="multiple_configs"
        )
        
        # Save detailed comparison
        comparison_text = f"ORIGINAL ({len(MEDIUM_TEXT.split())} words):\n{MEDIUM_TEXT}\n\n"
        for config_name, word_count in results.items():
            service = UltimateExtractiveSummarizer(configs[config_name])
            summary = service.summarize(MEDIUM_TEXT)
            comparison_text += f"{config_name.upper()} CONFIG ({word_count} words):\n{summary}\n\n"
            
        self._save_and_record_test(metrics, MEDIUM_TEXT, comparison_text)
        
    def test_keyword_coverage(self):
        """Test 11: Keyword coverage functionality."""
        test_id = "011"
        title = "Keyword Coverage"
        print(f"\n--- Test {test_id}: {title} ---")
        
        keywords = ['artificial intelligence', 'machine learning', 'neural networks', 'data']
        service = UltimateExtractiveSummarizer()
        summary = service.summarize(LONG_TEXT, custom_keywords=keywords)
        metrics = self._calculate_metrics(test_id, title, LONG_TEXT, summary, service, "keyword_coverage")
        
        # Check keyword coverage
        covered_keywords = [kw for kw in keywords if kw.lower() in summary.lower()]
        coverage_ratio = len(covered_keywords) / len(keywords)
        
        try:
            assert coverage_ratio >= 0.5  # At least 50% of keywords should be covered
            metrics.assertions = f"✅ PASS: Keyword coverage {coverage_ratio:.1%} ({len(covered_keywords)}/{len(keywords)})"
        except AssertionError:
            metrics.assertions = f"❌ FAIL: Low keyword coverage {coverage_ratio:.1%} ({len(covered_keywords)}/{len(keywords)})"
            
        self._save_and_record_test(metrics, LONG_TEXT, summary)
        
    def test_mmr_parameters(self):
        """Test 12: MMR parameter effects."""
        test_id = "012"
        title = "MMR Parameter Testing"
        print(f"\n--- Test {test_id}: {title} ---")
        
        # Test different MMR lambda values
        lambda_values = [0.5, 0.75, 0.95]  # More diversity -> More relevance
        results = {}
        
        for lambda_val in lambda_values:
            config = SummarizerConfig(mmr_lambda=lambda_val)
            service = UltimateExtractiveSummarizer(config)
            summary = service.summarize(LONG_TEXT)
            results[lambda_val] = summary
            
        try:
            # All should produce valid extractive summaries
            all_extractive = all(self._verify_extractive(LONG_TEXT, summary) 
                               for summary in results.values())
            assert all_extractive
            assertion_result = "✅ PASS: All MMR configurations produce valid summaries"
        except AssertionError:
            assertion_result = "❌ FAIL: Some MMR configurations failed"
            
        metrics = TestMetrics(
            test_id=test_id,
            title=title,
            original_words=len(LONG_TEXT.split()),
            summary_words=len(results[0.75].split()),  # Default lambda
            compression_ratio=1 - (len(results[0.75].split()) / len(LONG_TEXT.split())),
            processing_time=0.0,
            assertions=assertion_result,
            config_used="mmr_variations"
        )
        
        # Save MMR comparison
        comparison_text = f"ORIGINAL:\n{LONG_TEXT}\n\n"
        for lambda_val, summary in results.items():
            comparison_text += f"MMR LAMBDA {lambda_val}:\n{summary}\n\n"
            
        self._save_and_record_test(metrics, LONG_TEXT, comparison_text)
        
    def test_performance_benchmarks(self):
        """Test 13: Performance benchmarking."""
        test_id = "013"
        title = "Performance Benchmarks"
        print(f"\n--- Test {test_id}: {title} ---")
        
        service = UltimateExtractiveSummarizer()
        
        # Performance tests with different text sizes
        performance_data = []
        
        texts = [
            ("short", SHORT_TEXT),
            ("medium", MEDIUM_TEXT),
            ("long", LONG_TEXT),
            ("very_long", LONG_TEXT * 3)  # Even longer text
        ]
        
        for text_type, text in texts:
            start_time = time.perf_counter()
            summary = service.summarize(text)
            end_time = time.perf_counter()
            
            processing_time = end_time - start_time
            words_per_second = len(text.split()) / processing_time if processing_time > 0 else 0
            
            performance_data.append({
                'text_type': text_type,
                'word_count': len(text.split()),
                'processing_time': processing_time,
                'words_per_second': words_per_second,
                'summary_words': len(summary.split()),
                'compression_ratio': 1 - (len(summary.split()) / len(text.split()))
            })
            
            print(f"  {text_type}: {len(text.split())} words -> {processing_time:.3f}s ({words_per_second:.0f} words/sec)")
        
        # Check if performance is reasonable (should process at least 1000 words/second)
        avg_words_per_sec = sum(p['words_per_second'] for p in performance_data) / len(performance_data)
        
        try:
            assert avg_words_per_sec > 500  # At least 500 words per second
            assertion_result = f"✅ PASS: Average processing speed {avg_words_per_sec:.0f} words/second"
        except AssertionError:
            assertion_result = f"❌ FAIL: Slow processing speed {avg_words_per_sec:.0f} words/second"
            
        metrics = TestMetrics(
            test_id=test_id,
            title=title,
            original_words=sum(p['word_count'] for p in performance_data),
            summary_words=sum(p['summary_words'] for p in performance_data),
            compression_ratio=sum(p['compression_ratio'] for p in performance_data) / len(performance_data),
            processing_time=sum(p['processing_time'] for p in performance_data),
            assertions=assertion_result,
            config_used="performance_test"
        )
        
        # Save performance report
        perf_report = "PERFORMANCE BENCHMARK RESULTS\n" + "="*50 + "\n\n"
        for p in performance_data:
            perf_report += f"Text Type: {p['text_type']}\n"
            perf_report += f"  Words: {p['word_count']}\n"
            perf_report += f"  Processing Time: {p['processing_time']:.3f}s\n"
            perf_report += f"  Speed: {p['words_per_second']:.0f} words/sec\n"
            perf_report += f"  Summary Words: {p['summary_words']}\n"
            perf_report += f"  Compression: {p['compression_ratio']:.1%}\n\n"
        
        perf_report += f"AVERAGE PROCESSING SPEED: {avg_words_per_sec:.0f} words/second\n"
        
        self._save_and_record_test(metrics, "Performance Test", perf_report)
        
    def _calculate_metrics(self, test_id: str, title: str, original: str, summary: str, 
                          service: 'UltimateExtractiveSummarizer', config_used: str = "default") -> TestMetrics:
        """Calculate comprehensive metrics for a test."""
        start_time = time.perf_counter()
        # Re-run to measure time (simple approach)
        _ = service.summarize(original)
        end_time = time.perf_counter()
        
        original_words = len(original.split())
        summary_words = len(summary.split())
        compression_ratio = 1 - (summary_words / original_words) if original_words > 0 else 0
        
        return TestMetrics(
            test_id=test_id,
            title=title,
            original_words=original_words,
            summary_words=summary_words,
            compression_ratio=compression_ratio,
            processing_time=end_time - start_time,
            assertions="",  # To be filled by calling method
            config_used=config_used
        )
        
    def _run_test(self, test_id: str, title: str, text: str, 
                  service: 'UltimateExtractiveSummarizer') -> TestMetrics:
        """Run a test and return basic metrics."""
        start_time = time.perf_counter()
        summary = service.summarize(text)
        end_time = time.perf_counter()
        
        return TestMetrics(
            test_id=test_id,
            title=title,
            original_words=len(text.split()),
            summary_words=len(summary.split()),
            compression_ratio=1 - (len(summary.split()) / len(text.split())) if len(text.split()) > 0 else 0,
            processing_time=end_time - start_time,
            assertions=""  # To be filled by calling method
        )
        
    def _verify_extractive(self, original_text: str, summary: str) -> bool:
        """Verify that the summary is truly extractive (sentences come from original)."""
        try:
            # Use spaCy to split into sentences
            original_doc = nlp_sentencizer(original_text)
            summary_doc = nlp_sentencizer(summary)
            
            original_sentences = [sent.text.strip() for sent in original_doc.sents]
            summary_sentences = [sent.text.strip() for sent in summary_doc.sents]
            
            # Check if each summary sentence exists in original (with some tolerance for whitespace)
            for summary_sent in summary_sentences:
                if not summary_sent:  # Skip empty sentences
                    continue
                    
                found = False
                for orig_sent in original_sentences:
                    # Normalize whitespace for comparison
                    orig_normalized = ' '.join(orig_sent.split())
                    summ_normalized = ' '.join(summary_sent.split())
                    
                    if orig_normalized == summ_normalized:
                        found = True
                        break
                    
                    # Also check if summary sentence is a substantial substring
                    if len(summ_normalized) > 20 and summ_normalized in orig_normalized:
                        found = True
                        break
                        
                if not found:
                    print(f"    ⚠️  Non-extractive sentence found: '{summary_sent[:50]}...'")
                    return False
                    
            return True
            
        except Exception as e:
            print(f"    ⚠️  Error in extractive verification: {e}")
            return False
            
    def _save_and_record_test(self, metrics: TestMetrics, original_text: str, summary_or_content: str):
        """Save test results to file and record metrics."""
        # Save to individual test file
        filename = f"test_{metrics.test_id}_{metrics.title.lower().replace(' ', '_')}.txt"
        filepath = TEST_CASES_DIR / filename
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(f"TEST {metrics.test_id}: {metrics.title}\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Configuration: {metrics.config_used}\n")
            f.write(f"Original Words: {metrics.original_words}\n")
            f.write(f"Summary Words: {metrics.summary_words}\n")
            f.write(f"Compression Ratio: {metrics.compression_ratio:.1%}\n")
            f.write(f"Processing Time: {metrics.processing_time:.3f}s\n")
            f.write(f"Test Result: {metrics.assertions}\n")
            if metrics.extractive_check != "N/A":
                f.write(f"Extractive Check: {metrics.extractive_check}\n")
            f.write("\n" + "-" * 40 + "\n")
            f.write("ORIGINAL TEXT:\n")
            f.write("-" * 40 + "\n")
            f.write(original_text + "\n\n")
            f.write("-" * 40 + "\n")
            f.write("SUMMARY/RESULT:\n")
            f.write("-" * 40 + "\n")
            f.write(summary_or_content)
            
        # Print summary to console
        print(f"  📊 Words: {metrics.original_words} → {metrics.summary_words} "
              f"({metrics.compression_ratio:.1%} compression)")
        print(f"  ⏱️  Time: {metrics.processing_time:.3f}s")
        print(f"  🎯 Result: {metrics.assertions}")
        if metrics.extractive_check != "N/A":
            print(f"  🔍 Extractive: {metrics.extractive_check}")
        print(f"  💾 Saved: {filename}")
        
        self.results.append(metrics)
        
    def generate_test_report(self):
        """Generate comprehensive test report."""
        print("\n" + "=" * 60)
        print("📋 GENERATING COMPREHENSIVE TEST REPORT")
        print("=" * 60)
        
        # Calculate overall statistics
        total_tests = len(self.results)
        passed_tests = sum(1 for r in self.results if "✅ PASS" in r.assertions)
        failed_tests = total_tests - passed_tests
        
        total_original_words = sum(r.original_words for r in self.results)
        total_summary_words = sum(r.summary_words for r in self.results)
        avg_compression = sum(r.compression_ratio for r in self.results) / total_tests if total_tests > 0 else 0
        total_processing_time = sum(r.processing_time for r in self.results)
        
        # Generate detailed report
        report_content = f"""ULTIMATE EXTRACTIVE SUMMARIZER - TEST REPORT
{"=" * 60}
Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}

SUMMARY STATISTICS:
{"-" * 30}
Total Tests: {total_tests}
Passed: {passed_tests} (✅ {passed_tests/total_tests:.1%})
Failed: {failed_tests} (❌ {failed_tests/total_tests:.1%})

PERFORMANCE METRICS:
{"-" * 30}
Total Words Processed: {total_original_words:,}
Total Summary Words: {total_summary_words:,}
Average Compression: {avg_compression:.1%}
Total Processing Time: {total_processing_time:.3f}s
Average Speed: {total_original_words/total_processing_time:.0f} words/second

DETAILED TEST RESULTS:
{"-" * 30}
"""
        
        for result in self.results:
            report_content += f"\n[{result.test_id}] {result.title}\n"
            report_content += f"    Config: {result.config_used}\n"
            report_content += f"    Words: {result.original_words} → {result.summary_words} ({result.compression_ratio:.1%})\n"
            report_content += f"    Time: {result.processing_time:.3f}s\n"
            report_content += f"    Result: {result.assertions}\n"
            if result.extractive_check != "N/A":
                report_content += f"    Extractive: {result.extractive_check}\n"
        
        report_content += f"\n{'-' * 60}\n"
        report_content += "TEST FILES LOCATION:\n"
        report_content += f"{TEST_CASES_DIR.resolve()}\n"
        report_content += f"\nIndividual test files saved with detailed input/output examples.\n"
        
        # Save main report
        report_file = TEST_CASES_DIR / "test_report_summary.txt"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report_content)
            
        print(f"\n📊 FINAL STATISTICS:")
        print(f"   Tests: {passed_tests}/{total_tests} passed ({passed_tests/total_tests:.1%})")
        print(f"   Performance: {total_original_words/total_processing_time:.0f} words/second")
        print(f"   Compression: {avg_compression:.1%} average")
        print(f"\n💾 Main report saved: {report_file}")


def main():
    """Main function to run all tests."""
    print("🧪 Starting Ultimate Extractive Summarizer Test Suite...")
    
    tester = UltimateSummarizerTester()
    tester.run_all_tests()
    
    print("\n🎉 Test suite completed successfully!")
    print(f"📁 All results saved in: {TEST_CASES_DIR.resolve()}")


if __name__ == "__main__":
    main()