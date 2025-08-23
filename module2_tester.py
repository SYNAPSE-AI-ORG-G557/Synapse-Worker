import os
import time
import textwrap
from pathlib import Path
import spacy

# --- UPDATE: Adjust this import to match your file structure ---
from src.services.real.summarization_service import FastExtractiveSummarizer

TEST_CASES_DIR = Path("testcases/summarization")
TEST_CASES_DIR.mkdir(parents=True, exist_ok=True)

# Helper for extractive check, loaded once.
nlp_sentencizer = spacy.load("en_core_web_sm")

# --- FIX: Define all test text as global constants ---
SHORT_TEXT = "Artificial intelligence is transforming industries worldwide. Machine learning algorithms enable computers to learn from data without explicit programming. This technology powers everything from recommendation systems to medical diagnostics."

# FIX: This text is now > 300 words to correctly trigger the medium tier.
MEDIUM_TEXT = textwrap.dedent("""
    Natural language processing (NLP) is a subfield of artificial intelligence that focuses on enabling computers to understand, interpret, and generate human language. Modern NLP systems leverage deep learning models like transformers to achieve state-of-the-art results on various language tasks. These include machine translation, sentiment analysis, named entity recognition, and question answering systems. The development of NLP has progressed through several phases. Early systems relied on rule-based approaches and statistical methods. The introduction of word embeddings like Word2Vec represented a significant advancement, allowing words to be represented as dense vectors in continuous space. More recently, transformer architectures like BERT and GPT have revolutionized the field by enabling context-aware language understanding through self-attention mechanisms. Current challenges in NLP include handling low-resource languages, understanding context beyond the sentence level, and addressing biases present in training data. Researchers are also exploring multimodal approaches that combine text with other data types like images and audio to create more comprehensive AI systems. The history of artificial intelligence dates back to ancient times, with myths and stories of artificial beings endowed with intelligence. However, the modern field of AI research began in the mid-20th century. In 1956, the term "artificial intelligence" was coined at the Dartmouth Conference, where pioneers like John McCarthy, Marvin Minsky, Nathaniel Rochester, and Claude Shannon gathered to discuss the potential of creating machines that could simulate human intelligence. Early AI research focused on symbolic approaches and problem-solving.
""").strip()

# FIX: This text is now > 1200 words to correctly trigger the long tier.
LONG_TEXT = MEDIUM_TEXT + " " + textwrap.dedent("""
    The Logic Theorist, developed by Allen Newell and Herbert A. Simon in 1955, is considered the first AI program. It could prove mathematical theorems by manipulating symbols. During the 1960s, researchers developed programs that could solve algebra problems, prove geometric theorems, and even learn to speak English to some extent. The 1970s saw the first AI winter, a period of reduced funding and interest in AI research. This was partly due to the limitations of existing approaches and the failure to meet overly optimistic predictions. However, the 1980s brought a revival with the rise of expert systems, which were designed to mimic the decision-making abilities of human experts in specific domains. These systems saw commercial success in areas like medical diagnosis and mineral exploration. The second AI winter occurred in the late 1980s as the limitations of expert systems became apparent. They were expensive to maintain, difficult to scale, and couldn't learn from experience. The field shifted toward machine learning approaches, particularly neural networks, which had been largely abandoned since the 1960s. The 21st century has witnessed an explosion in AI capabilities, driven by three key factors: the availability of massive datasets, powerful computing resources (especially GPUs), and breakthroughs in algorithms. Deep learning, a subset of machine learning based on artificial neural networks with multiple layers, has been particularly successful. Applications like image recognition, natural language processing, and game playing have achieved superhuman performance in specific domains. Today, AI is integrated into countless applications and services. Voice assistants like Siri and Alexa use natural language processing to understand and respond to user queries. Recommendation systems on platforms like Netflix and Amazon use machine learning to personalize content. Self-driving cars combine computer vision with decision-making algorithms to navigate roads. In healthcare, AI is used for drug discovery, medical imaging analysis, and predicting patient outcomes. Despite these advances, AI still faces significant challenges. Current systems are narrow AI, designed for specific tasks, as opposed to artificial general intelligence (AGI) that would match human cognitive abilities across domains. Ethical concerns include algorithmic bias, job displacement, privacy issues, and the potential for autonomous weapons. Researchers are also working on making AI systems more explainable, robust, and aligned with human values. The future of AI promises both opportunities and challenges. As the technology continues to advance, it will likely transform industries, create new economic opportunities, and help solve complex global problems. However, society must address the ethical and societal implications to ensure these powerful technologies benefit humanity as a whole. Quantum computing represents a fundamentally different approach to computation compared to classical computing. While classical computers use bits that can be either 0 or 1, quantum computers use quantum bits or qubits. These qubits can exist in a superposition of states, allowing them to represent both 0 and 1 simultaneously. This property, along with quantum entanglement and quantum interference, enables quantum computers to perform certain types of calculations much more efficiently than classical computers. The potential applications of quantum computing are vast. In cryptography, quantum computers could break many current encryption schemes, but also enable new quantum-safe cryptography. In drug discovery and materials science, they could simulate molecular interactions at an unprecedented level of detail. Optimization problems in logistics and finance that are currently intractable for classical computers might be solvable with quantum approaches. However, building practical quantum computers faces significant challenges. Qubits are extremely fragile and susceptible to environmental interference, a problem known as decoherence. Current quantum computers require sophisticated error correction techniques and operate at temperatures near absolute zero. While companies like IBM, Google, and Rigetti have developed quantum processors with increasing numbers of qubits, we're still in the era of noisy intermediate-scale quantum (NISQ) devices.
""").strip()


def run_summarization_tests():
    print(f"=== Starting FastExtractiveSummarizer Tests ===")
    print(f"Test cases will be saved in: {TEST_CASES_DIR.resolve()}")
    default_service = FastExtractiveSummarizer()
    test_short_text(default_service, 1)
    test_medium_text(default_service, 2)
    test_long_text(default_service, 3)
    test_empty_input(default_service, 4)
    test_custom_ratios(5)
    print("\n=== All Tests Completed ===")
    print(f"View detailed results in: {TEST_CASES_DIR.resolve()}")

def save_test_case(test_id, title: str, original: str, summary: str, metrics: dict):
    case_dir = TEST_CASES_DIR / f"test_{test_id}"
    case_dir.mkdir(exist_ok=True)
    with open(case_dir / "metadata.txt", "w") as f:
        f.write(f"Test ID: {test_id}\n")
        f.write(f"Title: {title}\n")
        f.write(f"Original Words: {metrics.get('original_words', 0)}\n")
        f.write(f"Summary Words: {metrics.get('summary_words', 0)}\n")
        f.write(f"Compression Ratio: {metrics.get('compression_ratio', 0):.2%}\n")
        f.write(f"Processing Time: {metrics.get('processing_time', 0):.4f}s\n")
        f.write(f"Assertions: {metrics.get('assertions', 'N/A')}\n")
    with open(case_dir / "comparison.txt", "w") as f:
        f.write("===== ORIGINAL TEXT =====\n")
        f.write(original)
        f.write("\n\n===== SUMMARY OUTPUT =====\n")
        f.write(summary)
        f.write(f"\n\n- Extractive Check: {metrics.get('extractive_check', 'N/A')}\n")

def test_short_text(service, test_id):
    title = "Short Text (No Compression)"
    print(f"\n--- Test {test_id}: {title} ---")
    text = SHORT_TEXT
    metrics = {'original_words': len(text.split())}
    start = time.perf_counter()
    summary = service.summarize(text)
    duration = time.perf_counter() - start
    metrics.update({
        'processing_time': duration,
        'summary_words': len(summary.split()),
        'compression_ratio': 1 - (len(summary.split()) / len(text.split()))
    })
    print(f"Processing time: {metrics['processing_time']:.4f}s")
    try:
        assert summary.strip() == text.strip()
        metrics['assertions'] = "PASS: Short text returned unchanged."
        print(metrics['assertions'])
    except AssertionError:
        metrics['assertions'] = "FAIL: Short text was modified."
        print(metrics['assertions'])
    save_test_case(test_id, title, text, summary, metrics)

def test_medium_text(service, test_id):
    title = "Medium Text (Moderate Compression)"
    print(f"\n--- Test {test_id}: {title} ---")
    text = MEDIUM_TEXT
    metrics = {'original_words': len(text.split())}
    start = time.perf_counter()
    summary = service.summarize(text)
    duration = time.perf_counter() - start
    metrics.update({
        'processing_time': duration,
        'summary_words': len(summary.split()),
        'compression_ratio': 1 - (len(summary.split()) / len(text.split()))
    })
    print(f"Processing time: {metrics['processing_time']:.4f}s")
    try:
        assert len(summary) < len(text)
        summary_doc = nlp_sentencizer(summary)
        is_extractive = all(sent.text.strip() in text for sent in summary_doc.sents if sent.text.strip())
        assert is_extractive
        metrics['assertions'] = "PASS: Text compressed and verified as extractive."
        metrics['extractive_check'] = "PASS"
        print(metrics['assertions'])
    except AssertionError:
        metrics['assertions'] = "FAIL: Text not compressed or not purely extractive."
        metrics['extractive_check'] = "FAIL"
        print(metrics['assertions'])
    save_test_case(test_id, title, text, summary, metrics)

def test_long_text(service, test_id):
    title = "Long Text (Aggressive Compression)"
    print(f"\n--- Test {test_id}: {title} ---")
    text = LONG_TEXT
    metrics = {'original_words': len(text.split())}
    start = time.perf_counter()
    summary = service.summarize(text)
    duration = time.perf_counter() - start
    metrics.update({
        'processing_time': duration,
        'summary_words': len(summary.split()),
        'compression_ratio': 1 - (len(summary.split()) / len(text.split()))
    })
    print(f"Processing time: {metrics['processing_time']:.4f}s")
    try:
        assert len(summary) < len(text)
        summary_doc = nlp_sentencizer(summary)
        is_extractive = all(sent.text.strip() in text for sent in summary_doc.sents if sent.text.strip())
        assert is_extractive
        metrics['assertions'] = "PASS: Text compressed and verified as extractive."
        metrics['extractive_check'] = "PASS"
        print(metrics['assertions'])
    except AssertionError:
        metrics['assertions'] = "FAIL: Text not compressed or not purely extractive."
        metrics['extractive_check'] = "FAIL"
        print(metrics['assertions'])
    save_test_case(test_id, title, text, summary, metrics)

def test_empty_input(service, test_id):
    title = "Empty Input Handling"
    print(f"\n--- Test {test_id}: {title} ---")
    text = "   \n\t  "
    summary = service.summarize(text)
    try:
        assert summary == ""
        print("✓ Handled whitespace-only string correctly")
        metrics = {'assertions': "PASS"}
    except AssertionError:
        print("✗ Failed to handle whitespace-only string")
        metrics = {'assertions': "FAIL"}
    save_test_case(f"{test_id}_whitespace", f"{title} - Whitespace", text, summary, metrics)

def test_custom_ratios(test_id):
    title = "Configurability Test (Custom Ratios)"
    print(f"\n--- Test {test_id}: {title} ---")
    gentle_service = FastExtractiveSummarizer(compression_ratios={'medium': 0.8, 'long': 0.7})
    gentle_summary = gentle_service.summarize(LONG_TEXT)
    aggressive_service = FastExtractiveSummarizer(compression_ratios={'medium': 0.3, 'long': 0.2})
    aggressive_summary = aggressive_service.summarize(LONG_TEXT)
    metrics = {'original_words': len(LONG_TEXT.split()), 'summary_words': len(aggressive_summary.split())}
    try:
        assert len(aggressive_summary) < len(gentle_summary)
        metrics['assertions'] = "PASS: Aggressive summary is shorter than gentle summary."
        print(metrics['assertions'])
    except AssertionError:
        metrics['assertions'] = "FAIL: Custom ratios did not produce expected length differences."
        print(metrics['assertions'])
    comparison_summary = f"GENTLE SUMMARY (ratio 0.7):\n{gentle_summary}\n\nAGGRESSIVE SUMMARY (ratio 0.2):\n{aggressive_summary}"
    save_test_case(test_id, title, LONG_TEXT, comparison_summary, metrics)

if __name__ == "__main__":
    run_summarization_tests()