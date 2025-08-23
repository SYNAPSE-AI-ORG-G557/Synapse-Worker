"""
Ultimate Production-Ready Extractive Summarizer
Combines the best features from both implementations with enhanced performance and accuracy.

Key Features:
- Multi-factor scoring (TextRank + Position + Length + Cues + Coherence)
- Advanced MMR with optimized similarity computation
- Section-aware processing with header preservation
- Intelligent redundancy removal
- Flexible configuration with smart defaults
- Production-ready error handling and logging
- High accuracy with minimal computational overhead

Dependencies:
pip install spacy pytextrank scikit-learn numpy
python -m spacy download en_core_web_sm
"""

import logging
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Set
import warnings

import spacy
from spacy.language import Language
from spacy.tokens import Doc, Span, Token

# Optional dependencies with graceful fallbacks
try:
    import pytextrank
    _HAS_PYTEXTRANK = True
except ImportError:
    _HAS_PYTEXTRANK = False
    warnings.warn("pytextrank not available. Using fallback scoring.", ImportWarning)

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np
    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("UltimateSummarizer")

@dataclass
class SummarizerConfig:
    """Comprehensive configuration for the summarizer with smart defaults."""
    
    # Text length thresholds (words)
    short_threshold: int = 300
    medium_threshold: int = 1000
    long_threshold: int = 2500
    
    # Compression ratios by text length
    medium_ratio: float = 0.60
    long_ratio: float = 0.45
    very_long_ratio: float = 0.35
    
    # Scoring weights (must sum to 1.0)
    weight_textrank: float = 0.40
    weight_position: float = 0.20
    weight_length: float = 0.15
    weight_cues: float = 0.15
    weight_coherence: float = 0.10
    
    # MMR parameters
    mmr_lambda: float = 0.75  # Balance between relevance and diversity
    similarity_threshold: float = 0.85  # Redundancy threshold
    
    # Sentence preferences
    ideal_sentence_length: int = 20  # words
    length_penalty_sigma: float = 8.0
    
    # Safety limits
    max_sentences: int = 50
    min_sentences: int = 1
    
    # Section handling
    preserve_headers: bool = True
    header_prefix: str = "## "
    
    # Advanced features
    ensure_keywords: List[str] = field(default_factory=list)
    boost_first_last: bool = True
    penalize_questions: bool = True
    
    # Model configuration
    spacy_model: str = "en_core_web_sm"
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        weights = [self.weight_textrank, self.weight_position, self.weight_length, 
                  self.weight_cues, self.weight_coherence]
        if abs(sum(weights) - 1.0) > 0.01:
            raise ValueError(f"Weights must sum to 1.0, got {sum(weights):.3f}")
        
        if not (0 < self.mmr_lambda <= 1):
            raise ValueError("mmr_lambda must be in (0, 1]")
            
        if not (self.short_threshold < self.medium_threshold < self.long_threshold):
            raise ValueError("Thresholds must be in ascending order")

class UltimateExtractiveSummarizer:
    """
    Ultimate production-ready extractive summarizer combining advanced techniques
    with optimized performance and high accuracy.
    """
    
    # Comprehensive cue phrase detection
    CUE_PHRASES = {
        'conclusion': {'in conclusion', 'to conclude', 'in summary', 'to summarize', 
                      'overall', 'in the end', 'finally', 'ultimately'},
        'importance': {'importantly', 'significantly', 'notably', 'crucially', 
                      'the key', 'the main', 'essential', 'critical'},
        'results': {'results show', 'findings indicate', 'we found', 'research shows',
                   'studies reveal', 'evidence suggests', 'data indicates'},
        'contrast': {'however', 'although', 'despite', 'nevertheless', 'on the other hand',
                    'in contrast', 'whereas', 'while'},
        'causation': {'therefore', 'thus', 'consequently', 'as a result', 'hence',
                     'due to', 'because of', 'leads to'}
    }
    
    def __init__(self, config: Optional[SummarizerConfig] = None):
        """Initialize the summarizer with optimal configuration."""
        self.config = config or SummarizerConfig()
        self._setup_nlp()
        self._precompile_patterns()
        
        logger.info(f"UltimateSummarizer initialized with model '{self.config.spacy_model}'")
        logger.info(f"Features: TextRank={_HAS_PYTEXTRANK}, Sklearn={_HAS_SKLEARN}")
    
    def _setup_nlp(self):
        """Initialize spaCy pipeline with optimal configuration."""
        try:
            self.nlp: Language = spacy.load(self.config.spacy_model)
            
            # Add TextRank if available
            if _HAS_PYTEXTRANK and "textrank" not in self.nlp.pipe_names:
                self.nlp.add_pipe("textrank", last=True)
                
        except OSError as e:
            logger.error(f"spaCy model '{self.config.spacy_model}' not found.")
            raise RuntimeError(
                f"Please install the model: python -m spacy download {self.config.spacy_model}"
            ) from e
    
    def _precompile_patterns(self):
        """Precompile regex patterns for performance."""
        self.header_pattern = re.compile(r'^\s*#{1,6}\s+(.+)$|^(.+)\n\s*[-=]{3,}\s*$', re.MULTILINE)
        self.whitespace_pattern = re.compile(r'\s+')
        self.sentence_enders = re.compile(r'[.!?]+\s*$')
    
    def summarize(self, text: str, target_sentences: Optional[int] = None, 
                  custom_keywords: Optional[List[str]] = None) -> str:
        """
        Generate an extractive summary with optimal accuracy and performance.
        
        Args:
            text: Input text to summarize
            target_sentences: Override automatic sentence count calculation
            custom_keywords: Additional keywords to ensure coverage
            
        Returns:
            High-quality extractive summary
        """
        start_time = time.perf_counter()
        
        # Input validation and preprocessing
        text = self._preprocess_text(text)
        if not text:
            logger.warning("Empty or invalid input text")
            return ""
        
        word_count = len(text.split())
        logger.info(f"Processing {word_count} words")
        
        # Early return for short texts
        if word_count < self.config.short_threshold:
            logger.info("Text below threshold - returning original")
            return text
        
        # Process with spaCy
        try:
            doc = self.nlp(text)
        except Exception as e:
            logger.error(f"spaCy processing failed: {e}")
            return text
        
        sentences = list(doc.sents)
        if len(sentences) <= 1:
            return text
        
        # Extract sections and metadata
        sections = self._extract_sections(text)
        sentence_metadata = self._build_sentence_metadata(doc, sentences, sections)
        
        # Calculate target sentence count
        if target_sentences is None:
            target_sentences = self._calculate_target_sentences(word_count, len(sentences))
        
        target_sentences = max(self.config.min_sentences, 
                              min(target_sentences, self.config.max_sentences, len(sentences)))
        
        # Multi-factor scoring
        scores = self._compute_comprehensive_scores(doc, sentences, sentence_metadata)
        
        # Keywords handling
        keywords = list(self.config.ensure_keywords)
        if custom_keywords:
            keywords.extend(custom_keywords)
        
        # Advanced selection with MMR and keyword coverage
        selected_indices = self._select_sentences_mmr(
            sentences, scores, target_sentences, keywords
        )
        
        # Generate final summary
        summary = self._generate_summary(sentences, selected_indices, sections, 
                                       sentence_metadata)
        
        elapsed = time.perf_counter() - start_time
        logger.info(f"Summarization completed in {elapsed:.3f}s - "
                   f"Selected {len(selected_indices)}/{len(sentences)} sentences")
        
        return summary
    
    def _preprocess_text(self, text: str) -> str:
        """Clean and normalize input text."""
        if not text or not text.strip():
            return ""
        
        # Normalize whitespace
        text = self.whitespace_pattern.sub(' ', text.strip())
        
        # Remove excessive newlines but preserve paragraph structure
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        
        return text
    
    def _extract_sections(self, text: str) -> List[Dict[str, str]]:
        """Extract sections with headers using multiple patterns."""
        sections = []
        lines = text.split('\n')
        current_title = ""
        current_content = []
        
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            
            # Check for markdown-style headers
            header_match = re.match(r'^#{1,6}\s+(.+)$', line)
            if header_match:
                if current_content or current_title:
                    sections.append({
                        'title': current_title,
                        'content': '\n'.join(current_content).strip()
                    })
                current_title = header_match.group(1)
                current_content = []
                i += 1
                continue
            
            # Check for underline-style headers
            if (i + 1 < len(lines) and line and 
                re.match(r'^[-=]{3,}$', lines[i + 1].strip())):
                if current_content or current_title:
                    sections.append({
                        'title': current_title,
                        'content': '\n'.join(current_content).strip()
                    })
                current_title = line
                current_content = []
                i += 2
                continue
            
            current_content.append(lines[i])
            i += 1
        
        # Add final section
        if current_content or current_title:
            sections.append({
                'title': current_title,
                'content': '\n'.join(current_content).strip()
            })
        
        # Ensure we have at least one section
        if not sections:
            sections = [{'title': '', 'content': text}]
        
        return sections
    
    def _build_sentence_metadata(self, doc: Doc, sentences: List[Span], 
                                sections: List[Dict[str, str]]) -> List[Dict]:
        """Build comprehensive metadata for each sentence."""
        metadata = []
        
        # Build section character ranges
        section_ranges = []
        text_pos = 0
        for section in sections:
            content = section['content']
            start_pos = doc.text.find(content, text_pos)
            if start_pos >= 0:
                end_pos = start_pos + len(content)
                section_ranges.append((start_pos, end_pos, len(section_ranges)))
                text_pos = end_pos
            else:
                section_ranges.append((text_pos, text_pos + len(content), len(section_ranges)))
                text_pos += len(content)
        
        for i, sent in enumerate(sentences):
            # Find which section this sentence belongs to
            section_idx = 0
            for start, end, idx in section_ranges:
                if start <= sent.start_char < end:
                    section_idx = idx
                    break
            
            # Count sentences in this section up to this point
            sentences_in_section = sum(1 for j, s in enumerate(sentences[:i+1])
                                     if any(start <= s.start_char < end 
                                           for start, end, idx in section_ranges 
                                           if idx == section_idx))
            
            metadata.append({
                'global_index': i,
                'section_index': section_idx,
                'position_in_section': sentences_in_section - 1,
                'word_count': len([t for t in sent if not t.is_space]),
                'char_start': sent.start_char,
                'char_end': sent.end_char,
                'is_question': sent.text.strip().endswith('?'),
                'has_numbers': any(t.like_num for t in sent),
                'proper_noun_count': sum(1 for t in sent if t.pos_ == 'PROPN')
            })
        
        return metadata
    
    def _calculate_target_sentences(self, word_count: int, sentence_count: int) -> int:
        """Calculate optimal number of sentences for summary."""
        if word_count < self.config.medium_threshold:
            ratio = self.config.medium_ratio
        elif word_count < self.config.long_threshold:
            ratio = self.config.long_ratio
        else:
            ratio = self.config.very_long_ratio
        
        target = max(1, int(sentence_count * ratio))
        return min(target, self.config.max_sentences)
    
    def _compute_comprehensive_scores(self, doc: Doc, sentences: List[Span], 
                                    metadata: List[Dict]) -> List[float]:
        """Compute multi-factor sentence scores with optimal weighting."""
        n_sentences = len(sentences)
        
        # Individual scoring components
        textrank_scores = self._score_textrank(doc, sentences)
        position_scores = self._score_position(metadata)
        length_scores = self._score_length_preference(sentences)
        cue_scores = self._score_cue_phrases(sentences)
        coherence_scores = self._score_coherence(sentences, metadata)
        
        # Normalize all scores to [0, 1]
        def normalize(scores):
            if not scores or max(scores) == 0:
                return [0.0] * len(scores)
            max_score = max(scores)
            return [s / max_score for s in scores]
        
        textrank_norm = normalize(textrank_scores)
        position_norm = normalize(position_scores)
        length_norm = normalize(length_scores)
        cue_norm = normalize(cue_scores)
        coherence_norm = normalize(coherence_scores)
        
        # Weighted combination
        final_scores = []
        for i in range(n_sentences):
            score = (
                self.config.weight_textrank * textrank_norm[i] +
                self.config.weight_position * position_norm[i] +
                self.config.weight_length * length_norm[i] +
                self.config.weight_cues * cue_norm[i] +
                self.config.weight_coherence * coherence_norm[i]
            )
            
            # Apply penalties
            if self.config.penalize_questions and metadata[i]['is_question']:
                score *= 0.8
                
            final_scores.append(score)
        
        return final_scores
    
    def _score_textrank(self, doc: Doc, sentences: List[Span]) -> List[float]:
        """Compute TextRank-based importance scores."""
        scores = [0.0] * len(sentences)
        
        if not _HAS_PYTEXTRANK:
            # Fallback: simple TF-IDF based scoring
            return self._fallback_importance_scoring(sentences)
        
        try:
            sentence_map = {id(sent): i for i, sent in enumerate(sentences)}
            
            for phrase in doc._.phrases:
                phrase_rank = getattr(phrase, 'rank', 0.0)
                for chunk in phrase.chunks:
                    sent_idx = sentence_map.get(id(chunk.sent))
                    if sent_idx is not None:
                        scores[sent_idx] += phrase_rank
                        
        except Exception as e:
            logger.warning(f"TextRank scoring failed: {e}")
            return self._fallback_importance_scoring(sentences)
        
        return scores
    
    def _fallback_importance_scoring(self, sentences: List[Span]) -> List[float]:
        """Fallback importance scoring when TextRank is unavailable."""
        if not _HAS_SKLEARN:
            # Basic word frequency scoring
            return self._basic_frequency_scoring(sentences)
        
        try:
            # TF-IDF based scoring
            texts = [sent.text for sent in sentences]
            vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
            tfidf_matrix = vectorizer.fit_transform(texts)
            
            # Sum TF-IDF scores for each sentence
            scores = np.array(tfidf_matrix.sum(axis=1)).flatten()
            return scores.tolist()
            
        except Exception:
            return self._basic_frequency_scoring(sentences)
    
    def _basic_frequency_scoring(self, sentences: List[Span]) -> List[float]:
        """Basic word frequency-based scoring as final fallback."""
        # Count word frequencies across all sentences
        word_freq = Counter()
        for sent in sentences:
            for token in sent:
                if (token.is_alpha and not token.is_stop and 
                    len(token.text) > 2):
                    word_freq[token.lemma_.lower()] += 1
        
        # Score sentences by sum of word frequencies
        scores = []
        for sent in sentences:
            score = sum(word_freq.get(token.lemma_.lower(), 0)
                       for token in sent
                       if token.is_alpha and not token.is_stop)
            scores.append(score)
        
        return scores
    
    def _score_position(self, metadata: List[Dict]) -> List[float]:
        """Score sentences based on their structural position."""
        scores = []
        section_counts = defaultdict(int)
        
        # Count sentences per section
        for meta in metadata:
            section_counts[meta['section_index']] += 1
        
        for meta in metadata:
            section_idx = meta['section_index']
            pos_in_section = meta['position_in_section']
            total_in_section = section_counts[section_idx]
            
            if total_in_section == 1:
                score = 1.0
            else:
                # Higher score for early sentences, bonus for last
                early_score = 1.0 - (pos_in_section / max(1, total_in_section - 1))
                last_bonus = 0.3 if pos_in_section == total_in_section - 1 else 0.0
                score = max(0.0, early_score) + last_bonus
            
            # Boost first and last sentences of entire document
            if self.config.boost_first_last:
                if meta['global_index'] == 0:
                    score += 0.2
                elif meta['global_index'] == len(metadata) - 1:
                    score += 0.1
            
            scores.append(score)
        
        return scores
    
    def _score_length_preference(self, sentences: List[Span]) -> List[float]:
        """Score sentences based on optimal length."""
        scores = []
        ideal = self.config.ideal_sentence_length
        sigma = self.config.length_penalty_sigma
        
        for sent in sentences:
            length = len([t for t in sent if not t.is_space])
            # Gaussian penalty around ideal length
            penalty = math.exp(-((length - ideal) ** 2) / (2 * sigma ** 2))
            scores.append(penalty)
        
        return scores
    
    def _score_cue_phrases(self, sentences: List[Span]) -> List[float]:
        """Score sentences based on presence of important cue phrases."""
        scores = []
        
        for sent in sentences:
            text_lower = sent.text.lower()
            score = 0.0
            
            # Check each category of cue phrases
            for category, phrases in self.CUE_PHRASES.items():
                category_weight = {
                    'conclusion': 1.0,
                    'importance': 0.8,
                    'results': 0.9,
                    'contrast': 0.6,
                    'causation': 0.7
                }.get(category, 0.5)
                
                for phrase in phrases:
                    if phrase in text_lower:
                        score += category_weight
                        break  # Only count once per category
            
            scores.append(score)
        
        return scores
    
    def _score_coherence(self, sentences: List[Span], metadata: List[Dict]) -> List[float]:
        """Score sentences based on coherence indicators."""
        scores = []
        
        for i, sent in enumerate(sentences):
            score = 0.0
            meta = metadata[i]
            
            # Proper nouns indicate specific, important content
            if meta['proper_noun_count'] > 0:
                score += 0.3 * min(meta['proper_noun_count'], 3)
            
            # Numbers often indicate important facts
            if meta['has_numbers']:
                score += 0.2
            
            # Sentences with good entity density
            entities = [ent for ent in sent.ents if ent.label_ in 
                       {'PERSON', 'ORG', 'GPE', 'MONEY', 'PERCENT', 'DATE'}]
            if entities:
                score += 0.1 * min(len(entities), 5)
            
            scores.append(score)
        
        return scores
    
    def _select_sentences_mmr(self, sentences: List[Span], scores: List[float],
                             target_count: int, keywords: List[str]) -> List[int]:
        """Select sentences using MMR with keyword coverage."""
        if target_count >= len(sentences):
            return list(range(len(sentences)))
        
        selected = []
        remaining = set(range(len(sentences)))
        
        # Start with highest scoring sentence
        best_idx = max(remaining, key=lambda i: scores[i])
        selected.append(best_idx)
        remaining.remove(best_idx)
        
        # Precompute similarity matrix if sklearn is available
        similarity_matrix = None
        if _HAS_SKLEARN:
            try:
                texts = [sent.text for sent in sentences]
                vectorizer = TfidfVectorizer(stop_words='english', max_features=500)
                tfidf_matrix = vectorizer.fit_transform(texts)
                similarity_matrix = cosine_similarity(tfidf_matrix)
            except Exception:
                pass
        
        # MMR selection
        while len(selected) < target_count and remaining:
            best_score = -float('inf')
            best_idx = None
            
            for candidate in remaining:
                relevance = scores[candidate]
                
                # Calculate redundancy
                if similarity_matrix is not None:
                    redundancy = max(similarity_matrix[candidate][sel] 
                                   for sel in selected)
                else:
                    # Fallback: spaCy similarity if vectors available
                    redundancy = 0.0
                    if sentences[candidate].has_vector:
                        redundancies = []
                        for sel in selected:
                            if sentences[sel].has_vector:
                                sim = sentences[candidate].similarity(sentences[sel])
                                redundancies.append(sim)
                        redundancy = max(redundancies) if redundancies else 0.0
                
                # MMR score
                mmr_score = (self.config.mmr_lambda * relevance - 
                            (1 - self.config.mmr_lambda) * redundancy)
                
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = candidate
            
            if best_idx is not None:
                selected.append(best_idx)
                remaining.remove(best_idx)
        
        # Ensure keyword coverage
        if keywords:
            selected = self._ensure_keyword_coverage(sentences, scores, selected, 
                                                   keywords, target_count)
        
        return selected
    
    def _ensure_keyword_coverage(self, sentences: List[Span], scores: List[float],
                                selected: List[int], keywords: List[str],
                                target_count: int) -> List[int]:
        """Ensure important keywords are covered in the summary."""
        selected_set = set(selected)
        keyword_coverage = set()
        
        # Check which keywords are already covered
        for idx in selected:
            text_lower = sentences[idx].text.lower()
            for kw in keywords:
                if kw.lower() in text_lower:
                    keyword_coverage.add(kw.lower())
        
        missing_keywords = [kw for kw in keywords 
                           if kw.lower() not in keyword_coverage]
        
        if not missing_keywords:
            return selected
        
        # Find best sentences for missing keywords
        for keyword in missing_keywords:
            candidates = [(i, scores[i]) for i, sent in enumerate(sentences)
                         if i not in selected_set and 
                         keyword.lower() in sent.text.lower()]
            
            if candidates:
                best_candidate = max(candidates, key=lambda x: x[1])[0]
                
                if len(selected) < target_count:
                    selected.append(best_candidate)
                    selected_set.add(best_candidate)
                else:
                    # Replace lowest scoring sentence that doesn't contain keywords
                    replaceable = [idx for idx in selected 
                                 if not any(kw.lower() in sentences[idx].text.lower() 
                                          for kw in keywords)]
                    if replaceable:
                        worst_idx = min(replaceable, key=lambda i: scores[i])
                        selected.remove(worst_idx)
                        selected.append(best_candidate)
                        selected_set.remove(worst_idx)
                        selected_set.add(best_candidate)
        
        return selected
    
    def _generate_summary(self, sentences: List[Span], selected_indices: List[int],
                         sections: List[Dict[str, str]], 
                         metadata: List[Dict]) -> str:
        """Generate the final summary with proper formatting."""
        if not selected_indices:
            return ""
        
        # Group sentences by section
        sentences_by_section = defaultdict(list)
        for idx in selected_indices:
            section_idx = metadata[idx]['section_index']
            sentences_by_section[section_idx].append(idx)
        
        # Sort sentences within each section by original order
        for section_indices in sentences_by_section.values():
            section_indices.sort(key=lambda i: metadata[i]['global_index'])
        
        # Build summary
        summary_parts = []
        
        for section_idx in sorted(sentences_by_section.keys()):
            # Add section header if configured
            if (self.config.preserve_headers and 
                sections[section_idx]['title'].strip()):
                header = f"{self.config.header_prefix}{sections[section_idx]['title']}"
                summary_parts.append(header)
            
            # Add sentences from this section
            for sent_idx in sentences_by_section[section_idx]:
                text = sentences[sent_idx].text.strip()
                # Clean up whitespace
                text = self.whitespace_pattern.sub(' ', text)
                summary_parts.append(text)
        
        return '\n'.join(summary_parts).strip()

# Example usage and testing
if __name__ == "__main__":
    # Sample configuration for different use cases
    configs = {
        'balanced': SummarizerConfig(),

        
        'concise': SummarizerConfig(
            medium_ratio=0.40,
            long_ratio=0.30,
            very_long_ratio=0.25,
            weight_textrank=0.50,
            weight_position=0.30,
            weight_length=0.10,
            weight_cues=0.10
        ),
        
        'detailed': SummarizerConfig(
            medium_ratio=0.70,
            long_ratio=0.55,
            very_long_ratio=0.45,
            weight_coherence=0.20,
            weight_cues=0.25
        ),
        
        'technical': SummarizerConfig(
            penalize_questions=False,
            ensure_keywords=['method', 'result', 'conclusion', 'analysis'],
            weight_cues=0.25,
            weight_coherence=0.20
        )
    }
    
    # Test with sample text
    sample_text = """
    # Introduction
    
    Artificial intelligence has become increasingly important in modern society. 
    Machine learning algorithms are now used in various applications from 
    healthcare to finance. This paper presents a comprehensive analysis of 
    current AI trends and their implications.
    
    # Methodology
    
    Our research methodology involved collecting data from 500 companies 
    across different industries. We analyzed their AI adoption rates and 
    measured the impact on productivity. The study spanned 18 months and 
    included both quantitative and qualitative analysis.
    
    # Results
    
    The results show that companies using AI experienced a 23% increase in 
    productivity on average. However, implementation challenges were significant. 
    Training costs averaged $50,000 per employee. Despite these costs, 
    85% of companies reported positive ROI within two years.
    
    # Conclusion
    
    In conclusion, AI adoption is accelerating across industries. While 
    initial costs are substantial, the long-term benefits justify the 
    investment. Future research should focus on reducing implementation 
    barriers and improving training efficiency.
    """
    
    # Test different configurations
    for config_name, config in configs.items():
        print(f"\n{'='*50}")
        print(f"Testing {config_name.upper()} configuration:")
        print(f"{'='*50}")
        
        summarizer = UltimateExtractiveSummarizer(config)
        
        try:
            summary = summarizer.summarize(
                sample_text, 
                custom_keywords=['AI', 'productivity', 'cost']
            )
            
            print(f"\nOriginal length: {len(sample_text.split())} words")
            print(f"Summary length: {len(summary.split())} words")
            print(f"Compression ratio: {len(summary.split())/len(sample_text.split()):.2%}")
            print(f"\nSummary:")
            print("-" * 30)
            print(summary)
            
        except Exception as e:
            logger.error(f"Summarization failed for {config_name}: {e}")
    
    # Advanced usage example
    print(f"\n{'='*60}")
    print("ADVANCED USAGE EXAMPLE")
    print(f"{'='*60}")
    
    # Custom configuration for news articles
    news_config = SummarizerConfig(
        # Aggressive compression for news
        medium_ratio=0.35,
        long_ratio=0.25,
        very_long_ratio=0.20,
        
        # Prioritize lead paragraphs and conclusions
        weight_position=0.35,
        weight_textrank=0.30,
        weight_cues=0.20,
        weight_coherence=0.10,
        weight_length=0.05,
        
        # News-specific settings
        boost_first_last=True,
        penalize_questions=True,
        preserve_headers=False,
        
        # Ensure key news elements
        ensure_keywords=['breaking', 'report', 'according', 'official']
    )
    
    # Longer sample for news
    news_text = """
    Breaking news from the technology sector shows unprecedented growth in 
    artificial intelligence investments. According to industry reports, 
    venture capital funding for AI startups reached $12.4 billion in Q3 2024.
    
    The surge represents a 45% increase compared to the same period last year. 
    Major tech companies are driving this growth through strategic acquisitions 
    and internal R&D investments. Google alone announced $2.8 billion in new 
    AI initiatives this quarter.
    
    Market analysts predict this trend will continue through 2025. The AI 
    market is expected to reach $190 billion globally next year. Healthcare 
    and autonomous vehicles are leading adoption sectors.
    
    However, regulatory concerns are mounting. The European Union is 
    considering new AI governance frameworks. Privacy advocates warn about 
    potential misuse of AI technologies in surveillance applications.
    
    Industry experts remain optimistic despite challenges. "This is just the 
    beginning of the AI revolution," said Dr. Sarah Chen, a leading AI 
    researcher at Stanford University. "We're seeing unprecedented innovation 
    across all sectors."
    
    The report concludes that while short-term volatility is expected, 
    long-term prospects for AI investments remain strong. Companies are 
    advised to develop comprehensive AI strategies to remain competitive.
    """
    
    news_summarizer = UltimateExtractiveSummarizer(news_config)
    news_summary = news_summarizer.summarize(
        news_text,
        target_sentences=3,  # Very concise for news
        custom_keywords=['billion', 'AI', 'investment', 'growth']
    )
    
    print(f"News Article Summary ({len(news_summary.split())} words):")
    print("-" * 40)
    print(news_summary)
    
    # Performance benchmarking
    print(f"\n{'='*60}")
    print("PERFORMANCE BENCHMARK")
    print(f"{'='*60}")
    
    import time
    
    # Generate longer text for performance testing
    long_text = news_text * 10  # Simulate longer document
    
    start_time = time.perf_counter()
    long_summary = news_summarizer.summarize(long_text)
    end_time = time.perf_counter()
    
    print(f"Processed {len(long_text.split())} words in {end_time - start_time:.3f} seconds")
    print(f"Processing rate: {len(long_text.split()) / (end_time - start_time):.0f} words/second")
    print(f"Final summary: {len(long_summary.split())} words")
    
    print(f"\n{'='*60}")
    print("SUMMARIZATION COMPLETE")
    print(f"{'='*60}")