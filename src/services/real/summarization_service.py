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
    short_threshold: int = 250
    medium_threshold: int = 800
    long_threshold: int = 2000
    huge_threshold: int = 5000
    
    # Compression ratios by text length
    medium_ratio: float = 0.65
    long_ratio: float = 0.45
    very_long_ratio: float = 0.30
    huge_ratio: float = 0.20
    
    # Scoring weights (must sum to 1.0)
    weight_textrank: float = 0.35
    weight_position: float = 0.30
    weight_length: float = 0.10
    weight_cues: float = 0.15
    weight_coherence: float = 0.10
    
    # MMR parameters
    mmr_lambda: float = 0.70
    similarity_threshold: float = 0.80
    
    # Sentence preferences
    ideal_sentence_length: int = 18
    length_penalty_sigma: float = 6.0
    
    # Safety limits
    max_sentences: int = 40
    min_sentences: int = 2
    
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
        weights = [
            self.weight_textrank,
            self.weight_position,
            self.weight_length,
            self.weight_cues,
            self.weight_coherence,
        ]
        total = sum(weights)

        # Fix 1: Normalize weights if needed
        if abs(total - 1.0) > 0.01:
            logging.warning(f"Weights sum to {total:.3f}, auto-normalizing...")
            factor = 1.0 / total
            self.weight_textrank *= factor
            self.weight_position *= factor
            self.weight_length *= factor
            self.weight_cues *= factor
            self.weight_coherence *= factor

        # Fix 2: Safer MMR lambda check
        if not (0.0 < self.mmr_lambda <= 1.0):
            raise ValueError("mmr_lambda must be in (0, 1]")

        # Fix 3: Thresholds sanity check
        if not (self.short_threshold < self.medium_threshold < self.long_threshold):
            raise ValueError(
                f"Thresholds must be ascending (short < medium < long), got: "
                f"{self.short_threshold}, {self.medium_threshold}, {self.long_threshold}"
            )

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
        
        # Extract sections and metadata - FIXED: Better section handling
        sections = self._extract_sections(text)
        sentence_metadata = self._build_sentence_metadata(doc, sentences, sections)
        
        # Calculate target sentence count
        if target_sentences is None:
            target_sentences = self._calculate_target_sentences(word_count, len(sentences))
        
        target_sentences = max(self.config.min_sentences, 
                              min(target_sentences, self.config.max_sentences, len(sentences)))
        
        # FIXED: Better header detection and exclusion
        header_sentences = self._identify_header_sentences(sentences, sections)
        
        # Multi-factor scoring with header exclusion
        scores = self._compute_comprehensive_scores(doc, sentences, sentence_metadata)
        
        # FIXED: Properly exclude header sentences from selection
        for idx in header_sentences:
            if idx < len(scores):
                scores[idx] = -float('inf')
                logger.debug(f"Excluding header sentence at index {idx}")
        
        # Keywords handling
        keywords = list(self.config.ensure_keywords)
        if custom_keywords:
            keywords.extend(custom_keywords)
        
        # FIXED: Advanced selection with improved MMR and keyword coverage
        selected_indices = self._select_sentences_mmr_fixed(
            sentences, scores, target_sentences, keywords, header_sentences
        )
        
        # Generate final summary
        summary = self._generate_summary_fixed(sentences, selected_indices, sections, 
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
        text = re.sub(r'\n\s*\n+', '\n\n', text.strip())
        
        lines = [self.whitespace_pattern.sub(' ', line) for line in text.split('\n')]
        text = '\n'.join(lines)
        
        return text
    
    def _extract_sections(self, text: str) -> List[Dict[str, str]]:
        """FIXED: Extract sections with headers using multiple patterns."""
        sections = []
        lines = text.split('\n')
        current_title = ""
        current_content = []
        
        i = 0
        while i < len(lines):
            raw_line = lines[i] 
            
            # Check for markdown-style headers
            header_match = re.match(r'^(#{1,6}\s+.+)$', raw_line.strip())
            if header_match:
                if current_content or current_title:
                    sections.append({
                        'title': current_title,
                        'content': '\n'.join(current_content),
                        'start_line': i - len(current_content) - (1 if current_title else 0)
                    })
                current_title = header_match.group(0)
                current_content = []
                i += 1
                continue
            
            # Check for underline-style headers
            if i + 1 < len(lines) and raw_line.strip():
                next_line = lines[i+1]
                if re.match(r'^[-=]{3,}$', next_line.strip()):
                    if current_content or current_title:
                        sections.append({
                            'title': current_title,
                            'content': '\n'.join(current_content),
                            'start_line': i - len(current_content) - (1 if current_title else 0)
                        })
                    current_title = raw_line.strip()
                    current_content = []
                    i += 2
                    continue
            
            current_content.append(raw_line)
            i += 1
        
        # Add final section
        if current_content or current_title:
            sections.append({
                'title': current_title,
                'content': '\n'.join(current_content),
                'start_line': i - len(current_content) - (1 if current_title else 0)
            })
        
        # Ensure we have at least one section
        return sections or [{'title': '', 'content': text, 'start_line': 0}]
    
    def _identify_header_sentences(self, sentences: List[Span], sections: List[Dict[str, str]]) -> Set[int]:
        """FIXED: Identify which sentences are headers that should be excluded from selection."""
        header_indices = set()
        
        for section in sections:
            title = section.get('title', '').strip()
            if not title:
                continue
                
            # Clean title for comparison
            clean_title = re.sub(r'^#+\s*', '', title).strip()
            
            for i, sent in enumerate(sentences):
                sent_text = sent.text.strip()
                clean_sent = re.sub(r'^#+\s*', '', sent_text).strip()
                
                # Check if sentence matches header
                if (clean_sent == clean_title or 
                    sent_text == title or
                    (len(clean_sent) < 100 and clean_sent in clean_title) or
                    (len(clean_title) < 100 and clean_title in clean_sent)):
                    header_indices.add(i)
                    logger.debug(f"Identified header sentence {i}: '{sent_text[:50]}'")
        
        return header_indices
    
    def _build_sentence_metadata(self, doc: Doc, sentences: List[Span], 
                                sections: List[Dict[str, str]]) -> List[Dict]:
        """FIXED: Build comprehensive metadata for each sentence."""
        metadata = []
        
        # Build section character ranges more accurately
        char_to_section = {}
        text_pos = 0
        
        for i, section in enumerate(sections):
            content = section.get('content', '')
            title = section.get('title', '')
            
            # Find section in original text
            if title:
                title_start = doc.text.find(title, text_pos)
                if title_start != -1:
                    title_end = title_start + len(title)
                    for char_idx in range(title_start, title_end):
                        char_to_section[char_idx] = i
                    text_pos = title_end
            
            if content:
                content_start = doc.text.find(content, text_pos)
                if content_start != -1:
                    content_end = content_start + len(content)
                    for char_idx in range(content_start, content_end):
                        char_to_section[char_idx] = i
                    text_pos = content_end
        
        section_sentence_counts = defaultdict(int)
        for i, sent in enumerate(sentences):
            # Determine section index (default to 0 if not found)
            section_idx = char_to_section.get(sent.start_char, 0)
            position_in_section = section_sentence_counts[section_idx]
            
            metadata.append({
                'global_index': i,
                'section_index': section_idx,
                'position_in_section': position_in_section,
                'word_count': len([t for t in sent if not t.is_space]),
                'char_start': sent.start_char,
                'char_end': sent.end_char,
                'is_question': sent.text.strip().endswith('?'),
                'has_numbers': any(t.like_num for t in sent),
                'proper_noun_count': sum(1 for t in sent if t.pos_ == 'PROPN'),
                'sentence_text': sent.text.strip()
            })
            section_sentence_counts[section_idx] += 1
        
        return metadata
    
    def _calculate_target_sentences(self, word_count: int, sentence_count: int) -> int:
        """Calculate optimal number of sentences for summary."""
        if word_count < self.config.medium_threshold:
            ratio = self.config.medium_ratio
        elif word_count < self.config.long_threshold:
            ratio = self.config.long_ratio
        elif word_count < self.config.huge_threshold:
            ratio = self.config.very_long_ratio
        else:
            ratio = self.config.huge_ratio
        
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
            min_score = min(scores)
            if max_score == min_score:
                return [1.0] * len(scores)
            return [(s - min_score) / (max_score - min_score) for s in scores]
        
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
            return self._basic_frequency_scoring(sentences)
        
        try:
            texts = [sent.text for sent in sentences]
            vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
            tfidf_matrix = vectorizer.fit_transform(texts)
            scores = np.array(tfidf_matrix.sum(axis=1)).flatten()
            return scores.tolist()
        except Exception:
            return self._basic_frequency_scoring(sentences)
    
    def _basic_frequency_scoring(self, sentences: List[Span]) -> List[float]:
        """Basic word frequency-based scoring as final fallback."""
        word_freq = Counter()
        for sent in sentences:
            for token in sent:
                if (token.is_alpha and not token.is_stop and 
                    len(token.text) > 2):
                    word_freq[token.lemma_.lower()] += 1
        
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
        
        for meta in metadata:
            section_counts[meta['section_index']] += 1
        
        for meta in metadata:
            section_idx = meta['section_index']
            pos_in_section = meta['position_in_section']
            total_in_section = section_counts[section_idx]
            
            if total_in_section == 1:
                score = 1.0
            else:
                early_score = 1.0 - (pos_in_section / max(1, total_in_section - 1))
                last_bonus = 0.3 if pos_in_section == total_in_section - 1 else 0.0
                score = max(0.0, early_score) + last_bonus
            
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
            penalty = math.exp(-((length - ideal) ** 2) / (2 * sigma ** 2))
            scores.append(penalty)
        
        return scores
    
    def _score_cue_phrases(self, sentences: List[Span]) -> List[float]:
        """Score sentences based on presence of important cue phrases."""
        scores = []
        
        for sent in sentences:
            text_lower = sent.text.lower()
            score = 0.0
            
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
                        break
            
            scores.append(score)
        
        return scores
    
    def _score_coherence(self, sentences: List[Span], metadata: List[Dict]) -> List[float]:
        """Score sentences based on coherence indicators."""
        scores = []
        
        for i, sent in enumerate(sentences):
            score = 0.0
            meta = metadata[i]
            
            if meta['proper_noun_count'] > 0:
                score += 0.3 * min(meta['proper_noun_count'], 3)
            
            if meta['has_numbers']:
                score += 0.2
            
            entities = [ent for ent in sent.ents if ent.label_ in 
                       {'PERSON', 'ORG', 'GPE', 'MONEY', 'PERCENT', 'DATE'}]
            if entities:
                score += 0.1 * min(len(entities), 5)
            
            scores.append(score)
        
        return scores
    
    def _select_sentences_mmr_fixed(self, sentences: List[Span], scores: List[float],
                                   target_count: int, keywords: List[str], 
                                   header_indices: Set[int]) -> List[int]:
        """FIXED: Select sentences using MMR with proper header exclusion."""
        if target_count >= len(sentences):
            return [i for i in range(len(sentences)) if i not in header_indices]
        
        selected = []
        remaining = set(i for i in range(len(sentences)) if i not in header_indices and scores[i] > -float('inf'))
        
        if not remaining:
            return []
        
        # Start with highest scoring valid sentence
        best_idx = max(remaining, key=lambda i: scores[i])
        selected.append(best_idx)
        remaining.remove(best_idx)
        
        # Precompute similarity matrix if sklearn is available
        similarity_matrix = None
        if _HAS_SKLEARN and len(remaining) > 0:
            try:
                texts = [sentences[i].text for i in range(len(sentences)) if i not in header_indices]
                if texts:
                    vectorizer = TfidfVectorizer(stop_words='english', max_features=500)
                    tfidf_matrix = vectorizer.fit_transform(texts)
                    similarity_matrix = cosine_similarity(tfidf_matrix)
            except Exception as e:
                logger.warning(f"Similarity matrix computation failed: {e}")
        
        # MMR selection
        while len(selected) < target_count and remaining:
            best_score = -float('inf')
            best_idx = None
            
            for candidate in remaining:
                if scores[candidate] <= -float('inf'):
                    continue
                    
                relevance = scores[candidate]
                
                # Calculate redundancy
                redundancy = 0.0
                if similarity_matrix is not None and len(selected) > 0:
                    try:
                        max_sim = 0.0
                        for sel in selected:
                            if sel < len(sentences) and candidate < len(sentences):
                                sim = similarity_matrix[candidate][sel] if candidate < similarity_matrix.shape[0] and sel < similarity_matrix.shape[1] else 0.0
                                max_sim = max(max_sim, sim)
                        redundancy = max_sim
                    except (IndexError, ValueError):
                        redundancy = 0.0
                elif len(selected) > 0:
                    # Fallback: spaCy similarity if vectors available
                    try:
                        if sentences[candidate].has_vector:
                            redundancies = []
                            for sel in selected:
                                if sentences[sel].has_vector:
                                    sim = sentences[candidate].similarity(sentences[sel])
                                    redundancies.append(sim)
                            redundancy = max(redundancies) if redundancies else 0.0
                    except Exception:
                        redundancy = 0.0
                
                # MMR score
                mmr_score = (self.config.mmr_lambda * relevance - 
                            (1 - self.config.mmr_lambda) * redundancy)
                
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = candidate
            
            if best_idx is not None:
                selected.append(best_idx)
                remaining.remove(best_idx)
            else:
                break
        
        # Ensure keyword coverage
        if keywords:
            selected = self._ensure_keyword_coverage_fixed(sentences, scores, selected, 
                                                         keywords, target_count, header_indices)
        
        return selected
    
    def _ensure_keyword_coverage_fixed(self, sentences: List[Span], scores: List[float],
                                     selected: List[int], keywords: List[str],
                                     target_count: int, header_indices: Set[int]) -> List[int]:
        """FIXED: Ensure important keywords are covered in the summary."""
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
        
        # Find best sentences for missing keywords (excluding headers)
        for keyword in missing_keywords:
            candidates = [(i, scores[i]) for i, sent in enumerate(sentences)
                         if (i not in selected_set and 
                             i not in header_indices and
                             scores[i] > -float('inf') and
                             keyword.lower() in sent.text.lower())]
            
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
    
    def _generate_summary_fixed(self, sentences: List[Span], selected_indices: List[int],
                               sections: List[Dict[str, str]], 
                               metadata: List[Dict]) -> str:
        """FIXED: Generate the final summary with proper formatting and extractive guarantee."""
        if not selected_indices:
            return ""
        
        # Sort selected indices by original order to maintain flow
        selected_indices.sort()
        
        # Group sentences by section for better organization
        sentences_by_section = defaultdict(list)
        for idx in selected_indices:
            if idx < len(metadata):
                section_idx = metadata[idx]['section_index']
                sentences_by_section[section_idx].append(idx)
        
        # Sort sentences within each section by original order
        for section_indices in sentences_by_section.values():
            section_indices.sort()
        
        # Build summary ensuring extractive nature
        summary_parts = []
        
        for section_idx in sorted(sentences_by_section.keys()):
            # Add section header if configured and exists
            if (self.config.preserve_headers and 
                section_idx < len(sections) and 
                sections[section_idx]['title'].strip()):
                header = sections[section_idx]['title'].strip()
                # Only add header if it's not too long and looks like a header
                if len(header) < 200 and (header.startswith('#') or len(header.split()) <= 10):
                    summary_parts.append(header)
            
            # Add sentences from this section
            for sent_idx in sentences_by_section[section_idx]:
                if sent_idx < len(sentences):
                    # Get exact sentence text to ensure extractive nature
                    sentence_text = sentences[sent_idx].text.strip()
                    if sentence_text:  # Only add non-empty sentences
                        summary_parts.append(sentence_text)
        
        # Join with appropriate spacing
        summary = '\n'.join(part for part in summary_parts if part.strip())
        
        # Final cleanup while preserving extractive nature
        summary = re.sub(r'\n{3,}', '\n\n', summary)
        
        return summary.strip()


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
            weight_length=0.05,
            weight_cues=0.10,
            weight_coherence=0.05
        ),
        
        'detailed': SummarizerConfig(
            medium_ratio=0.70,
            long_ratio=0.55,
            very_long_ratio=0.45,
            weight_textrank=0.25,
            weight_position=0.20,
            weight_length=0.10,
            weight_coherence=0.20,
            weight_cues=0.25
        ),
        
        'technical': SummarizerConfig(
            penalize_questions=False,
            ensure_keywords=['method', 'result', 'conclusion', 'analysis'],
            weight_cues=0.25,
            weight_coherence=0.20,
            weight_textrank=0.30,
            weight_position=0.15,
            weight_length=0.10
        )
    }
    
    # Test with sample text
    sample_text = """
    # Introduction
    
    Artificial intelligence has become increasingly important in modern technology. Machine learning algorithms 
    enable computers to learn from data without explicit programming. This technology powers everything from 
    recommendation systems to medical diagnostics.
    
    ## Applications
    
    AI applications span numerous industries. In healthcare, AI assists with diagnosis and treatment planning. 
    In finance, it helps with fraud detection and risk assessment. The automotive industry uses AI for 
    autonomous vehicle development.
    
    ## Challenges
    
    Despite its benefits, AI faces significant challenges. These include bias in algorithms, privacy concerns, 
    and the need for large amounts of training data. Researchers are actively working to address these issues.
    
    # Conclusion
    
    In conclusion, artificial intelligence represents a transformative technology with vast potential. However, 
    careful consideration of ethical implications and technical challenges is essential for responsible development.
    """
    
    print("=" * 60)
    print("ULTIMATE EXTRACTIVE SUMMARIZER - FIXED VERSION TEST")
    print("=" * 60)
    
    # Test different configurations
    for config_name, config in configs.items():
        print(f"\n{'='*50}")
        print(f"Testing {config_name.upper()} configuration:")
        print(f"{'='*50}")
        
        summarizer = UltimateExtractiveSummarizer(config)
        
        try:
            summary = summarizer.summarize(
                sample_text, 
                custom_keywords=['AI', 'technology', 'challenges']
            )
            
            print(f"\nOriginal length: {len(sample_text.split())} words")
            print(f"Summary length: {len(summary.split())} words")
            print(f"Compression ratio: {1 - len(summary.split())/len(sample_text.split()):.1%}")
            print(f"\nSummary:")
            print("-" * 30)
            print(summary)
            
        except Exception as e:
            logger.error(f"Summarization failed for {config_name}: {e}")
    
    # Performance test
    print(f"\n{'='*60}")
    print("PERFORMANCE TEST")
    print(f"{'='*60}")
    
    long_text = sample_text * 5  # Simulate longer document
    
    start_time = time.perf_counter()
    summarizer = UltimateExtractiveSummarizer()
    long_summary = summarizer.summarize(long_text)
    end_time = time.perf_counter()
    
    print(f"Processed {len(long_text.split())} words in {end_time - start_time:.3f} seconds")
    print(f"Processing rate: {len(long_text.split()) / (end_time - start_time):.0f} words/second")
    print(f"Final summary: {len(long_summary.split())} words")
    print(f"Compression: {1 - len(long_summary.split())/len(long_text.split()):.1%}")
    
    print(f"\n{'='*60}")
    print("SUMMARIZATION COMPLETE - ALL FIXES APPLIED")
    print(f"{'='*60}")
    
    # Verification test
    print(f"\nEXTRACTIVE VERIFICATION TEST:")
    print("-" * 40)
    
    # Test extractive nature
    import spacy
    try:
        nlp_test = spacy.load("en_core_web_sm")
        original_sents = [sent.text.strip() for sent in nlp_test(sample_text).sents]
        summary_sents = [sent.text.strip() for sent in nlp_test(long_summary).sents]
        
        extractive_verified = True
        for summ_sent in summary_sents:
            if not summ_sent or summ_sent.startswith('#'):  # Skip empty or header sentences
                continue
            found = False
            for orig_sent in original_sents:
                if summ_sent in orig_sent or orig_sent in summ_sent or summ_sent == orig_sent:
                    found = True
                    break
            if not found:
                print(f"❌ Non-extractive sentence: '{summ_sent[:50]}...'")
                extractive_verified = False
        
        if extractive_verified:
            print("✅ All sentences verified as extractive!")
        else:
            print("❌ Some non-extractive sentences found")
            
    except Exception as e:
        print(f"⚠️ Verification test failed: {e}")
    
    print("\n" + "=" * 60)
    print("🎉 FIXED VERSION TESTING COMPLETE!")
    print("=" * 60)