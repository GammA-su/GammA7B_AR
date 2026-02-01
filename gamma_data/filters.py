"""Quality filtering with pluggable filter interface."""

from __future__ import annotations

import re
import unicodedata
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator, Optional

from gamma_data.schema import NormalizedDoc


@dataclass
class FilterResult:
    """Result of a filter check."""
    keep: bool
    reason: str
    score: Optional[float] = None


class BaseFilter(ABC):
    """
    Abstract base class for quality filters.
    
    All filters must implement should_keep().
    """
    
    name: str = "base"
    
    @abstractmethod
    def should_keep(self, doc: NormalizedDoc) -> FilterResult:
        """
        Check if document should be kept.
        
        Returns:
            FilterResult with keep decision and reason code
        """
        pass


class LengthFilter(BaseFilter):
    """Filter by document length."""
    
    name = "length"
    
    def __init__(
        self,
        min_chars: int = 100,
        max_chars: int = 10_000_000,
        min_words: int = 20,
    ):
        """
        Initialize length filter.
        
        Args:
            min_chars: Minimum character count
            max_chars: Maximum character count
            min_words: Minimum word count
        """
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.min_words = min_words
    
    def should_keep(self, doc: NormalizedDoc) -> FilterResult:
        char_count = len(doc.text)
        word_count = len(doc.text.split())
        
        if char_count < self.min_chars:
            return FilterResult(
                keep=False,
                reason="TOO_SHORT",
                score=char_count / self.min_chars,
            )
        
        if char_count > self.max_chars:
            return FilterResult(
                keep=False,
                reason="TOO_LONG",
                score=self.max_chars / char_count,
            )
        
        if word_count < self.min_words:
            return FilterResult(
                keep=False,
                reason="TOO_FEW_WORDS",
                score=word_count / self.min_words,
            )
        
        return FilterResult(keep=True, reason="KEEP")


class LanguageFilter(BaseFilter):
    """
    Language detection using character ratio heuristics.
    
    No GPU or ML model required.
    """
    
    name = "language"
    
    # Character ranges for different scripts
    LATIN_PATTERN = re.compile(r'[a-zA-Z]')
    CJK_PATTERN = re.compile(r'[\u4e00-\u9fff\u3400-\u4dbf]')
    CYRILLIC_PATTERN = re.compile(r'[\u0400-\u04ff]')
    ARABIC_PATTERN = re.compile(r'[\u0600-\u06ff]')
    
    def __init__(
        self,
        target_script: str = "latin",
        min_ratio: float = 0.7,
    ):
        """
        Initialize language filter.
        
        Args:
            target_script: Target script ("latin", "cjk", "cyrillic", "arabic")
            min_ratio: Minimum ratio of target script characters
        """
        self.target_script = target_script.lower()
        self.min_ratio = min_ratio
        
        self.patterns = {
            "latin": self.LATIN_PATTERN,
            "cjk": self.CJK_PATTERN,
            "cyrillic": self.CYRILLIC_PATTERN,
            "arabic": self.ARABIC_PATTERN,
        }
    
    def should_keep(self, doc: NormalizedDoc) -> FilterResult:
        text = doc.text
        
        # Count alphabetic characters
        alpha_chars = sum(1 for c in text if c.isalpha())
        if alpha_chars == 0:
            return FilterResult(keep=False, reason="NO_ALPHA", score=0.0)
        
        # Count target script characters
        pattern = self.patterns.get(self.target_script, self.LATIN_PATTERN)
        target_chars = len(pattern.findall(text))
        
        ratio = target_chars / alpha_chars
        
        if ratio < self.min_ratio:
            return FilterResult(
                keep=False,
                reason=f"WRONG_SCRIPT_{self.target_script.upper()}",
                score=ratio,
            )
        
        return FilterResult(keep=True, reason="KEEP", score=ratio)


class GarbageFilter(BaseFilter):
    """
    Filter garbage/low-quality text using heuristics.
    
    Detects:
    - High punctuation ratio
    - High digit ratio
    - High special character ratio
    - Encoding artifacts
    """
    
    name = "garbage"
    
    def __init__(
        self,
        max_punct_ratio: float = 0.3,
        max_digit_ratio: float = 0.5,
        max_special_ratio: float = 0.2,
    ):
        """
        Initialize garbage filter.
        
        Args:
            max_punct_ratio: Max ratio of punctuation characters
            max_digit_ratio: Max ratio of digit characters
            max_special_ratio: Max ratio of special/control characters
        """
        self.max_punct_ratio = max_punct_ratio
        self.max_digit_ratio = max_digit_ratio
        self.max_special_ratio = max_special_ratio
    
    def should_keep(self, doc: NormalizedDoc) -> FilterResult:
        text = doc.text
        total = len(text)
        
        if total == 0:
            return FilterResult(keep=False, reason="EMPTY")
        
        # Count character types
        punct_count = 0
        digit_count = 0
        special_count = 0
        
        for char in text:
            if char in '.,!?;:\'"()[]{}':
                punct_count += 1
            elif char.isdigit():
                digit_count += 1
            elif unicodedata.category(char).startswith('C'):
                # Control characters
                special_count += 1
            elif not char.isalnum() and not char.isspace():
                special_count += 1
        
        punct_ratio = punct_count / total
        digit_ratio = digit_count / total
        special_ratio = special_count / total
        
        if punct_ratio > self.max_punct_ratio:
            return FilterResult(
                keep=False,
                reason="HIGH_PUNCT",
                score=punct_ratio,
            )
        
        if digit_ratio > self.max_digit_ratio:
            return FilterResult(
                keep=False,
                reason="HIGH_DIGIT",
                score=digit_ratio,
            )
        
        if special_ratio > self.max_special_ratio:
            return FilterResult(
                keep=False,
                reason="HIGH_SPECIAL",
                score=special_ratio,
            )
        
        return FilterResult(keep=True, reason="KEEP")


class BoilerplateFilter(BaseFilter):
    """
    Filter boilerplate/repetitive content.
    
    Detects:
    - Repeated lines
    - Repeated n-grams
    - Cookie/privacy notices (common patterns)
    """
    
    name = "boilerplate"
    
    # Common boilerplate patterns
    BOILERPLATE_PATTERNS = [
        r'cookie[s]?\s*(policy|notice|consent)',
        r'privacy\s*policy',
        r'terms\s*(of|and)\s*(service|use|conditions)',
        r'subscribe\s*(to\s*our)?\s*newsletter',
        r'accept\s*(all)?\s*cookies',
        r'unsubscribe\s*(from|here)',
        r'all\s*rights?\s*reserved',
        r'©\s*\d{4}',
    ]
    
    def __init__(
        self,
        max_repeated_lines_ratio: float = 0.3,
        max_repeated_ngram_ratio: float = 0.4,
        ngram_size: int = 5,
        check_patterns: bool = True,
    ):
        """
        Initialize boilerplate filter.
        
        Args:
            max_repeated_lines_ratio: Max ratio of repeated lines
            max_repeated_ngram_ratio: Max ratio of repeated n-grams
            ngram_size: Size of n-grams for repetition check
            check_patterns: Whether to check for boilerplate patterns
        """
        self.max_repeated_lines_ratio = max_repeated_lines_ratio
        self.max_repeated_ngram_ratio = max_repeated_ngram_ratio
        self.ngram_size = ngram_size
        self.check_patterns = check_patterns
        
        # Compile patterns
        self.patterns = [
            re.compile(p, re.IGNORECASE)
            for p in self.BOILERPLATE_PATTERNS
        ]
    
    def should_keep(self, doc: NormalizedDoc) -> FilterResult:
        text = doc.text
        
        # Check for repeated lines
        lines = text.split('\n')
        if lines:
            unique_lines = set(line.strip().lower() for line in lines if line.strip())
            if unique_lines:
                repeated_ratio = 1 - (len(unique_lines) / len([l for l in lines if l.strip()]))
                if repeated_ratio > self.max_repeated_lines_ratio:
                    return FilterResult(
                        keep=False,
                        reason="REPEATED_LINES",
                        score=repeated_ratio,
                    )
        
        # Check for repeated n-grams
        words = text.lower().split()
        if len(words) >= self.ngram_size:
            ngrams = []
            for i in range(len(words) - self.ngram_size + 1):
                ngram = ' '.join(words[i:i + self.ngram_size])
                ngrams.append(ngram)
            
            if ngrams:
                unique_ngrams = set(ngrams)
                repeated_ratio = 1 - (len(unique_ngrams) / len(ngrams))
                if repeated_ratio > self.max_repeated_ngram_ratio:
                    return FilterResult(
                        keep=False,
                        reason="REPEATED_NGRAMS",
                        score=repeated_ratio,
                    )
        
        # Check for boilerplate patterns
        if self.check_patterns:
            lower_text = text.lower()
            pattern_count = sum(
                1 for p in self.patterns if p.search(lower_text)
            )
            if pattern_count >= 3:
                return FilterResult(
                    keep=False,
                    reason="BOILERPLATE_PATTERNS",
                    score=pattern_count / len(self.patterns),
                )
        
        return FilterResult(keep=True, reason="KEEP")


class FilterPipeline:
    """
    Pipeline of quality filters.
    
    Default includes: length, language, garbage, boilerplate filters.
    """
    
    def __init__(
        self,
        filters: Optional[list[BaseFilter]] = None,
    ):
        """
        Initialize filter pipeline.
        
        Args:
            filters: List of filters to apply. If None, uses defaults.
        """
        if filters is None:
            self.filters = [
                LengthFilter(),
                LanguageFilter(),
                GarbageFilter(),
                BoilerplateFilter(),
            ]
        else:
            self.filters = filters
        
        self.stats: dict[str, int] = {}
        self._init_stats()
    
    def _init_stats(self):
        """Initialize statistics counters."""
        self.stats = {
            "total": 0,
            "kept": 0,
        }
        for f in self.filters:
            self.stats[f"dropped_{f.name}"] = 0
    
    def process(self, doc: NormalizedDoc) -> tuple[bool, list[FilterResult]]:
        """
        Process document through all filters.
        
        Returns:
            (keep, list of filter results)
        """
        self.stats["total"] += 1
        results = []
        
        for f in self.filters:
            result = f.should_keep(doc)
            results.append(result)
            
            if not result.keep:
                self.stats[f"dropped_{f.name}"] += 1
                return False, results
        
        self.stats["kept"] += 1
        return True, results
    
    def filter_stream(
        self,
        docs: Iterator[NormalizedDoc],
    ) -> Iterator[tuple[NormalizedDoc, bool, list[FilterResult]]]:
        """
        Filter a stream of documents.
        
        Yields (doc, keep, results) tuples.
        """
        for doc in docs:
            keep, results = self.process(doc)
            yield doc, keep, results
    
    def filter_keep_only(
        self,
        docs: Iterator[NormalizedDoc],
    ) -> Iterator[NormalizedDoc]:
        """Filter stream, yielding only kept documents."""
        for doc, keep, _ in self.filter_stream(docs):
            if keep:
                yield doc
    
    def get_stats(self) -> dict[str, int]:
        """Get filter statistics."""
        return dict(self.stats)
    
    def reset_stats(self) -> None:
        """Reset statistics counters."""
        self._init_stats()
