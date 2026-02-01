"""Deduplication stage with exact hash and near-dup detection."""

from __future__ import annotations

import enum
import hashlib
import logging
import re
from dataclasses import dataclass
from typing import Any, Iterator, Optional, Set

import xxhash
from datasketch import MinHash, MinHashLSH

from gamma_data.schema import NormalizedDoc

logger = logging.getLogger(__name__)


class DedupReason(enum.Enum):
    """Reason codes for dedup decisions."""
    KEEP = "KEEP"
    EXACT_DUP = "EXACT_DUP"
    NEAR_DUP_SIMHASH = "NEAR_DUP_SIMHASH"
    NEAR_DUP_MINHASH = "NEAR_DUP_MINHASH"
    CONTAMINATION = "CONTAMINATION"


@dataclass
class DedupDecision:
    """Record of a deduplication decision."""
    doc_id: str
    reason: DedupReason
    kept: bool
    duplicate_of: Optional[str] = None  # doc_id of the canonical doc
    similarity: Optional[float] = None


class ExactHashDedup:
    """
    Fast exact deduplication using xxhash.
    
    Uses normalized text (lowercase, whitespace-normalized) for hashing.
    """
    
    def __init__(self, normalize_text: bool = True):
        """
        Initialize the deduplicator.
        
        Args:
            normalize_text: Whether to normalize text before hashing
        """
        self.normalize_text = normalize_text
        self.seen_hashes: dict[str, str] = {}  # hash -> first doc_id
    
    def _normalize(self, text: str) -> str:
        """Normalize text for hashing."""
        if not self.normalize_text:
            return text
        
        # Lowercase and normalize whitespace
        text = text.lower()
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def _compute_hash(self, text: str) -> str:
        """Compute xxhash64 of text."""
        normalized = self._normalize(text)
        return xxhash.xxh64(normalized.encode('utf-8')).hexdigest()
    
    def check(self, doc: NormalizedDoc) -> DedupDecision:
        """
        Check if document is a duplicate.
        
        Returns decision but does not add to seen set.
        """
        doc_hash = self._compute_hash(doc.text)
        
        if doc_hash in self.seen_hashes:
            return DedupDecision(
                doc_id=doc.doc_id,
                reason=DedupReason.EXACT_DUP,
                kept=False,
                duplicate_of=self.seen_hashes[doc_hash],
            )
        
        return DedupDecision(
            doc_id=doc.doc_id,
            reason=DedupReason.KEEP,
            kept=True,
        )
    
    def add(self, doc: NormalizedDoc) -> None:
        """Add document to seen set."""
        doc_hash = self._compute_hash(doc.text)
        if doc_hash not in self.seen_hashes:
            self.seen_hashes[doc_hash] = doc.doc_id
    
    def check_and_add(self, doc: NormalizedDoc) -> DedupDecision:
        """Check and add in one operation."""
        decision = self.check(doc)
        if decision.kept:
            self.add(doc)
        return decision
    
    def clear(self) -> None:
        """Clear seen hashes."""
        self.seen_hashes.clear()
    
    def get_stats(self) -> dict[str, int]:
        """Get dedup statistics."""
        return {"unique_hashes": len(self.seen_hashes)}


class SimHashDedup:
    """
    Near-duplicate detection using SimHash.
    
    SimHash creates a fingerprint where similar documents have
    fingerprints with low Hamming distance.
    """
    
    def __init__(
        self,
        hash_bits: int = 64,
        threshold: int = 3,  # Max Hamming distance for near-dup
        ngram_size: int = 3,
    ):
        """
        Initialize SimHash deduplicator.
        
        Args:
            hash_bits: Number of bits in hash (32 or 64)
            threshold: Max Hamming distance to consider as near-dup
            ngram_size: Size of character n-grams for fingerprinting
        """
        self.hash_bits = hash_bits
        self.threshold = threshold
        self.ngram_size = ngram_size
        self.seen_hashes: dict[int, str] = {}  # hash -> doc_id
    
    def _tokenize(self, text: str) -> list[str]:
        """Create character n-grams from text."""
        text = text.lower()
        text = re.sub(r'\s+', ' ', text)
        
        ngrams = []
        for i in range(len(text) - self.ngram_size + 1):
            ngrams.append(text[i:i + self.ngram_size])
        
        return ngrams
    
    def _compute_simhash(self, text: str) -> int:
        """Compute SimHash of text."""
        tokens = self._tokenize(text)
        if not tokens:
            return 0
        
        # Initialize bit counters
        v = [0] * self.hash_bits
        
        for token in tokens:
            # Hash each token
            token_hash = xxhash.xxh64(token.encode('utf-8')).intdigest()
            
            # Update bit counters
            for i in range(self.hash_bits):
                if (token_hash >> i) & 1:
                    v[i] += 1
                else:
                    v[i] -= 1
        
        # Create final hash from bit counters
        simhash = 0
        for i in range(self.hash_bits):
            if v[i] > 0:
                simhash |= (1 << i)
        
        return simhash
    
    def _hamming_distance(self, h1: int, h2: int) -> int:
        """Compute Hamming distance between two hashes."""
        xor = h1 ^ h2
        return bin(xor).count('1')
    
    def _find_near_dup(self, simhash: int) -> Optional[tuple[str, int]]:
        """
        Find a near-duplicate in the seen set.
        
        Returns (doc_id, distance) if found, None otherwise.
        """
        min_dist = self.hash_bits + 1
        min_doc = None
        
        for seen_hash, doc_id in self.seen_hashes.items():
            dist = self._hamming_distance(simhash, seen_hash)
            if dist <= self.threshold and dist < min_dist:
                min_dist = dist
                min_doc = doc_id
        
        if min_doc is not None:
            return (min_doc, min_dist)
        return None
    
    def check(self, doc: NormalizedDoc) -> DedupDecision:
        """Check if document is a near-duplicate."""
        simhash = self._compute_simhash(doc.text)
        
        near_dup = self._find_near_dup(simhash)
        if near_dup is not None:
            doc_id, distance = near_dup
            # Convert Hamming distance to similarity
            similarity = 1.0 - (distance / self.hash_bits)
            
            return DedupDecision(
                doc_id=doc.doc_id,
                reason=DedupReason.NEAR_DUP_SIMHASH,
                kept=False,
                duplicate_of=doc_id,
                similarity=similarity,
            )
        
        return DedupDecision(
            doc_id=doc.doc_id,
            reason=DedupReason.KEEP,
            kept=True,
        )
    
    def add(self, doc: NormalizedDoc) -> None:
        """Add document to seen set."""
        simhash = self._compute_simhash(doc.text)
        if simhash not in self.seen_hashes:
            self.seen_hashes[simhash] = doc.doc_id
    
    def check_and_add(self, doc: NormalizedDoc) -> DedupDecision:
        """Check and add in one operation."""
        decision = self.check(doc)
        if decision.kept:
            self.add(doc)
        return decision
    
    def clear(self) -> None:
        """Clear seen hashes."""
        self.seen_hashes.clear()


class MinHashDedup:
    """
    Near-duplicate detection using MinHash LSH.
    
    More accurate than SimHash but higher memory usage.
    Use for final scrub or smaller subsets.
    """
    
    def __init__(
        self,
        num_perm: int = 128,
        threshold: float = 0.8,
        ngram_size: int = 5,
    ):
        """
        Initialize MinHash deduplicator.
        
        Args:
            num_perm: Number of permutations for MinHash
            threshold: Jaccard similarity threshold
            ngram_size: Size of word n-grams (shingles)
        """
        self.num_perm = num_perm
        self.threshold = threshold
        self.ngram_size = ngram_size
        
        # LSH index for efficient similarity search
        self.lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
        self.minhashes: dict[str, MinHash] = {}  # doc_id -> minhash
    
    def _tokenize(self, text: str) -> set[str]:
        """Create word n-gram shingles from text."""
        text = text.lower()
        words = re.findall(r'\w+', text)
        
        shingles = set()
        for i in range(len(words) - self.ngram_size + 1):
            shingle = ' '.join(words[i:i + self.ngram_size])
            shingles.add(shingle)
        
        return shingles
    
    def _compute_minhash(self, text: str) -> MinHash:
        """Compute MinHash of text."""
        shingles = self._tokenize(text)
        
        mh = MinHash(num_perm=self.num_perm)
        for shingle in shingles:
            mh.update(shingle.encode('utf-8'))
        
        return mh
    
    def check(self, doc: NormalizedDoc) -> DedupDecision:
        """Check if document is a near-duplicate."""
        mh = self._compute_minhash(doc.text)
        
        # Query LSH for candidates
        candidates = self.lsh.query(mh)
        
        if candidates:
            # Find closest match
            best_sim = 0.0
            best_doc = None
            
            for cand_id in candidates:
                if cand_id in self.minhashes:
                    sim = mh.jaccard(self.minhashes[cand_id])
                    if sim > best_sim:
                        best_sim = sim
                        best_doc = cand_id
            
            if best_doc is not None and best_sim >= self.threshold:
                return DedupDecision(
                    doc_id=doc.doc_id,
                    reason=DedupReason.NEAR_DUP_MINHASH,
                    kept=False,
                    duplicate_of=best_doc,
                    similarity=best_sim,
                )
        
        return DedupDecision(
            doc_id=doc.doc_id,
            reason=DedupReason.KEEP,
            kept=True,
        )
    
    def add(self, doc: NormalizedDoc) -> None:
        """Add document to index."""
        mh = self._compute_minhash(doc.text)
        
        try:
            self.lsh.insert(doc.doc_id, mh)
            self.minhashes[doc.doc_id] = mh
        except ValueError:
            # Already exists
            pass
    
    def check_and_add(self, doc: NormalizedDoc) -> DedupDecision:
        """Check and add in one operation."""
        decision = self.check(doc)
        if decision.kept:
            self.add(doc)
        return decision


class ContaminationFilter:
    """
    Filter for benchmark/eval set contamination.
    
    This is a hook/interface - populate with hashed eval set entries.
    """
    
    def __init__(self, ngram_size: int = 13):
        """
        Initialize contamination filter.
        
        Args:
            ngram_size: Size of n-grams for contamination check
        """
        self.ngram_size = ngram_size
        self.contamination_hashes: Set[str] = set()
    
    def load_hashes(self, hashes: set[str]) -> None:
        """Load pre-computed contamination hashes."""
        self.contamination_hashes.update(hashes)
    
    def load_from_file(self, path: str) -> None:
        """Load hashes from a file (one per line)."""
        with open(path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    self.contamination_hashes.add(line)
    
    def add_text(self, text: str) -> None:
        """Add text to contamination set (auto-computes n-gram hashes)."""
        text = text.lower()
        words = text.split()
        
        for i in range(len(words) - self.ngram_size + 1):
            ngram = ' '.join(words[i:i + self.ngram_size])
            h = xxhash.xxh64(ngram.encode('utf-8')).hexdigest()
            self.contamination_hashes.add(h)
    
    def check(self, doc: NormalizedDoc) -> DedupDecision:
        """Check if document contains contaminated content."""
        if not self.contamination_hashes:
            return DedupDecision(
                doc_id=doc.doc_id,
                reason=DedupReason.KEEP,
                kept=True,
            )
        
        text = doc.text.lower()
        words = text.split()
        
        for i in range(len(words) - self.ngram_size + 1):
            ngram = ' '.join(words[i:i + self.ngram_size])
            h = xxhash.xxh64(ngram.encode('utf-8')).hexdigest()
            
            if h in self.contamination_hashes:
                return DedupDecision(
                    doc_id=doc.doc_id,
                    reason=DedupReason.CONTAMINATION,
                    kept=False,
                )
        
        return DedupDecision(
            doc_id=doc.doc_id,
            reason=DedupReason.KEEP,
            kept=True,
        )


class DedupPipeline:
    """
    Combined deduplication pipeline.
    
    Default configuration:
    - Exact hash: Always ON
    - SimHash: Default ON (for near-dup)
    - MinHash: Optional (for final scrub)
    - Contamination: Interface ready (OFF by default)
    """
    
    def __init__(
        self,
        use_exact: bool = True,
        use_simhash: bool = True,
        use_minhash: bool = False,
        use_contamination: bool = False,
        simhash_threshold: int = 3,
        minhash_threshold: float = 0.8,
    ):
        """
        Initialize the dedup pipeline.
        
        Args:
            use_exact: Enable exact hash dedup
            use_simhash: Enable SimHash near-dup
            use_minhash: Enable MinHash near-dup (more accurate, slower)
            use_contamination: Enable contamination filtering
            simhash_threshold: Hamming distance threshold for SimHash
            minhash_threshold: Jaccard similarity threshold for MinHash
        """
        self.stages = []
        self.stats: dict[str, int] = {}
        
        if use_exact:
            self.exact = ExactHashDedup()
            self.stages.append(("exact", self.exact))
        else:
            self.exact = None
        
        if use_simhash:
            self.simhash = SimHashDedup(threshold=simhash_threshold)
            self.stages.append(("simhash", self.simhash))
        else:
            self.simhash = None
        
        if use_minhash:
            self.minhash = MinHashDedup(threshold=minhash_threshold)
            self.stages.append(("minhash", self.minhash))
        else:
            self.minhash = None
        
        if use_contamination:
            self.contamination = ContaminationFilter()
            self.stages.append(("contamination", self.contamination))
        else:
            self.contamination = None
        
        self._init_stats()
    
    def _init_stats(self):
        """Initialize statistics counters."""
        self.stats = {
            "total": 0,
            "kept": 0,
            "dropped_exact": 0,
            "dropped_simhash": 0,
            "dropped_minhash": 0,
            "dropped_contamination": 0,
        }
    
    def process(self, doc: NormalizedDoc) -> DedupDecision:
        """
        Process a document through all dedup stages.
        
        Returns the first rejection or KEEP.
        """
        self.stats["total"] += 1
        
        for stage_name, stage in self.stages:
            if hasattr(stage, 'check_and_add'):
                decision = stage.check_and_add(doc)
            else:
                decision = stage.check(doc)
            
            if not decision.kept:
                self.stats[f"dropped_{stage_name}"] += 1
                return decision
        
        self.stats["kept"] += 1
        return DedupDecision(
            doc_id=doc.doc_id,
            reason=DedupReason.KEEP,
            kept=True,
        )
    
    def filter_stream(
        self,
        docs: Iterator[NormalizedDoc],
    ) -> Iterator[tuple[NormalizedDoc, DedupDecision]]:
        """
        Filter a stream of documents.
        
        Yields (doc, decision) pairs for all documents.
        """
        for doc in docs:
            decision = self.process(doc)
            yield doc, decision
    
    def filter_keep_only(
        self,
        docs: Iterator[NormalizedDoc],
    ) -> Iterator[NormalizedDoc]:
        """Filter stream, yielding only kept documents."""
        for doc, decision in self.filter_stream(docs):
            if decision.kept:
                yield doc
    
    def get_stats(self) -> dict[str, Any]:
        """Get deduplication statistics."""
        return dict(self.stats)
    
    def clear(self) -> None:
        """Clear all dedup state."""
        for _, stage in self.stages:
            if hasattr(stage, 'clear'):
                stage.clear()
        self._init_stats()
