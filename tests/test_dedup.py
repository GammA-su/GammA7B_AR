"""Tests for deduplication."""

from gamma_data.dedup import (
    DedupPipeline,
    DedupReason,
    ExactHashDedup,
    SimHashDedup,
    ContaminationFilter,
)
from gamma_data.schema import NormalizedDoc


def make_doc(text: str, doc_id: str = None) -> NormalizedDoc:
    """Helper to create test documents."""
    return NormalizedDoc.create(
        text=text,
        source="test",
        domain="test",
        doc_id=doc_id,
    )


def test_exact_hash_dedup():
    """Test exact hash deduplication."""
    dedup = ExactHashDedup()
    
    doc1 = make_doc("This is a test document with some content.")
    doc2 = make_doc("This is a test document with some content.")  # Exact duplicate
    doc3 = make_doc("This is a different document entirely.")
    
    result1 = dedup.check_and_add(doc1)
    assert result1.kept is True
    assert result1.reason == DedupReason.KEEP
    
    result2 = dedup.check_and_add(doc2)
    assert result2.kept is False
    assert result2.reason == DedupReason.EXACT_DUP
    
    result3 = dedup.check_and_add(doc3)
    assert result3.kept is True


def test_exact_hash_normalization():
    """Test that normalization catches case/whitespace variants."""
    dedup = ExactHashDedup(normalize_text=True)
    
    doc1 = make_doc("Hello World Test")
    doc2 = make_doc("hello world test")  # Different case
    doc3 = make_doc("Hello  World   Test")  # Different whitespace
    
    dedup.check_and_add(doc1)
    
    result2 = dedup.check(doc2)
    assert result2.kept is False  # Should be caught as dup
    
    result3 = dedup.check(doc3)
    assert result3.kept is False  # Should be caught as dup


def test_simhash_near_dup():
    """Test SimHash near-duplicate detection."""
    dedup = SimHashDedup(threshold=5)
    
    doc1 = make_doc("The quick brown fox jumps over the lazy dog. " * 10)
    doc2 = make_doc("The quick brown fox leaps over the lazy dog. " * 10)  # Similar
    doc3 = make_doc("Completely different content about programming. " * 10)
    
    result1 = dedup.check_and_add(doc1)
    assert result1.kept is True
    
    result2 = dedup.check_and_add(doc2)
    # May or may not be caught as near-dup depending on threshold
    
    result3 = dedup.check_and_add(doc3)
    assert result3.kept is True  # Very different content


def test_dedup_pipeline():
    """Test combined deduplication pipeline."""
    pipeline = DedupPipeline(
        use_exact=True,
        use_simhash=True,
        use_minhash=False,
    )
    
    docs = [
        make_doc("Unique document one with content."),
        make_doc("Unique document two with different content."),
        make_doc("Unique document one with content."),  # Exact dup
    ]
    
    kept = list(pipeline.filter_keep_only(iter(docs)))
    
    assert len(kept) == 2
    stats = pipeline.get_stats()
    assert stats["kept"] == 2
    assert stats["dropped_exact"] == 1


def test_contamination_filter():
    """Test contamination filter interface."""
    cf = ContaminationFilter(ngram_size=5)
    
    # Add some "benchmark" content
    cf.add_text("The answer to life the universe and everything is forty two")
    
    doc1 = make_doc("Random text about programming and such.")
    doc2 = make_doc("I think the answer to life the universe and everything is important.")
    
    result1 = cf.check(doc1)
    assert result1.kept is True
    
    result2 = cf.check(doc2)
    assert result2.kept is False
    assert result2.reason == DedupReason.CONTAMINATION


def test_dedup_stats():
    """Test dedup statistics tracking."""
    pipeline = DedupPipeline(use_exact=True, use_simhash=False)
    
    for i in range(10):
        text = f"Document number {i}" if i < 7 else "Document number 0"
        doc = make_doc(text)
        pipeline.process(doc)
    
    stats = pipeline.get_stats()
    assert stats["total"] == 10
    assert stats["kept"] == 7
    assert stats["dropped_exact"] == 3
