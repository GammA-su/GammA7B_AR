"""Tests for document packing."""

import tempfile
from pathlib import Path

import numpy as np

from gamma_data.packer import (
    DocumentPacker,
    PackerConfig,
    NormalizedShardWriter,
    NormalizedShardReader,
)
from gamma_data.schema import NormalizedDoc


def make_doc(text: str) -> NormalizedDoc:
    """Helper to create test documents."""
    return NormalizedDoc.create(text=text, source="test", domain="test")


class MockTokenizer:
    """Mock tokenizer for testing."""
    
    def __init__(self, vocab_size: int = 1000):
        self._vocab_size = vocab_size
    
    def encode(self, text: str) -> list[int]:
        # Simple: each char becomes a token ID
        return [ord(c) % self._vocab_size for c in text]
    
    @property
    def vocab_size(self) -> int:
        return self._vocab_size


def test_packer_config():
    """Test packer configuration."""
    config = PackerConfig(seq_length=512, vocab_size=32000)
    
    assert config.get_numpy_dtype() == np.uint32
    assert config.seq_length == 512


def test_packer_config_uint16_validation():
    """Test uint16 validation for large vocab."""
    config = PackerConfig(dtype="uint16", vocab_size=100000)
    
    try:
        config.get_numpy_dtype()
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "65535" in str(e)


def test_packing_sequence_length():
    """Test that packed sequences have consistent length."""
    config = PackerConfig(seq_length=128, vocab_size=1000)
    tokenizer = MockTokenizer(vocab_size=1000)
    
    # Wrap mock tokenizer to match interface
    class TokenizerWrapper:
        def __init__(self, mock):
            self._mock = mock
        def encode(self, text):
            return self._mock.encode(text)
        @property
        def vocab_size(self):
            return self._mock.vocab_size
    
    packer = DocumentPacker(config, TokenizerWrapper(tokenizer))
    
    # Generate docs with varying lengths
    docs = [make_doc("x" * length) for length in [50, 100, 200, 300]]
    
    sequences = []
    for doc in docs:
        for seq in packer.add_document(doc):
            sequences.append(seq)
    
    # Finalize to get remaining
    final = packer.finalize(pad=True)
    if final is not None:
        sequences.append(final)
    
    # All sequences should have exactly seq_length
    for seq in sequences:
        assert seq.shape == (128,), f"Expected (128,), got {seq.shape}"
        assert seq.dtype == np.uint32


def test_packing_token_ids_valid():
    """Test that packed token IDs are within valid range."""
    config = PackerConfig(seq_length=64, vocab_size=256)
    tokenizer = MockTokenizer(vocab_size=256)
    
    class TokenizerWrapper:
        def __init__(self, mock):
            self._mock = mock
        def encode(self, text):
            return self._mock.encode(text)
        @property
        def vocab_size(self):
            return self._mock.vocab_size
    
    packer = DocumentPacker(config, TokenizerWrapper(tokenizer))
    
    doc = make_doc("Hello world! " * 50)
    sequences = list(packer.add_document(doc))
    
    for seq in sequences:
        assert seq.max() < 256
        assert seq.min() >= 0


def test_normalized_shard_roundtrip():
    """Test writing and reading normalized shards."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir)
        
        docs = [
            make_doc("First document content."),
            make_doc("Second document content."),
            make_doc("Third document content."),
        ]
        
        # Write
        with NormalizedShardWriter(output_dir, docs_per_shard=2) as writer:
            for doc in docs:
                writer.write(doc)
        
        # Read back
        reader = NormalizedShardReader(output_dir)
        read_docs = list(reader)
        
        assert len(read_docs) == 3
        assert read_docs[0].text == "First document content."
        assert read_docs[1].text == "Second document content."


def test_packer_stats():
    """Test packer statistics tracking."""
    config = PackerConfig(seq_length=32, vocab_size=256)
    tokenizer = MockTokenizer(vocab_size=256)
    
    class TokenizerWrapper:
        def __init__(self, mock):
            self._mock = mock
        def encode(self, text):
            return self._mock.encode(text)
        @property
        def vocab_size(self):
            return self._mock.vocab_size
    
    packer = DocumentPacker(config, TokenizerWrapper(tokenizer))
    
    for _ in range(5):
        doc = make_doc("Test content " * 10)
        list(packer.add_document(doc))
    
    packer.finalize()
    
    stats = packer.stats
    assert stats["docs_processed"] == 5
    assert stats["tokens_total"] > 0
    assert stats["seqs_created"] > 0
