"""Document packer for creating fixed-length token sequences."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np
import zstandard as zstd

from gamma_data.schema import NormalizedDoc

logger = logging.getLogger(__name__)


@dataclass
class PackerConfig:
    """Configuration for the document packer."""
    seq_length: int = 4096
    vocab_size: int = 32000
    dtype: str = "uint32"
    tokenizer_path: Optional[str] = None
    pad_token_id: int = 0
    eos_token_id: int = 1
    bos_token_id: int = 2
    packing_version: str = "1.0"
    
    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in [
            "seq_length", "vocab_size", "dtype", "tokenizer_path",
            "pad_token_id", "eos_token_id", "bos_token_id", "packing_version"
        ]}
    
    def get_numpy_dtype(self):
        if self.dtype == "uint32":
            return np.uint32
        elif self.dtype == "uint16":
            if self.vocab_size > 65535:
                raise ValueError(f"vocab_size {self.vocab_size} > 65535: use uint32")
            return np.uint16
        raise ValueError(f"Unsupported dtype: {self.dtype}")


class TokenizerWrapper:
    """Wrapper supporting SentencePiece and tiktoken."""
    
    def __init__(self, tokenizer_path: Optional[str] = None,
                 use_tiktoken_fallback: bool = False,
                 tiktoken_encoding: str = "cl100k_base"):
        self.tokenizer_path = tokenizer_path
        self._tokenizer = None
        self._is_sp = False
        self._is_tiktoken = False
        
        if tokenizer_path:
            import sentencepiece as spm
            self._tokenizer = spm.SentencePieceProcessor()
            self._tokenizer.Load(tokenizer_path)
            self._is_sp = True
        elif use_tiktoken_fallback:
            import tiktoken
            self._tokenizer = tiktoken.get_encoding(tiktoken_encoding)
            self._is_tiktoken = True
        else:
            raise ValueError("Must provide tokenizer_path or enable tiktoken fallback")
    
    def encode(self, text: str) -> list[int]:
        if self._is_sp:
            return self._tokenizer.Encode(text)
        return self._tokenizer.encode(text)
    
    @property
    def vocab_size(self) -> int:
        if self._is_sp:
            return self._tokenizer.GetPieceSize()
        return self._tokenizer.n_vocab


@dataclass
class PackedShard:
    """A shard of packed token sequences."""
    path: Path
    metadata_path: Path
    n_seqs: int
    seq_length: int
    dtype: str


class DocumentPacker:
    """Document-aware packer preserving coherence."""
    
    def __init__(self, config: PackerConfig, tokenizer: Optional[TokenizerWrapper] = None):
        self.config = config
        self.tokenizer = tokenizer
        self._buffer: list[int] = []
        self.stats = {"docs_processed": 0, "tokens_total": 0, "seqs_created": 0}
    
    def add_document(self, doc: NormalizedDoc) -> Iterator[np.ndarray]:
        if not self.tokenizer:
            raise RuntimeError("Tokenizer not set")
        tokens = self.tokenizer.encode(doc.text) + [self.config.eos_token_id]
        self.stats["docs_processed"] += 1
        self.stats["tokens_total"] += len(tokens)
        self._buffer.extend(tokens)
        
        while len(self._buffer) >= self.config.seq_length:
            seq = self._buffer[:self.config.seq_length]
            self._buffer = self._buffer[self.config.seq_length:]
            self.stats["seqs_created"] += 1
            yield np.array(seq, dtype=self.config.get_numpy_dtype())
    
    def finalize(self, pad: bool = True) -> Optional[np.ndarray]:
        if not self._buffer:
            return None
        if not pad:
            self._buffer = []
            return None
        self._buffer.extend([self.config.pad_token_id] * (self.config.seq_length - len(self._buffer)))
        seq = np.array(self._buffer[:self.config.seq_length], dtype=self.config.get_numpy_dtype())
        self._buffer = []
        self.stats["seqs_created"] += 1
        return seq
    
    def pack_documents(self, docs: Iterator[NormalizedDoc], output_dir: Path,
                       shard_size: int = 10000) -> list[PackedShard]:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        shards, current, idx = [], [], 0
        
        def write_shard():
            nonlocal current, idx
            if not current:
                return
            data = np.stack(current)
            path = output_dir / f"shard_{idx:05d}.npy"
            meta_path = output_dir / f"shard_{idx:05d}.json"
            np.save(path, data)
            with open(meta_path, 'w') as f:
                json.dump({"n_seqs": len(current), "seq_length": self.config.seq_length,
                           "dtype": self.config.dtype, "vocab_size": self.config.vocab_size}, f)
            shards.append(PackedShard(path, meta_path, len(current), self.config.seq_length, self.config.dtype))
            current, idx = [], idx + 1
        
        for doc in docs:
            for seq in self.add_document(doc):
                current.append(seq)
                if len(current) >= shard_size:
                    write_shard()
        
        if (final := self.finalize()):
            current.append(final)
        if current:
            write_shard()
        return shards


class NormalizedShardWriter:
    """Writer for jsonl.zst normalized shards."""
    
    def __init__(self, output_dir: Path, docs_per_shard: int = 10000):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.docs_per_shard = docs_per_shard
        self._shard = 0
        self._count = 0
        self._writer = None
        self._file = None
        self.stats = {"total_docs": 0, "shards_created": 0}
    
    def _open(self):
        self._close()
        self._file = open(self.output_dir / f"normalized_{self._shard:05d}.jsonl.zst", 'wb')
        self._writer = zstd.ZstdCompressor(level=3).stream_writer(self._file)
        self._count = 0
    
    def _close(self):
        if self._writer:
            self._writer.close()
            self._writer = None
        if self._file:
            self._file.close()
            self._file = None
            self.stats["shards_created"] += 1
    
    def write(self, doc: NormalizedDoc):
        if not self._writer or self._count >= self.docs_per_shard:
            if self._writer:
                self._shard += 1
            self._open()
        self._writer.write((doc.to_json() + '\n').encode())
        self._count += 1
        self.stats["total_docs"] += 1
    
    def close(self):
        self._close()
    
    def __enter__(self):
        return self
    
    def __exit__(self, *args):
        self.close()


class NormalizedShardReader:
    """Reader for jsonl.zst normalized shards."""
    
    def __init__(self, input_path: Path):
        self.input_path = Path(input_path)
    
    def __iter__(self) -> Iterator[NormalizedDoc]:
        paths = [self.input_path] if self.input_path.is_file() else sorted(self.input_path.glob("*.jsonl.zst"))
        decompressor = zstd.ZstdDecompressor()
        for p in paths:
            with open(p, 'rb') as f:
                reader = decompressor.stream_reader(f)
                text_data = reader.read().decode('utf-8')
                for line in text_data.strip().split('\n'):
                    if line:
                        yield NormalizedDoc.from_json(line)
