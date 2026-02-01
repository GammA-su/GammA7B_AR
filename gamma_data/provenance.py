"""Provenance and audit tracking for shards."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


@dataclass
class ShardManifest:
    """Manifest for a normalized or packed shard with provenance info."""
    shard_id: str
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    shard_type: str = "normalized"  # "normalized" or "packed"
    
    # Counts
    total_docs: int = 0
    total_bytes: int = 0
    estimated_tokens: int = 0
    
    # Per-domain stats
    by_domain: dict[str, int] = field(default_factory=dict)
    by_source: dict[str, int] = field(default_factory=dict)
    
    # Filter stats
    filter_stats: dict[str, dict[str, int]] = field(default_factory=dict)
    
    # Dedup stats
    dedup_stats: dict[str, int] = field(default_factory=dict)
    
    # Provenance
    source_manifest_hash: Optional[str] = None
    config_hash: Optional[str] = None
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id,
            "created_at": self.created_at,
            "shard_type": self.shard_type,
            "stats": {
                "total_docs": self.total_docs,
                "total_bytes": self.total_bytes,
                "estimated_tokens": self.estimated_tokens,
                "by_domain": self.by_domain,
                "by_source": self.by_source,
            },
            "filter_stats": self.filter_stats,
            "dedup_stats": self.dedup_stats,
            "provenance": {
                "source_manifest_hash": self.source_manifest_hash,
                "config_hash": self.config_hash,
            },
        }
    
    def save(self, path: Path):
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, path: Path) -> "ShardManifest":
        with open(path) as f:
            data = json.load(f)
        stats = data.get("stats", {})
        prov = data.get("provenance", {})
        return cls(
            shard_id=data["shard_id"],
            created_at=data.get("created_at", ""),
            shard_type=data.get("shard_type", "normalized"),
            total_docs=stats.get("total_docs", 0),
            total_bytes=stats.get("total_bytes", 0),
            estimated_tokens=stats.get("estimated_tokens", 0),
            by_domain=stats.get("by_domain", {}),
            by_source=stats.get("by_source", {}),
            filter_stats=data.get("filter_stats", {}),
            dedup_stats=data.get("dedup_stats", {}),
            source_manifest_hash=prov.get("source_manifest_hash"),
            config_hash=prov.get("config_hash"),
        )


class ProvenanceTracker:
    """Tracks provenance during pipeline execution."""
    
    def __init__(self, run_id: Optional[str] = None):
        self.run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.by_domain: dict[str, int] = {}
        self.by_source: dict[str, int] = {}
        self.total_docs = 0
        self.total_bytes = 0
        self.total_tokens = 0
        self.filter_stats: dict[str, int] = {"kept": 0}
        self.dedup_stats: dict[str, int] = {"kept": 0}
    
    def record_doc(self, domain: str, source: str, text_len: int, est_tokens: int):
        self.by_domain[domain] = self.by_domain.get(domain, 0) + 1
        self.by_source[source] = self.by_source.get(source, 0) + 1
        self.total_docs += 1
        self.total_bytes += text_len
        self.total_tokens += est_tokens
    
    def record_filter(self, reason: str, kept: bool):
        if kept:
            self.filter_stats["kept"] = self.filter_stats.get("kept", 0) + 1
        else:
            self.filter_stats[reason] = self.filter_stats.get(reason, 0) + 1
    
    def record_dedup(self, reason: str, kept: bool):
        if kept:
            self.dedup_stats["kept"] = self.dedup_stats.get("kept", 0) + 1
        else:
            self.dedup_stats[reason] = self.dedup_stats.get(reason, 0) + 1
    
    def create_manifest(self, shard_id: str, shard_type: str = "normalized",
                        source_manifest_hash: Optional[str] = None) -> ShardManifest:
        return ShardManifest(
            shard_id=shard_id,
            shard_type=shard_type,
            total_docs=self.total_docs,
            total_bytes=self.total_bytes,
            estimated_tokens=self.total_tokens,
            by_domain=dict(self.by_domain),
            by_source=dict(self.by_source),
            filter_stats={"dropped": {k: v for k, v in self.filter_stats.items() if k != "kept"},
                          "kept": self.filter_stats.get("kept", 0)},
            dedup_stats=dict(self.dedup_stats),
            source_manifest_hash=source_manifest_hash,
        )
    
    def reset(self):
        self.by_domain.clear()
        self.by_source.clear()
        self.total_docs = 0
        self.total_bytes = 0
        self.total_tokens = 0
        self.filter_stats = {"kept": 0}
        self.dedup_stats = {"kept": 0}


def compute_manifest_hash(manifest_path: Path) -> str:
    """Compute SHA256 hash of a manifest file."""
    content = manifest_path.read_bytes()
    return hashlib.sha256(content).hexdigest()[:16]
