"""Unified document schema for the data pipeline."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class NormalizedDoc:
    """
    Unified schema for all documents in the pipeline.
    
    Attributes:
        text: The document content.
        source: Data source name (e.g., "fineweb-2", "gutenberg").
        domain: Domain category (e.g., "filtered_web", "books_longform").
        doc_id: Deterministic hash-based unique identifier.
        created_at: Optional creation timestamp (ISO format).
        license_tag: Optional license identifier (e.g., "CC-BY-4.0", "PD").
        meta: Optional additional metadata dict.
    """
    text: str
    source: str
    domain: str
    doc_id: str
    created_at: Optional[str] = None
    license_tag: Optional[str] = None
    meta: Optional[dict[str, Any]] = field(default_factory=dict)
    
    @classmethod
    def create(
        cls,
        text: str,
        source: str,
        domain: str,
        created_at: Optional[str] = None,
        license_tag: Optional[str] = None,
        meta: Optional[dict[str, Any]] = None,
        doc_id: Optional[str] = None,
    ) -> NormalizedDoc:
        """
        Factory method that auto-generates doc_id if not provided.
        
        The doc_id is a deterministic hash of (source, domain, text[:1000]).
        """
        if doc_id is None:
            hash_input = f"{source}|{domain}|{text[:1000]}"
            doc_id = hashlib.sha256(hash_input.encode("utf-8")).hexdigest()[:16]
        
        return cls(
            text=text,
            source=source,
            domain=domain,
            doc_id=doc_id,
            created_at=created_at,
            license_tag=license_tag,
            meta=meta if meta is not None else {},
        )
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)
    
    def to_json(self) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False)
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NormalizedDoc:
        """Create from dictionary."""
        return cls(**data)
    
    @classmethod
    def from_json(cls, json_str: str) -> NormalizedDoc:
        """Deserialize from JSON string."""
        return cls.from_dict(json.loads(json_str))
    
    def estimated_tokens(self, chars_per_token: float = 4.0) -> int:
        """
        Estimate token count using character ratio.
        
        Default ratio of 4 chars/token is typical for English text.
        """
        return max(1, int(len(self.text) / chars_per_token))


# Domain constants matching Stage A ratios
DOMAINS = {
    "filtered_web": 0.30,
    "books_longform": 0.18,
    "reference": 0.08,
    "forums_qa": 0.10,
    "code_docs": 0.18,
    "math": 0.12,
    "tutorials_notebooks": 0.02,
    "paper_teasers": 0.02,
}


def validate_domain(domain: str) -> bool:
    """Check if domain is valid."""
    return domain in DOMAINS
