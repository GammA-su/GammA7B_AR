"""Book data source connectors."""

from __future__ import annotations

import logging
from typing import Iterator, Optional

from datasets import load_dataset

from gamma_data.schema import NormalizedDoc

logger = logging.getLogger(__name__)


# Book dataset configurations
BOOK_DATASETS = {
    "openstax-text": {
        "hf_id": "crumb/openstax-text",
        "text_field": "text",
        "license_tag": "CC-BY-4.0",
        "split": "train",
    },
    "open-text-books": {
        "hf_id": "izumi-lab/open-text-books",
        "text_field": "text",
        "license_tag": "various",
        "split": "train",
    },
    "gutenberg_clean_en": {
        "hf_id": "nikolina-p/gutenberg_clean_en",
        "text_field": "text",
        "license_tag": "PD",  # Public Domain
        "split": "train",
    },
}


class BooksConnector:
    """
    Connector for book datasets.
    
    Supports:
    - crumb/openstax-text (or izumi-lab/open-text-books)
    - nikolina-p/gutenberg_clean_en
    
    Each maintains distinct source tags for provenance.
    """
    
    DOMAIN = "books_longform"
    
    def __init__(
        self,
        source_name: str,
        license_override: Optional[str] = None,
        split: str = "train",
        trust_remote_code: bool = False,
    ):
        """
        Initialize the connector.
        
        Args:
            source_name: Name of the book source
            license_override: Override the default license tag
            split: Dataset split
            trust_remote_code: Whether to trust remote code
        """
        if source_name not in BOOK_DATASETS:
            raise ValueError(
                f"Unknown book source: {source_name}. "
                f"Available: {list(BOOK_DATASETS.keys())}"
            )
        
        self.source_name = source_name
        config = BOOK_DATASETS[source_name]
        self.hf_id = config["hf_id"]
        self.text_field = config["text_field"]
        self.license_tag = license_override or config["license_tag"]
        self.split = split or config.get("split", "train")
        self.trust_remote_code = trust_remote_code
        
        self._dataset = None
    
    def _load_dataset(self):
        """Load dataset in streaming mode."""
        if self._dataset is None:
            logger.info(f"Loading book dataset: {self.hf_id}")
            self._dataset = load_dataset(
                self.hf_id,
                split=self.split,
                streaming=True,
                trust_remote_code=self.trust_remote_code,
            )
        return self._dataset
    
    def __iter__(self) -> Iterator[NormalizedDoc]:
        """Iterate over book documents."""
        dataset = self._load_dataset()
        
        for record in dataset:
            text = record.get(self.text_field, "")
            
            if not text or not text.strip():
                continue
            
            # Extract book-specific metadata
            meta = {}
            for key in ["title", "author", "url", "id", "language", "year"]:
                if key in record:
                    meta[key] = record[key]
            
            # Per-record license if available
            license_tag = self.license_tag
            if "license" in record:
                license_tag = record["license"]
            
            yield NormalizedDoc.create(
                text=text.strip(),
                source=self.source_name,
                domain=self.DOMAIN,
                license_tag=license_tag,
                meta=meta,
            )
    
    def stream(self, max_docs: Optional[int] = None) -> Iterator[NormalizedDoc]:
        """Stream documents with optional limit."""
        count = 0
        for doc in self:
            yield doc
            count += 1
            if max_docs is not None and count >= max_docs:
                break


def get_all_book_sources() -> list[str]:
    """Get list of available book sources."""
    return list(BOOK_DATASETS.keys())


def create_all_book_connectors(
    sources: Optional[list[str]] = None,
) -> dict[str, BooksConnector]:
    """
    Create connectors for multiple book sources.
    
    Args:
        sources: List of source names to create. If None, creates all.
        
    Returns:
        Dictionary mapping source name to connector.
    """
    if sources is None:
        sources = get_all_book_sources()
    
    return {name: BooksConnector(name) for name in sources}
