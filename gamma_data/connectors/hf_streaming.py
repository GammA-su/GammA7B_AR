"""HuggingFace streaming connector for various datasets."""

from __future__ import annotations

import logging
from typing import Any, Iterator, Optional

from datasets import load_dataset

from gamma_data.schema import NormalizedDoc

logger = logging.getLogger(__name__)


# Dataset configurations
HF_DATASETS = {
    # filtered_web domain
    "fineweb-2": {
        "hf_id": "HuggingFaceFW/fineweb-2",
        "domain": "filtered_web",
        "text_field": "text",
        "license_tag": "ODC-By-1.0",
        "subset": None,
        "split": "train",
    },
    # code_docs domain
    "the-stack-v2": {
        "hf_id": "bigcode/the-stack-v2",
        "domain": "code_docs",
        "text_field": "content",
        "license_tag": "various",  # Per-file licenses
        "subset": None,
        "split": "train",
    },
    "starcoder2data-extras": {
        "hf_id": "bigcode/starcoder2data-extras",
        "domain": "code_docs",
        "text_field": "content",
        "license_tag": "various",
        "subset": None,
        "split": "train",
    },
    # math domain
    "open-web-math": {
        "hf_id": "open-web-math/open-web-math",
        "domain": "math",
        "text_field": "text",
        "license_tag": "ODC-By-1.0",
        "subset": None,
        "split": "train",
    },
    # paper_teasers domain
    "arxiv-abstracts-2021": {
        "hf_id": "gfissore/arxiv-abstracts-2021",
        "domain": "paper_teasers",
        "text_field": "abstract",
        "license_tag": "CC0-1.0",
        "subset": None,
        "split": "train",
    },
    # Optional: proof-pile-2 (OFF by default)
    "proof-pile-2": {
        "hf_id": "EleutherAI/proof-pile-2",
        "domain": "math",
        "text_field": "text",
        "license_tag": "composite",  # Mixed licenses
        "subset": None,
        "split": "train",
        "optional": True,
        "dedup_against": ["open-web-math"],
    },
}


class HFStreamingConnector:
    """
    Connector for HuggingFace datasets in streaming mode.
    
    Yields NormalizedDoc objects for each record.
    """
    
    def __init__(
        self,
        source_name: str,
        domain_override: Optional[str] = None,
        license_override: Optional[str] = None,
        subset: Optional[str] = None,
        split: str = "train",
        trust_remote_code: bool = False,
    ):
        """
        Initialize the connector.
        
        Args:
            source_name: Name of the source (must be in HF_DATASETS or a valid HF ID)
            domain_override: Override the default domain
            license_override: Override the default license tag
            subset: Dataset subset/config name
            split: Dataset split
            trust_remote_code: Whether to trust remote code for dataset loading
        """
        self.source_name = source_name
        self.trust_remote_code = trust_remote_code
        
        if source_name in HF_DATASETS:
            config = HF_DATASETS[source_name]
            self.hf_id = config["hf_id"]
            self.domain = domain_override or config["domain"]
            self.text_field = config["text_field"]
            self.license_tag = license_override or config["license_tag"]
            self.subset = subset or config.get("subset")
            self.split = split or config.get("split", "train")
        else:
            # Assume it's a direct HF dataset ID
            self.hf_id = source_name
            self.domain = domain_override or "unknown"
            self.text_field = "text"
            self.license_tag = license_override
            self.subset = subset
            self.split = split
        
        self._dataset = None
    
    def _load_dataset(self):
        """Load dataset in streaming mode."""
        if self._dataset is None:
            logger.info(f"Loading HF dataset: {self.hf_id} (subset={self.subset}, split={self.split})")
            self._dataset = load_dataset(
                self.hf_id,
                name=self.subset,
                split=self.split,
                streaming=True,
                trust_remote_code=self.trust_remote_code,
            )
        return self._dataset
    
    def __iter__(self) -> Iterator[NormalizedDoc]:
        """Iterate over documents."""
        dataset = self._load_dataset()
        
        for idx, record in enumerate(dataset):
            text = record.get(self.text_field, "")
            
            if not text or not text.strip():
                continue
            
            # Extract optional metadata
            meta = {}
            for key in ["url", "id", "language", "timestamp", "license"]:
                if key in record and key != self.text_field:
                    meta[key] = record[key]
            
            # Per-file license handling (e.g., for code datasets)
            license_tag = self.license_tag
            if "license" in record:
                license_tag = record["license"]
            
            # Created timestamp if available
            created_at = None
            if "timestamp" in record:
                created_at = str(record["timestamp"])
            elif "created_at" in record:
                created_at = str(record["created_at"])
            
            yield NormalizedDoc.create(
                text=text.strip(),
                source=self.source_name,
                domain=self.domain,
                created_at=created_at,
                license_tag=license_tag,
                meta=meta,
            )
    
    def stream(self, max_docs: Optional[int] = None) -> Iterator[NormalizedDoc]:
        """
        Stream documents, optionally limiting count.
        
        Args:
            max_docs: Maximum number of documents to yield
            
        Yields:
            NormalizedDoc objects
        """
        count = 0
        for doc in self:
            yield doc
            count += 1
            if max_docs is not None and count >= max_docs:
                break


def get_available_sources() -> dict[str, dict]:
    """Get all available HuggingFace sources with their configs."""
    return {k: v for k, v in HF_DATASETS.items() if not v.get("optional", False)}


def get_optional_sources() -> dict[str, dict]:
    """Get optional HuggingFace sources (e.g., proof-pile-2)."""
    return {k: v for k, v in HF_DATASETS.items() if v.get("optional", False)}
