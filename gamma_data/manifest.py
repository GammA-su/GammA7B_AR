"""YAML manifest parser for domain and source weights."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional

import yaml


@dataclass
class SourceConfig:
    """Configuration for a single data source."""
    name: str
    weight: float
    enabled: bool = True
    path: Optional[str] = None  # For local sources
    hf_dataset: Optional[str] = None  # For HuggingFace sources
    hf_subset: Optional[str] = None
    license_tag: Optional[str] = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class DomainConfig:
    """Configuration for a domain with multiple sources."""
    name: str
    weight: float
    sources: dict[str, SourceConfig] = field(default_factory=dict)
    
    def normalized_source_weights(self) -> dict[str, float]:
        """Get source weights normalized to sum to 1.0 within the domain."""
        enabled = {k: v for k, v in self.sources.items() if v.enabled}
        if not enabled:
            return {}
        total = sum(s.weight for s in enabled.values())
        if total == 0:
            return {}
        return {k: s.weight / total for k, s in enabled.items()}


@dataclass
class ManifestConfig:
    """
    Full manifest configuration with domains and sources.
    
    Supports nested weights:
    - Domain weights sum to 1.0 across all domains
    - Source weights within each domain are relative
    """
    domains: dict[str, DomainConfig] = field(default_factory=dict)
    seed: int = 42
    seq_length: int = 4096
    vocab_size: int = 32000
    tokenizer_path: Optional[str] = None
    chars_per_token: float = 4.0
    
    @classmethod
    def from_yaml(cls, path: Path | str) -> ManifestConfig:
        """Load manifest from YAML file."""
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data)
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ManifestConfig:
        """Create from dictionary."""
        domains = {}
        
        for domain_name, domain_data in data.get("domains", {}).items():
            sources = {}
            for src_name, src_data in domain_data.get("sources", {}).items():
                if isinstance(src_data, (int, float)):
                    # Simple weight-only format
                    sources[src_name] = SourceConfig(name=src_name, weight=float(src_data))
                else:
                    # Full config format
                    sources[src_name] = SourceConfig(
                        name=src_name,
                        weight=float(src_data.get("weight", 1.0)),
                        enabled=src_data.get("enabled", True),
                        path=src_data.get("path"),
                        hf_dataset=src_data.get("hf_dataset"),
                        hf_subset=src_data.get("hf_subset"),
                        license_tag=src_data.get("license_tag"),
                        extra=src_data.get("extra", {}),
                    )
            
            domains[domain_name] = DomainConfig(
                name=domain_name,
                weight=float(domain_data.get("weight", 0.0)),
                sources=sources,
            )
        
        return cls(
            domains=domains,
            seed=data.get("seed", 42),
            seq_length=data.get("seq_length", 4096),
            vocab_size=data.get("vocab_size", 32000),
            tokenizer_path=data.get("tokenizer_path"),
            chars_per_token=data.get("chars_per_token", 4.0),
        )
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        domains_dict = {}
        for name, domain in self.domains.items():
            sources_dict = {}
            for src_name, src in domain.sources.items():
                sources_dict[src_name] = {
                    "weight": src.weight,
                    "enabled": src.enabled,
                    "path": src.path,
                    "hf_dataset": src.hf_dataset,
                    "hf_subset": src.hf_subset,
                    "license_tag": src.license_tag,
                    "extra": src.extra,
                }
            domains_dict[name] = {
                "weight": domain.weight,
                "sources": sources_dict,
            }
        
        return {
            "domains": domains_dict,
            "seed": self.seed,
            "seq_length": self.seq_length,
            "vocab_size": self.vocab_size,
            "tokenizer_path": self.tokenizer_path,
            "chars_per_token": self.chars_per_token,
        }
    
    def to_yaml(self, path: Path | str) -> None:
        """Save manifest to YAML file."""
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)
    
    def normalized_domain_weights(self) -> dict[str, float]:
        """Get domain weights normalized to sum to 1.0."""
        enabled = {k: v for k, v in self.domains.items() if v.weight > 0}
        if not enabled:
            return {}
        total = sum(d.weight for d in enabled.values())
        return {k: d.weight / total for k, d in enabled.items()}
    
    def get_flat_weights(self) -> dict[tuple[str, str], float]:
        """
        Get flat (domain, source) -> weight mapping.
        
        Returns combined weights where each source's weight is:
        domain_weight * normalized_source_weight_within_domain
        """
        result = {}
        domain_weights = self.normalized_domain_weights()
        
        for domain_name, domain in self.domains.items():
            if domain_name not in domain_weights:
                continue
            domain_weight = domain_weights[domain_name]
            source_weights = domain.normalized_source_weights()
            
            for src_name, src_weight in source_weights.items():
                result[(domain_name, src_name)] = domain_weight * src_weight
        
        return result
    
    def validate(self) -> list[str]:
        """Validate manifest configuration. Returns list of errors."""
        errors = []
        
        domain_weights = self.normalized_domain_weights()
        if not domain_weights:
            errors.append("No enabled domains with positive weights")
        
        for domain_name, domain in self.domains.items():
            if domain.weight > 0 and not domain.sources:
                errors.append(f"Domain '{domain_name}' has weight but no sources")
            
            enabled_sources = [s for s in domain.sources.values() if s.enabled]
            if domain.weight > 0 and not enabled_sources:
                errors.append(f"Domain '{domain_name}' has no enabled sources")
        
        return errors


class DeterministicSampler:
    """
    Deterministic weighted sampler for documents.
    
    Supports token-based balancing to prevent long documents from
    dominating the weight distribution.
    """
    
    def __init__(
        self,
        manifest: ManifestConfig,
        seed: Optional[int] = None,
    ):
        self.manifest = manifest
        self.seed = seed if seed is not None else manifest.seed
        self.rng = random.Random(self.seed)
        
        # Track consumed tokens per (domain, source)
        self.consumed_tokens: dict[tuple[str, str], int] = {}
        self.target_weights = manifest.get_flat_weights()
        
        # Initialize consumed to 0
        for key in self.target_weights:
            self.consumed_tokens[key] = 0
    
    def _compute_sampling_weights(self) -> dict[tuple[str, str], float]:
        """
        Compute current sampling weights based on consumption.
        
        Sources that are under-consumed get higher weight.
        """
        total_consumed = sum(self.consumed_tokens.values()) + 1  # +1 to avoid div by 0
        
        weights = {}
        for key, target in self.target_weights.items():
            actual_ratio = self.consumed_tokens[key] / total_consumed
            # Weight is proportional to how much we're under the target
            deficit = max(0.0, target - actual_ratio)
            weights[key] = target + deficit
        
        # Normalize
        total = sum(weights.values())
        if total > 0:
            weights = {k: v / total for k, v in weights.items()}
        
        return weights
    
    def choose_source(self) -> tuple[str, str]:
        """
        Choose next (domain, source) pair based on current weights.
        
        Returns (domain_name, source_name).
        """
        weights = self._compute_sampling_weights()
        
        if not weights:
            raise ValueError("No sources available for sampling")
        
        keys = list(weights.keys())
        probs = [weights[k] for k in keys]
        
        # Weighted random choice
        choice = self.rng.choices(keys, weights=probs, k=1)[0]
        return choice
    
    def record_consumption(self, domain: str, source: str, estimated_tokens: int) -> None:
        """Record that tokens were consumed from a source."""
        key = (domain, source)
        if key in self.consumed_tokens:
            self.consumed_tokens[key] += estimated_tokens
    
    def get_stats(self) -> dict[str, Any]:
        """Get current consumption statistics."""
        total = sum(self.consumed_tokens.values())
        
        actual_ratios = {}
        for key, consumed in self.consumed_tokens.items():
            actual_ratios[f"{key[0]}/{key[1]}"] = consumed / total if total > 0 else 0.0
        
        target_ratios = {f"{k[0]}/{k[1]}": v for k, v in self.target_weights.items()}
        
        return {
            "total_tokens_consumed": total,
            "actual_ratios": actual_ratios,
            "target_ratios": target_ratios,
        }
    
    def sample_from_iterators(
        self,
        iterators: dict[tuple[str, str], Iterator],
        max_docs: Optional[int] = None,
        max_tokens: Optional[int] = None,
        chars_per_token: float = 4.0,
    ) -> Iterator:
        """
        Sample documents from multiple iterators according to weights.
        
        Args:
            iterators: Mapping from (domain, source) to document iterator
            max_docs: Maximum number of documents to yield
            max_tokens: Maximum estimated tokens to yield
            chars_per_token: Ratio for token estimation
            
        Yields:
            NormalizedDoc objects
        """
        from gamma_data.schema import NormalizedDoc
        
        exhausted = set()
        docs_yielded = 0
        tokens_yielded = 0
        
        while True:
            # Check limits
            if max_docs is not None and docs_yielded >= max_docs:
                break
            if max_tokens is not None and tokens_yielded >= max_tokens:
                break
            
            # Choose source
            try:
                domain, source = self.choose_source()
            except ValueError:
                break
            
            key = (domain, source)
            
            # Skip exhausted iterators
            if key in exhausted:
                if len(exhausted) >= len(iterators):
                    break
                continue
            
            if key not in iterators:
                exhausted.add(key)
                continue
            
            # Try to get next document
            try:
                doc = next(iterators[key])
                
                # Ensure it's a NormalizedDoc
                if isinstance(doc, dict):
                    doc = NormalizedDoc.from_dict(doc)
                
                # Track consumption
                est_tokens = doc.estimated_tokens(chars_per_token)
                self.record_consumption(domain, source, est_tokens)
                
                docs_yielded += 1
                tokens_yielded += est_tokens
                
                yield doc
                
            except StopIteration:
                exhausted.add(key)
                if len(exhausted) >= len(iterators):
                    break
