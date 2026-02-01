"""Tests for manifest parsing and deterministic sampling."""

import tempfile
from pathlib import Path

import yaml

from gamma_data.manifest import DeterministicSampler, ManifestConfig
from gamma_data.schema import NormalizedDoc


def test_manifest_parsing():
    """Test YAML manifest parsing."""
    manifest_yaml = """
domains:
  test_domain:
    weight: 0.6
    sources:
      source_a:
        weight: 0.7
        hf_dataset: test/dataset-a
      source_b:
        weight: 0.3
        enabled: false
  other_domain:
    weight: 0.4
    sources:
      source_c: 1.0
seed: 123
seq_length: 2048
"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        f.write(manifest_yaml)
        f.flush()
        config = ManifestConfig.from_yaml(f.name)
    
    assert len(config.domains) == 2
    assert config.domains["test_domain"].weight == 0.6
    assert config.seed == 123
    assert config.seq_length == 2048
    
    # Check source parsing
    sources = config.domains["test_domain"].sources
    assert "source_a" in sources
    assert sources["source_a"].weight == 0.7
    assert sources["source_b"].enabled is False


def test_weight_normalization():
    """Test domain and source weight normalization."""
    config = ManifestConfig.from_dict({
        "domains": {
            "d1": {"weight": 30, "sources": {"s1": 2, "s2": 3}},
            "d2": {"weight": 70, "sources": {"s3": 1}},
        }
    })
    
    domain_weights = config.normalized_domain_weights()
    assert abs(domain_weights["d1"] - 0.3) < 0.001
    assert abs(domain_weights["d2"] - 0.7) < 0.001
    
    source_weights = config.domains["d1"].normalized_source_weights()
    assert abs(source_weights["s1"] - 0.4) < 0.001
    assert abs(source_weights["s2"] - 0.6) < 0.001


def test_flat_weights():
    """Test flat (domain, source) weight computation."""
    config = ManifestConfig.from_dict({
        "domains": {
            "d1": {"weight": 0.5, "sources": {"s1": 1.0}},
            "d2": {"weight": 0.5, "sources": {"s2": 0.4, "s3": 0.6}},
        }
    })
    
    flat = config.get_flat_weights()
    assert abs(flat[("d1", "s1")] - 0.5) < 0.001
    assert abs(flat[("d2", "s2")] - 0.2) < 0.001
    assert abs(flat[("d2", "s3")] - 0.3) < 0.001


def test_deterministic_sampling():
    """Test that sampling is deterministic with same seed."""
    config = ManifestConfig.from_dict({
        "domains": {
            "d1": {"weight": 0.5, "sources": {"s1": 1.0}},
            "d2": {"weight": 0.5, "sources": {"s2": 1.0}},
        },
        "seed": 42,
    })
    
    sampler1 = DeterministicSampler(config, seed=42)
    choices1 = [sampler1.choose_source() for _ in range(100)]
    
    sampler2 = DeterministicSampler(config, seed=42)
    choices2 = [sampler2.choose_source() for _ in range(100)]
    
    assert choices1 == choices2


def test_token_based_balancing():
    """Test token-based balancing approximation."""
    config = ManifestConfig.from_dict({
        "domains": {
            "d1": {"weight": 0.5, "sources": {"s1": 1.0}},
            "d2": {"weight": 0.5, "sources": {"s2": 1.0}},
        },
        "seed": 42,
    })
    
    sampler = DeterministicSampler(config, seed=42)
    
    # Simulate heavy consumption from d1
    sampler.record_consumption("d1", "s1", 10000)
    sampler.record_consumption("d2", "s2", 100)
    
    # Next choices should favor d2 (under-consumed)
    choices = [sampler.choose_source() for _ in range(50)]
    d2_count = sum(1 for c in choices if c[0] == "d2")
    
    # d2 should be heavily favored
    assert d2_count >= 25  # d2 should be favored when under-consumed


def test_manifest_validation():
    """Test manifest validation."""
    # Valid manifest
    valid = ManifestConfig.from_dict({
        "domains": {"d1": {"weight": 1.0, "sources": {"s1": 1.0}}}
    })
    assert valid.validate() == []
    
    # Domain with no sources
    invalid = ManifestConfig.from_dict({
        "domains": {"d1": {"weight": 1.0, "sources": {}}}
    })
    errors = invalid.validate()
    assert len(errors) > 0
    assert "no sources" in errors[0].lower()
