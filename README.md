# GammA-7B Stage A Data Pipeline

Reproducible, license-conscious pretraining data pipeline for the GammA-7B decoder-only model.

## Features

- **Unified Schema**: All documents normalized to `{text, source, domain, doc_id, created_at, license_tag, meta}`
- **Streaming-first**: HuggingFace datasets in streaming mode (no full download required)
- **Deterministic Sampling**: Token-based weighted sampling with configurable seed
- **Deduplication**: Exact hash (always ON) + SimHash (default) + MinHash (optional) + contamination hooks
- **Quality Filtering**: Pluggable filters (length, language, garbage, boilerplate) - no GPU required
- **Document-aware Packing**: Preserves document coherence in fixed-length sequences
- **Provenance Tracking**: Full audit trail with per-shard manifests

## Stage A Ratios

| Domain | Weight | Sources |
|--------|--------|---------|
| filtered_web | 30% | fineweb-2 |
| books_longform | 18% | openstax-text, gutenberg_clean_en |
| reference | 8% | wikipedia |
| forums_qa | 10% | stackexchange |
| code_docs | 18% | the-stack-v2, starcoder2data-extras |
| math | 12% | open-web-math |
| tutorials_notebooks | 2% | (add sources) |
| paper_teasers | 2% | arxiv-abstracts-2021 |

## Quick Start

```bash
# Create venv and install
cd /home/alpahos/1to/GammA\ AR\ 7B
uv venv
uv pip install -e ".[dev]"

# Run tests
uv run pytest tests/ -v

# Smoke test (tiny sample)
uv run gamma-data download-stream-sources \
    --manifest config/stage_a_manifest.yaml \
    --output ./smoke_output/normalized \
    --smoke-test

# Pack (requires tokenizer)
uv run gamma-data pack \
    ./smoke_output/normalized \
    --output ./smoke_output/packed \
    --tokenizer /path/to/tokenizer.model \
    --seq-length 128
```

## CLI Commands

| Command | Description |
|---------|-------------|
| `download-stream-sources` | Stream HuggingFace datasets → normalized jsonl.zst |
| `ingest-local` | Process Wikipedia/StackExchange dumps |
| `normalize` | Combine and sample from multiple sources |
| `dedup` | Run exact + near-dup deduplication |
| `pack` | Convert normalized shards → packed uint32 sequences |
| `report` | Generate aggregate statistics |

## Configuration

Edit `config/stage_a_manifest.yaml` to:
- Adjust domain weights
- Enable/disable sources
- Set tokenizer path
- Configure sequence length (default: 4096)

### Proof-Pile-2 (Optional)

Disabled by default due to composite licensing. To enable:
```yaml
domains:
  math:
    sources:
      proof-pile-2:
        enabled: true
        weight: 0.3  # Relative to other math sources
```

## Packed Format

Output: numpy memmap files with uint32 token IDs

**Per-shard metadata JSON**:
```json
{
  "n_seqs": 10000,
  "seq_length": 4096,
  "dtype": "uint32",
  "vocab_size": 32000,
  "tokenizer_path": "path/to/tokenizer.model"
}
```

## License Notes

Each document carries a `license_tag` for audit:
- `fineweb-2`: ODC-By-1.0
- `gutenberg`: PD (Public Domain)
- `wikipedia`: CC-BY-SA-3.0
- `stackexchange`: CC-BY-SA-4.0
- `the-stack-v2`: Various (per-file)
# GammA7B_AR
