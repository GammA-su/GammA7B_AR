"""Typer CLI for gamma-data pipeline."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.logging import RichHandler

app = typer.Typer(name="gamma-data", help="GammA-7B Stage A Data Pipeline")
console = Console()

logging.basicConfig(level=logging.INFO, handlers=[RichHandler(console=console)])
logger = logging.getLogger("gamma_data")


@app.command()
def download_stream_sources(
    manifest: Path = typer.Option(..., help="Path to manifest YAML"),
    output: Path = typer.Option(..., help="Output directory"),
    max_docs: Optional[int] = typer.Option(None, help="Max docs per source"),
    smoke_test: bool = typer.Option(False, help="Run with tiny sample (10 docs)"),
):
    """Download and normalize HuggingFace streaming sources."""
    from gamma_data.manifest import ManifestConfig
    from gamma_data.connectors.hf_streaming import HFStreamingConnector
    from gamma_data.packer import NormalizedShardWriter
    
    if smoke_test:
        max_docs = 10
    
    config = ManifestConfig.from_yaml(manifest)
    output.mkdir(parents=True, exist_ok=True)
    
    for domain_name, domain in config.domains.items():
        for src_name, src in domain.sources.items():
            if not src.enabled or not src.hf_dataset:
                continue
            
            console.print(f"[bold]Processing {domain_name}/{src_name}[/bold]")
            out_dir = output / domain_name / src_name
            
            try:
                connector = HFStreamingConnector(
                    source_name=src_name,
                    domain_override=domain_name,
                )
                with NormalizedShardWriter(out_dir) as writer:
                    for doc in connector.stream(max_docs=max_docs):
                        writer.write(doc)
                console.print(f"  ✓ Wrote {writer.stats['total_docs']} docs")
            except Exception as e:
                console.print(f"  [red]✗ Error: {e}[/red]")


@app.command()
def ingest_local(
    source_type: str = typer.Argument(..., help="Source type: wikipedia, stackexchange"),
    input_path: Path = typer.Argument(..., help="Path to dump file"),
    output: Path = typer.Option(..., help="Output directory"),
    max_docs: Optional[int] = typer.Option(None, help="Max docs to process"),
    site_name: Optional[str] = typer.Option(None, help="Site name (for stackexchange)"),
):
    """Ingest local dumps (Wikipedia, StackExchange)."""
    from gamma_data.packer import NormalizedShardWriter
    
    output.mkdir(parents=True, exist_ok=True)
    
    if source_type == "wikipedia":
        from gamma_data.connectors.wikipedia import WikipediaConnector
        connector = WikipediaConnector(input_path)
    elif source_type == "stackexchange":
        from gamma_data.connectors.stackexchange import StackExchangeConnector
        connector = StackExchangeConnector(input_path, site_name=site_name)
    else:
        raise typer.BadParameter(f"Unknown source type: {source_type}")
    
    with NormalizedShardWriter(output) as writer:
        for doc in connector.stream(max_docs=max_docs):
            writer.write(doc)
    
    console.print(f"[green]✓ Wrote {writer.stats['total_docs']} docs to {output}[/green]")


@app.command()
def normalize(
    input_dir: Path = typer.Argument(..., help="Input directory with sources"),
    output: Path = typer.Option(..., help="Output directory"),
    manifest: Optional[Path] = typer.Option(None, help="Manifest for sampling"),
    max_docs: Optional[int] = typer.Option(None, help="Max total docs"),
    smoke_test: bool = typer.Option(False, help="Smoke test (100 docs)"),
):
    """Normalize and optionally sample documents."""
    from gamma_data.packer import NormalizedShardReader, NormalizedShardWriter
    
    if smoke_test:
        max_docs = 100
    
    output.mkdir(parents=True, exist_ok=True)
    count = 0
    
    with NormalizedShardWriter(output) as writer:
        for shard_dir in sorted(input_dir.rglob("*.jsonl.zst")):
            for doc in NormalizedShardReader(shard_dir):
                writer.write(doc)
                count += 1
                if max_docs and count >= max_docs:
                    break
            if max_docs and count >= max_docs:
                break
    
    console.print(f"[green]✓ Normalized {count} docs[/green]")


@app.command()
def dedup(
    input_dir: Path = typer.Argument(..., help="Input normalized shards"),
    output: Path = typer.Option(..., help="Output directory"),
    use_simhash: bool = typer.Option(True, help="Enable SimHash near-dup"),
    use_minhash: bool = typer.Option(False, help="Enable MinHash (slow)"),
):
    """Run deduplication on normalized shards."""
    from gamma_data.dedup import DedupPipeline
    from gamma_data.packer import NormalizedShardReader, NormalizedShardWriter
    
    output.mkdir(parents=True, exist_ok=True)
    pipeline = DedupPipeline(use_simhash=use_simhash, use_minhash=use_minhash)
    
    with NormalizedShardWriter(output) as writer:
        for shard in sorted(input_dir.glob("*.jsonl.zst")):
            for doc in pipeline.filter_keep_only(NormalizedShardReader(shard)):
                writer.write(doc)
    
    stats = pipeline.get_stats()
    console.print(f"[green]✓ Kept {stats['kept']}/{stats['total']} docs[/green]")


@app.command()
def pack(
    input_dir: Path = typer.Argument(..., help="Input normalized shards"),
    output: Path = typer.Option(..., help="Output directory"),
    tokenizer: Path = typer.Option(..., help="Path to tokenizer .model"),
    seq_length: int = typer.Option(4096, help="Sequence length"),
    shard_size: int = typer.Option(10000, help="Sequences per shard"),
):
    """Pack normalized docs into token sequences."""
    from gamma_data.packer import DocumentPacker, PackerConfig, TokenizerWrapper, NormalizedShardReader
    
    output.mkdir(parents=True, exist_ok=True)
    
    tok = TokenizerWrapper(str(tokenizer))
    config = PackerConfig(seq_length=seq_length, vocab_size=tok.vocab_size, tokenizer_path=str(tokenizer))
    packer = DocumentPacker(config, tok)
    
    shards = packer.pack_documents(NormalizedShardReader(input_dir), output, shard_size)
    console.print(f"[green]✓ Created {len(shards)} packed shards[/green]")


@app.command()
def report(
    input_dir: Path = typer.Argument(..., help="Directory with manifest JSONs"),
    output: Optional[Path] = typer.Option(None, help="Output report file"),
):
    """Generate aggregate statistics report."""
    import json
    from gamma_data.provenance import ShardManifest
    
    total_docs, total_tokens = 0, 0
    by_domain: dict[str, int] = {}
    
    for manifest_path in input_dir.rglob("*.json"):
        try:
            m = ShardManifest.load(manifest_path)
            total_docs += m.total_docs
            total_tokens += m.estimated_tokens
            for d, c in m.by_domain.items():
                by_domain[d] = by_domain.get(d, 0) + c
        except Exception:
            continue
    
    report_data = {
        "total_docs": total_docs,
        "total_tokens": total_tokens,
        "by_domain": by_domain,
    }
    
    console.print(f"Total docs: {total_docs:,}")
    console.print(f"Est. tokens: {total_tokens:,}")
    console.print("By domain:", by_domain)
    
    if output:
        with open(output, 'w') as f:
            json.dump(report_data, f, indent=2)


if __name__ == "__main__":
    app()
