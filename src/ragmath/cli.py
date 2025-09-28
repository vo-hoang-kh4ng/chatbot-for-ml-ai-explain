import click
from pathlib import Path
from rich import print
from .config import RAGConfig
from .pipeline import RAGPipeline

@click.group()
def cli():
    """RAG CLI for math explanations."""

@cli.command()
@click.option("--input", "input_dir", type=click.Path(exists=True, file_okay=False), required=True)
@click.option("--index", "index_dir", type=click.Path(file_okay=False), required=True)
@click.option("--model", "embed_model", default="all-MiniLM-L6-v2", help="Embedding model key or HF name")
@click.option("--metric", default="ip", type=click.Choice(["ip", "l2"]))
@click.option("--target_tokens", default=256, type=int)
@click.option("--overlap_tokens", default=64, type=int)
@click.option("--headings/--no-headings", default=True)
def ingest(input_dir, index_dir, embed_model, metric, target_tokens, overlap_tokens, headings):
    """Build search index from input documents."""
    cfg = RAGConfig()
    cfg.embed.model_name = embed_model
    cfg.faiss.metric = metric
    cfg.chunk.target_tokens = target_tokens
    cfg.chunk.overlap_tokens = overlap_tokens
    cfg.chunk.use_headings_split = headings

    pipe = RAGPipeline(cfg)
    pipe.build_index(Path(input_dir), Path(index_dir))
    print(f"[green]Built index at {index_dir}[/green]")

@cli.command()
@click.option("--index", "index_dir", type=click.Path(exists=True, file_okay=False), required=True)
@click.option("--question", prompt=True, help="Your question")
@click.option("--topk", default=3, type=int)
@click.option("--generator", default="google/flan-t5-base")
@click.option("--temperature", default=0.0, type=float)
@click.option("--max_new_tokens", default=512, type=int)
def ask(index_dir, question, topk, generator, temperature, max_new_tokens):
    """Ask a question using the RAG system."""
    cfg = RAGConfig()
    cfg.top_k = topk
    cfg.generate.model_name = generator
    cfg.generate.temperature = temperature
    cfg.generate.max_new_tokens = max_new_tokens
    cfg.generate.top_p = 0.95 if temperature > 0 else 1.0

    pipe = RAGPipeline(cfg)
    result = pipe.answer(question, Path(index_dir), top_k=topk)

    print("\n[bold]Answer:[/bold]\n")
    print(result["answer"]) 
    print("\n[bold]Contexts:[/bold]")
    for i, h in enumerate(result["contexts"], 1):
        print(f"[{i}] score={h['score']:.3f} source={h['source']}#chunk{h['chunk_id']}")

if __name__ == "__main__":
    cli()