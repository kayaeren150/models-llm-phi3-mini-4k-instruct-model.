import click
from rich import print
from .pipeline import build_index, answer_with_rag
from .config import Defaults

@click.group()
def cli():
    """Edge AI – Local LLM Assistant (RAG)"""

@cli.command()
@click.option('--data-dir', type=click.Path(exists=True, file_okay=False), required=True, help='Directory containing .txt/.md documents')
@click.option('--index-path', type=click.Path(file_okay=False), required=True, help='Where to store the vector index')
@click.option('--chunk-size', default=Defaults.chunk_size, show_default=True)
@click.option('--chunk-overlap', default=Defaults.chunk_overlap, show_default=True)
@click.option('--embedding-model', default=Defaults.embedding_model, show_default=True, help='Sentence-Transformers model name')
def index(data_dir, index_path, chunk_size, chunk_overlap, embedding_model):
    """Build vector index from local documents."""
    total = build_index(data_dir, index_path, chunk_size=chunk_size, chunk_overlap=chunk_overlap, embedding_model=embedding_model)
    print(f"[green]Indexed chunks:[/green] {total} → [bold]{index_path}[/bold]")

@cli.command()
@click.option('--index-path', type=click.Path(file_okay=False), required=True)
@click.option('--model-dir', type=click.Path(exists=True, file_okay=False), required=True, help='ONNX GenAI model directory')
@click.option('--question', '-q', type=str, required=True)
@click.option('--top-k', default=Defaults.top_k, show_default=True)
@click.option('--max-new-tokens', default=Defaults.max_new_tokens, show_default=True)
@click.option('--temperature', default=Defaults.temperature, show_default=True)
@click.option('--embedding-model', default=Defaults.embedding_model, show_default=True)
def ask(index_path, model_dir, question, top_k, max_new_tokens, temperature, embedding_model):
    """Ask a question with RAG over your local index."""
    answer = answer_with_rag(
        question=question,
        model_dir=model_dir,
        index_path=index_path,
        top_k=top_k,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        embedding_model=embedding_model
    )
    print("\n[bold cyan]Answer:[/bold cyan]\n" + answer)

if __name__ == '__main__':
    cli()
