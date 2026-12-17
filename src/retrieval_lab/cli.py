"""Command-line entry points for the Retrieval Lab workspace."""

from collections.abc import Iterator
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table
from sqlalchemy.exc import SQLAlchemyError

from retrieval_lab import storage
from retrieval_lab.evaluation import benchmark
from retrieval_lab.ingestion import read_documents, read_questions
from retrieval_lab.models import BenchmarkConfig, Report

app = typer.Typer(
    help="Benchmark document retrieval against labeled questions.", no_args_is_help=True
)


class OutputFormat(StrEnum):
    terminal = "terminal"
    json = "json"


FormatOption = Annotated[OutputFormat, typer.Option("--format", help="Report output format.")]


@contextmanager
def _handle_errors() -> Iterator[None]:
    try:
        yield
    except (ValueError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    except SQLAlchemyError as exc:
        typer.echo(
            "Error: PostgreSQL operation failed. Check RETRIEVAL_LAB_DATABASE_URL "
            "or start the local service with 'docker compose up --detach --wait db'.",
            err=True,
        )
        raise typer.Exit(1) from exc


def _display(report: Report, output_format: OutputFormat) -> None:
    if output_format == OutputFormat.json:
        typer.echo(report.model_dump_json(indent=2))
        return
    k = report.config.top_k
    table = Table(
        "Strategy",
        f"Recall@{k}",
        f"MRR@{k}",
        f"NDCG@{k}",
        title=(
            f"{report.document_count} documents · {report.chunk_count} chunks · "
            f"{len(report.queries)} queries"
        ),
    )
    metrics = report.metrics
    table.add_row(
        report.strategy.upper(),
        f"{metrics.recall:.4f}",
        f"{metrics.mrr:.4f}",
        f"{metrics.ndcg:.4f}",
    )
    Console().print(table)


@app.command()
def ingest(
    directory: Annotated[Path, typer.Argument(exists=True, file_okay=False, readable=True)],
) -> None:
    """Replace the collection and clear the last report using a directory of Markdown files."""
    with _handle_errors():
        documents = read_documents(directory)
        with storage.workspace() as connection:
            storage.replace_documents(connection, documents)
    typer.echo(f"Ingested {len(documents)} documents.")


@app.command("benchmark")
def run_benchmark(
    dataset: Annotated[Path, typer.Option(exists=True, dir_okay=False, readable=True)],
    strategies: Annotated[str, typer.Option(help="Retrieval strategy. Currently bm25.")] = "bm25",
    top_k: Annotated[int, typer.Option(min=1, help="Document cutoff for all metrics.")] = 5,
    chunk_size: Annotated[int, typer.Option(min=1, help="Maximum words per chunk.")] = 256,
    overlap: Annotated[int, typer.Option(min=0, help="Words shared by adjacent chunks.")] = 0,
    output_format: FormatOption = OutputFormat.terminal,
) -> None:
    """Build a BM25 index, score each question and save the latest report."""
    if strategies != "bm25":
        raise typer.BadParameter("Only bm25 is supported.", param_hint="--strategies")
    if overlap >= chunk_size:
        raise typer.BadParameter("Must be smaller than --chunk-size.", param_hint="--overlap")
    config = BenchmarkConfig(top_k=top_k, chunk_size=chunk_size, overlap=overlap)
    with _handle_errors(), storage.workspace() as connection:
        documents = storage.load_documents(connection)
        if not documents:
            raise ValueError("No documents. Run 'retrieval-lab ingest DIRECTORY' first.")
        questions = read_questions(dataset, {document.id for document in documents})
        result = benchmark(documents, questions, config)
        storage.save_report(connection, result)
    _display(result, output_format)


@app.command()
def report(output_format: FormatOption = OutputFormat.terminal) -> None:
    """Display the most recent successful benchmark without rerunning it."""
    with _handle_errors(), storage.workspace() as connection:
        result = storage.load_report(connection)
        if result is None:
            raise ValueError("No report. Run 'retrieval-lab benchmark --dataset FILE' first.")
    _display(result, output_format)
