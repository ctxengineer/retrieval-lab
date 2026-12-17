"""Command-line entry points for the Retrieval Lab workspace."""

from collections.abc import Generator
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal, cast, get_args

import typer
from rich.console import Console
from rich.table import Table
from sqlalchemy.exc import SQLAlchemyError

from retrieval_lab import scifact, storage
from retrieval_lab.evaluation import benchmark
from retrieval_lab.ingestion import read_documents, read_questions
from retrieval_lab.models import BenchmarkConfig, Comparison, Report, Strategy

app = typer.Typer(
    help="Benchmark document retrieval against labeled questions.", no_args_is_help=True
)


datasets = typer.Typer(help="Cache public evaluation datasets.")
app.add_typer(datasets, name="datasets")


@datasets.command()
def download(name: Literal["scifact"]) -> None:
    """Download the checksum-verified BEIR SciFact archive."""
    with _handle_errors():
        typer.echo(scifact.download())


class OutputFormat(StrEnum):
    terminal = "terminal"
    json = "json"


FormatOption = Annotated[OutputFormat, typer.Option("--format", help="Report output format.")]


@contextmanager
def _handle_errors() -> Generator[None]:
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


def _display(result: Report | Comparison, output_format: OutputFormat) -> None:
    if output_format == OutputFormat.json:
        typer.echo(result.model_dump_json(indent=2, exclude_none=True))
        return
    reports = result.reports if isinstance(result, Comparison) else [result]
    first = reports[0]
    k = first.config.top_k
    table = Table(
        "Strategy",
        f"Recall@{k}",
        f"MRR@{k}",
        f"NDCG@{k}",
        "Index ms",
        "P50 ms",
        "P95 ms",
        title=(
            f"{first.document_count} documents · {first.chunk_count} chunks · "
            f"{len(first.queries)} queries"
        ),
    )
    console = Console()
    for report in reports:
        metrics = report.metrics
        timing = report.performance
        table.add_row(
            report.strategy.upper(),
            f"{metrics.recall:.4f}",
            f"{metrics.mrr:.4f}",
            f"{metrics.ndcg:.4f}",
            f"{timing.index_ms:.2f}" if timing else "—",
            f"{timing.p50_ms:.2f}" if timing else "—",
            f"{timing.p95_ms:.2f}" if timing else "—",
        )
    console.print(table)
    for report in reports:
        if report.performance and (stats := report.performance.embeddings):
            console.print(
                f"{stats.model} ({stats.device}) loaded in {stats.load_ms:.0f} ms\n"
                f"Unique chunk embeddings: {stats.encoded} new, {stats.cached} cached"
            )


@app.command()
def ingest(
    directory: Annotated[Path, typer.Argument(exists=True, file_okay=False, readable=True)],
) -> None:
    """Replace the collection and clear the last report using Markdown, HTML and PDF files."""
    with _handle_errors():
        documents = read_documents(directory)
        with storage.workspace() as connection:
            storage.replace_documents(connection, documents)
    typer.echo(f"Ingested {len(documents)} documents.")


@app.command("benchmark")
def run_benchmark(
    dataset: Annotated[
        str, typer.Option(help="Path to labeled JSONL or scifact for the BEIR test set.")
    ],
    strategies: Annotated[
        str, typer.Option(help="Comma-separated strategies: bm25,vector.")
    ] = "bm25",
    top_k: Annotated[int, typer.Option(min=1, help="Document cutoff for all metrics.")] = 5,
    chunk_size: Annotated[int, typer.Option(min=1, help="Maximum words per chunk.")] = 256,
    overlap: Annotated[int, typer.Option(min=0, help="Words shared by adjacent chunks.")] = 0,
    output_format: FormatOption = OutputFormat.terminal,
) -> None:
    """Compare retrieval strategies on the same documents and labeled questions."""
    names = [name.strip() for name in strategies.split(",")]
    if len(set(names)) != len(names) or not set(names).issubset(get_args(Strategy)):
        raise typer.BadParameter("Use bm25, vector or bm25,vector.", param_hint="--strategies")
    if overlap >= chunk_size:
        raise typer.BadParameter("Must be smaller than --chunk-size.", param_hint="--overlap")
    config = BenchmarkConfig(top_k=top_k, chunk_size=chunk_size, overlap=overlap)
    with _handle_errors(), storage.workspace() as connection:
        if dataset == "scifact":
            documents, questions = scifact.load()
        else:
            documents = storage.load_documents(connection)
            if not documents:
                raise ValueError("No documents. Run 'retrieval-lab ingest DIRECTORY' first.")
            questions = read_questions(Path(dataset), {document.id for document in documents})
        result = benchmark(connection, documents, questions, config, cast(list[Strategy], names))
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
