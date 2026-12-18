"""Command-line entry points for the Retrieval Lab workspace."""

from collections.abc import Generator
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal, cast, get_args

import typer
from pydantic import TypeAdapter
from sqlalchemy.exc import SQLAlchemyError

from retrieval_lab import reporting, scifact, storage
from retrieval_lab.evaluation import benchmark
from retrieval_lab.ingestion import read_documents, read_questions
from retrieval_lab.models import BenchmarkConfig, Comparison, QueryResult, Report, Strategy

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
    reporting.show_reports(reports)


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
        str, typer.Option(help="Comma-separated strategies: bm25,vector,hybrid,rerank.")
    ] = "bm25",
    top_k: Annotated[int, typer.Option(min=1, help="Document cutoff for all metrics.")] = 5,
    candidate_count: Annotated[
        int, typer.Option(min=1, help="Hits per source for hybrid fusion.")
    ] = 50,
    rerank_count: Annotated[int, typer.Option(min=1, help="Fused documents to rescore.")] = 30,
    rrf_k: Annotated[int, typer.Option(min=0, help="Reciprocal rank fusion constant.")] = 60,
    chunk_size: Annotated[int, typer.Option(min=1, help="Maximum words per chunk.")] = 256,
    overlap: Annotated[int, typer.Option(min=0, help="Words shared by adjacent chunks.")] = 0,
    output_format: FormatOption = OutputFormat.terminal,
) -> None:
    """Compare retrieval strategies on the same documents and labeled questions."""
    names = [name.strip() for name in strategies.split(",")]
    if len(set(names)) != len(names) or not set(names).issubset(get_args(Strategy)):
        raise typer.BadParameter(
            "Choose distinct strategies from bm25, vector, hybrid, rerank.",
            param_hint="--strategies",
        )
    if overlap >= chunk_size:
        raise typer.BadParameter("Must be smaller than --chunk-size.", param_hint="--overlap")
    if {"hybrid", "rerank"}.intersection(names) and candidate_count < top_k:
        raise typer.BadParameter("Must be at least --top-k.", param_hint="--candidate-count")
    if "rerank" in names and not top_k <= rerank_count <= candidate_count:
        raise typer.BadParameter(
            "Must be between --top-k and --candidate-count.", param_hint="--rerank-count"
        )
    config = BenchmarkConfig(
        top_k=top_k,
        chunk_size=chunk_size,
        overlap=overlap,
        candidate_count=candidate_count,
        rerank_count=rerank_count,
        rrf_k=rrf_k,
    )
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


RunOption = Annotated[
    Path | None,
    typer.Option(
        "--run",
        exists=True,
        dir_okay=False,
        readable=True,
        help="Saved JSON report. Defaults to the latest benchmark.",
    ),
]


def _read_report(run: Path | None) -> Report | Comparison:
    if run:
        return TypeAdapter(Report | Comparison).validate_json(run.read_bytes())
    with storage.workspace() as connection:
        result = storage.load_report(connection)
    if result is None:
        raise ValueError("No report. Run 'retrieval-lab benchmark --dataset FILE' first.")
    return result


@app.command()
def report(output_format: FormatOption = OutputFormat.terminal, run: RunOption = None) -> None:
    """Display a benchmark without rerunning it."""
    with _handle_errors():
        _display(_read_report(run), output_format)


@app.command("inspect")
def inspect_query(
    query: Annotated[str, typer.Option(help="Question ID in the dataset.")],
    run: RunOption = None,
    output_format: FormatOption = OutputFormat.terminal,
) -> None:
    """Compare retrieved documents and stage timings for one question."""
    with _handle_errors():
        saved = _read_report(run)
        reports = saved.reports if isinstance(saved, Comparison) else [saved]
        matches: dict[Strategy, QueryResult] = {
            report.strategy: item
            for report in reports
            for item in report.queries
            if item.question.id == query
        }
        if not matches:
            raise ValueError(f"Unknown query ID: {query}")
    if output_format == OutputFormat.json:
        typer.echo(
            TypeAdapter(dict[Strategy, QueryResult]).dump_json(matches, indent=2, exclude_none=True)
        )
        return

    reporting.show_query(matches)
