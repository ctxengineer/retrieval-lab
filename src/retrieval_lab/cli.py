"""Command-line entry points for the Retrieval Lab workspace."""

from collections.abc import Generator
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal

import typer
from pydantic import TypeAdapter
from sqlalchemy.exc import SQLAlchemyError

from retrieval_lab import beir, reporting, sdk, storage
from retrieval_lab.experiments import Experiment, init_experiment, load_experiment, run_experiment
from retrieval_lab.exports import ExportFormat, Result, check_html
from retrieval_lab.ingestion import read_documents
from retrieval_lab.models import (
    Chunking,
    Comparison,
    QueryResult,
    RunInfo,
    RunSummary,
    Strategy,
)
from retrieval_lab.regression import DEFAULT_THRESHOLDS
from retrieval_lab.statistics import Difference, compare

app = typer.Typer(
    help="Benchmark document retrieval against labeled questions.", no_args_is_help=True
)


datasets = typer.Typer(help="Cache public evaluation datasets.")
app.add_typer(datasets, name="datasets")


@datasets.command()
def download(name: beir.Collection) -> None:
    """Download the checksum-verified BEIR archive."""
    with _handle_errors():
        typer.echo(beir.download(name))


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


ReportFormat = Annotated[
    Literal["terminal", ExportFormat], typer.Option("--format", help="Report output format.")
]
OutputPath = Annotated[
    Path | None, typer.Option("--output", "-o", dir_okay=False, help="Write the export to a file.")
]
Title = Annotated[str | None, typer.Option(help="Title for HTML and Markdown reports.")]


@app.command()
def ingest(
    directory: Annotated[Path, typer.Argument(exists=True, file_okay=False, readable=True)],
) -> None:
    """Replace the active collection, keeping prior reports in history."""
    with _handle_errors():
        documents = read_documents(directory)
        with storage.workspace() as connection:
            storage.replace_documents(connection, documents)
    typer.echo(f"Ingested {len(documents)} documents.")


@app.command()
def init(directory: Path) -> None:
    """Create a new experiment with sample documents and labeled questions."""
    with _handle_errors():
        init_experiment(directory)
    typer.echo(f"Created {directory / 'config.yaml'}")


@app.command("benchmark")
def run_benchmark(
    ctx: typer.Context,
    directory: Annotated[
        Path | None,
        typer.Argument(exists=True, file_okay=False, help="Experiment containing config.yaml."),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            dir_okay=False,
            help="YAML experiment or sweep. Use instead of benchmark flags.",
        ),
    ] = None,
    dataset: Annotated[
        str | None,
        typer.Option(
            help="JSONL path, scifact or nfcorpus. Append :train to use training queries."
        ),
    ] = None,
    query_limit: Annotated[
        int | None, typer.Option(min=1, help="Use a reproducible sample of this many queries.")
    ] = None,
    name: Annotated[str, typer.Option(help="Name used in history and comparisons.")] = "benchmark",
    chunking: Annotated[
        Chunking, typer.Option(help="Word windows, recursive boundaries or sections.")
    ] = "fixed",
    hourly_usd: Annotated[
        float | None, typer.Option(min=0, help="Estimated compute price per wall-clock hour.")
    ] = None,
    embedding_usd_per_million: Annotated[
        float | None, typer.Option(min=0, help="Estimated price per million embedding tokens.")
    ] = None,
    strategies: Annotated[
        str, typer.Option(help="Comma-separated strategies: bm25,vector,hybrid,rerank.")
    ] = "bm25",
    top_k: Annotated[int, typer.Option(min=1, help="Document cutoff for all metrics.")] = 5,
    candidate_count: Annotated[
        int, typer.Option(min=1, help="Hits per source for hybrid fusion.")
    ] = 50,
    rerank_count: Annotated[int, typer.Option(min=1, help="Fused documents to rescore.")] = 30,
    bm25_k1: Annotated[float, typer.Option(help="BM25 term frequency saturation.")] = 1.5,
    bm25_b: Annotated[float, typer.Option(help="BM25 length normalization.")] = 0.75,
    rrf_k: Annotated[int, typer.Option(min=0, help="Reciprocal rank fusion constant.")] = 60,
    chunk_size: Annotated[int, typer.Option(min=1, help="Maximum words per chunk.")] = 256,
    overlap: Annotated[int, typer.Option(min=0, help="Words shared by adjacent chunks.")] = 0,
    output_format: ReportFormat = "terminal",
    output: OutputPath = None,
    title: Title = None,
) -> None:
    """Compare retrieval strategies on the same documents and labeled questions."""
    try:
        if directory is not None:
            if config is not None:
                raise typer.BadParameter("Choose an experiment directory or --config.")
            config = directory / "config.yaml"
        if config:
            for key in ctx.params:
                source = ctx.get_parameter_source(key)
                if (
                    key not in {"directory", "config", "output_format", "output", "title"}
                    and source
                    and source.name == "COMMANDLINE"
                ):
                    raise typer.BadParameter(
                        "Only --format, --output and --title can accompany an experiment."
                    )
            experiment = load_experiment(config)
        else:
            if not dataset:
                raise typer.BadParameter("Specify an experiment directory, --dataset or --config.")
            experiment = Experiment.model_validate(
                {
                    "name": name,
                    "dataset": dataset,
                    "query_limit": query_limit,
                    "strategies": [s.strip() for s in strategies.split(",")],
                    "top_k": top_k,
                    "chunking": chunking,
                    "chunk_size": chunk_size,
                    "overlap": overlap,
                    "candidate_count": candidate_count,
                    "rerank_count": rerank_count,
                    "rrf_k": rrf_k,
                    "bm25_k1": bm25_k1,
                    "bm25_b": bm25_b,
                    "hourly_usd": hourly_usd,
                    "embedding_usd_per_million": embedding_usd_per_million,
                }
            )
        dataset_path = Path(experiment.dataset) if not beir.resolve(experiment.dataset) else None
        _check_output(output_format, output, config, dataset_path)
        configs = experiment.configurations()
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    with _handle_errors():
        results = run_experiment(experiment, configs)
        _display_runs(results, output_format, output, title)


def _check_output(output_format: str, output: Path | None, *sources: Path | None) -> None:
    if output is None:
        return
    if output_format == "terminal":
        raise typer.BadParameter("Choose --format html, markdown, csv or json with --output.")
    if output.exists() and any(p and p.is_file() and output.samefile(p) for p in sources):
        raise typer.BadParameter("Use a different output path to preserve the input file.")


def _display_runs(
    results: list[Result],
    output_format: ReportFormat,
    output: Path | None,
    title: str | None,
) -> None:
    if output_format != "terminal":
        content = sdk.export(results, output_format, title=title)
        if output:
            output.write_text(content, encoding="utf-8", newline="")
            typer.echo(f"Saved {output}")
        else:
            typer.echo(content, nl=not content.endswith("\n"))
    elif len(results) > 1:
        reporting.show_sweep(results)
    else:
        result = results[0]
        reports = result.reports if isinstance(result, Comparison) else [result]
        reporting.show_reports(reports, result.run)


RunOption = Annotated[
    str | None,
    typer.Option("--run", help="Run ID, latest run with that name, JSON file, or sweep.json#NAME."),
]


def _read_runs(run: str | None) -> list[Result]:
    if run:
        path, _, selector = run.partition("#")
        if Path(path).is_file():
            results = sdk.load(path)
            if not selector:
                return results
            for result in results:
                if result.run and selector in {result.run.id, result.run.name}:
                    return [result]
            raise ValueError(f"Unknown run {selector} in {path}")
    with storage.workspace() as connection:
        saved = storage.load_report(connection, run)
    if saved is None:
        if run:
            raise ValueError(f"Unknown run: {run}")
        raise ValueError("No report. Run 'retrieval-lab benchmark --dataset FILE' first.")
    return [saved]


def _read_report(run: str | None) -> Result:
    results = _read_runs(run)
    if len(results) != 1:
        raise ValueError(f"Select a run with {run}#NAME or {run}#ID")
    return results[0]


@app.command()
def history(
    limit: Annotated[int, typer.Option(min=1)] = 20,
    output_format: FormatOption = OutputFormat.terminal,
) -> None:
    """List recent runs, including those from previous collections."""
    with _handle_errors(), storage.workspace() as connection:
        runs = storage.history(connection, limit)
    if output_format == OutputFormat.json:
        typer.echo(
            TypeAdapter(list[RunInfo | RunSummary]).dump_json(runs, indent=2, exclude_none=True)
        )
    else:
        reporting.show_history(runs)


@app.command("compare")
def compare_runs(
    baseline: str,
    candidate: str,
    baseline_strategy: Annotated[Strategy | None, typer.Option()] = None,
    candidate_strategy: Annotated[Strategy | None, typer.Option()] = None,
    output_format: FormatOption = OutputFormat.terminal,
) -> None:
    """Show candidate minus baseline, with paired 95% bootstrap intervals."""
    with _handle_errors():
        before, after = _read_report(baseline), _read_report(candidate)
        differences = compare(before, after, baseline_strategy, candidate_strategy)
    if output_format == OutputFormat.json:
        typer.echo(
            TypeAdapter(list[Difference]).dump_json(differences, indent=2, exclude_none=True)
        )
    else:
        reporting.show_differences(differences, before.run, after.run)


DropOption = Annotated[
    float, typer.Option(min=0, max=1, help="Allowed absolute score drop (0.02 = 2 points).")
]


@app.command()
def check(
    baseline: Annotated[str, typer.Option(help="Reference JSON file or saved run ID/name.")],
    candidate: Annotated[str, typer.Option(help="Candidate JSON file or saved run ID/name.")],
    max_recall_drop: DropOption = DEFAULT_THRESHOLDS.max_recall_drop,
    max_mrr_drop: DropOption = DEFAULT_THRESHOLDS.max_mrr_drop,
    max_ndcg_drop: DropOption = DEFAULT_THRESHOLDS.max_ndcg_drop,
    max_p95_increase_pct: Annotated[
        float | None,
        typer.Option(min=0, help="Allowed P95 increase in percent. Advisory if omitted."),
    ] = None,
    require_confidence: Annotated[
        bool, typer.Option(help="Fail quality only if the entire paired 95% CI exceeds the budget.")
    ] = False,
    output_format: Annotated[
        Literal["terminal", "json", "markdown"], typer.Option("--format")
    ] = "terminal",
    html: Annotated[
        Path | None, typer.Option(dir_okay=False, help="Write an interactive report.")
    ] = None,
) -> None:
    """Check all strategies against a baseline. Return a nonzero exit code on regression."""
    with _handle_errors():
        _check_output(
            "html", html, Path(baseline.partition("#")[0]), Path(candidate.partition("#")[0])
        )
        limits = sdk.Thresholds(
            max_recall_drop=max_recall_drop,
            max_mrr_drop=max_mrr_drop,
            max_ndcg_drop=max_ndcg_drop,
            max_p95_increase_pct=max_p95_increase_pct,
            require_confidence=require_confidence,
        )
        before, after = _read_report(baseline), _read_report(candidate)
        result = sdk.check(before, after, limits)
        if html:
            html.write_text(check_html(before, after, result), encoding="utf-8")
    if output_format == "json":
        typer.echo(result.model_dump_json(indent=2))
    elif output_format == "markdown":
        typer.echo(reporting.check_markdown(result), nl=False)
    else:
        reporting.show_check(result)
    if not result.passed:
        raise typer.Exit(1)


@app.command()
def report(
    output_format: ReportFormat = "terminal",
    run: RunOption = None,
    output: OutputPath = None,
    title: Title = None,
) -> None:
    """Display or export a saved benchmark without rerunning it."""
    _check_output(output_format, output, Path(run.partition("#")[0]) if run else None)
    with _handle_errors():
        _display_runs(_read_runs(run), output_format, output, title)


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
