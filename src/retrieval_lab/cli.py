"""Command-line entry points for the Retrieval Lab workspace."""

import os
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal

import typer
from pydantic import TypeAdapter

from retrieval_lab import (
    artifact_store,
    beir,
    diagnostics,
    evidence,
    reporting,
    sdk,
    storage,
    study,
)
from retrieval_lab.artifacts import retrieval_results
from retrieval_lab.command import CommandGroup, emit
from retrieval_lab.experiments import Experiment, init_experiment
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
from retrieval_lab.observations import observe, summary
from retrieval_lab.regression import DEFAULT_THRESHOLDS
from retrieval_lab.run_cli import index, run
from retrieval_lab.statistics import Difference, compare

app = typer.Typer(
    cls=CommandGroup,
    help="Benchmark document retrieval against labeled questions.",
    no_args_is_help=True,
)


study.app.command("diagnose")(diagnostics.diagnose)
study.app.command("evidence")(evidence.evaluate)
app.add_typer(study.app, name="study", help="Reproduce the published two-collection study.")
app.command()(run)
app.command()(index)
app.command("replay", help="Replay an artifact reference or path with validated overrides.")(run)

datasets = typer.Typer(help="Cache public evaluation datasets.")
app.add_typer(datasets, name="datasets")


@datasets.command()
def download(name: beir.Collection) -> None:
    """Download the checksum-verified BEIR archive."""
    typer.echo(beir.download(name))


class OutputFormat(StrEnum):
    terminal = "terminal"
    json = "json"


FormatOption = Annotated[OutputFormat, typer.Option("--format", help="Report output format.")]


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
    documents = read_documents(directory)
    with storage.workspace() as connection:
        storage.replace_documents(connection, documents)
    typer.echo(f"Ingested {len(documents)} documents.")


@app.command()
def init(directory: Path) -> None:
    """Create a new experiment with sample documents and labeled questions."""
    init_experiment(directory)
    typer.echo(f"Created {directory}. Run retrieval-lab run {directory}")


@app.command("benchmark")
def run_benchmark(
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
        if not dataset:
            raise typer.BadParameter("Specify --dataset or use retrieval-lab run DATASET")
        root = artifact_store.DEFAULT_EXPERIMENT
        source = None if beir.resolve(dataset) else Path(dataset)
        if source:
            dataset = os.path.relpath(source, root)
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
        _check_output(output_format, output, source)
        experiment.configurations()
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    artifact = sdk.execute(experiment, root)
    _display_runs(artifact.result.runs, output_format, output, title)


def _check_output(output_format: str, output: Path | None, *sources: Path | None) -> None:
    if output is None:
        return
    if output_format == "terminal":
        raise typer.BadParameter("Choose --format html, markdown, csv or json with --output.")
    if output.exists() and output.resolve().suffix == ".json":
        with output.open("rb") as stream:
            if b'"procedure_id"' in stream.read(1024):
                raise typer.BadParameter("Cannot overwrite an experiment artifact")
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


def _read_runs(run: str | None, experiment: Path | None = None) -> list[Result]:
    if run:
        path, _, selector = run.partition("#")
        if path.startswith("@") or Path(path).is_file():
            if path.startswith("@"):
                artifact = artifact_store.resolve(path, experiment)[1]
                results = retrieval_results(artifact)
            else:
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


def _read_report(run: str | None, experiment: Path | None = None) -> Result:
    results = _read_runs(run, experiment)
    if len(results) != 1:
        raise ValueError(f"Select a run with {run}#NAME or {run}#ID")
    return results[0]


@app.command()
def history(
    limit: Annotated[int, typer.Option(min=1)] = 20,
    experiment: Path | None = None,
    procedure: str = "",
    json: bool = False,
    workspace: bool = False,
    output_format: FormatOption = OutputFormat.terminal,
) -> None:
    """List local artifacts, or use --workspace for PostgreSQL history."""
    if not workspace:
        items = [
            dict(
                summary(path, a),
                created_at=a.metadata.created_at.isoformat() if a.metadata.created_at else "",
            )
            for path, a in artifact_store.entries(experiment)
            if a.procedure_id.startswith(procedure)
        ]
        items.sort(key=lambda item: str(item["created_at"]), reverse=True)
        if json or output_format == OutputFormat.json:
            emit(items[:limit], True)
        else:
            for item in items[:limit]:
                typer.echo(f"{item['ref']}  {str(item['created_at'])[:19]:19}  {item['artifact']}")
        return
    with storage.workspace() as connection:
        runs = storage.history(connection, limit)
    if json or output_format == OutputFormat.json:
        typer.echo(
            TypeAdapter(list[RunInfo | RunSummary]).dump_json(runs, indent=2, exclude_none=True)
        )
    else:
        reporting.show_history(runs)


@app.command("compare")
def compare_runs(
    baseline: str,
    candidate: str,
    experiment: Path | None = None,
    json: bool = False,
    baseline_strategy: Annotated[Strategy | None, typer.Option()] = None,
    candidate_strategy: Annotated[Strategy | None, typer.Option()] = None,
    output_format: FormatOption = OutputFormat.terminal,
) -> None:
    """Show candidate minus baseline, with paired 95% bootstrap intervals."""
    before, after = _read_report(baseline, experiment), _read_report(candidate, experiment)
    differences = compare(before, after, baseline_strategy, candidate_strategy)
    if json or output_format == OutputFormat.json:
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
    before_ref: Annotated[str | None, typer.Argument()] = None,
    after_ref: Annotated[str | None, typer.Argument()] = None,
    baseline: str | None = None,
    candidate: str | None = None,
    experiment: Path | None = None,
    json: bool = False,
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
    if (before_ref or after_ref) and (baseline or candidate):
        raise typer.BadParameter("Choose two positional references or --baseline and --candidate")
    baseline, candidate = before_ref or baseline, after_ref or candidate
    if not baseline or not candidate:
        raise typer.BadParameter("Supply a baseline and candidate")
    _check_output("html", html, Path(baseline.partition("#")[0]), Path(candidate.partition("#")[0]))
    limits = sdk.Thresholds(
        max_recall_drop=max_recall_drop,
        max_mrr_drop=max_mrr_drop,
        max_ndcg_drop=max_ndcg_drop,
        max_p95_increase_pct=max_p95_increase_pct,
        require_confidence=require_confidence,
    )
    before, after = _read_report(baseline, experiment), _read_report(candidate, experiment)
    result = sdk.check(before, after, limits)
    if html:
        html.write_text(check_html(before, after, result), encoding="utf-8")
    if json or output_format == "json":
        typer.echo(result.model_dump_json(indent=2))
    elif output_format == "markdown":
        typer.echo(reporting.check_markdown(result), nl=False)
    else:
        reporting.show_check(result)
    if not result.passed:
        raise typer.Exit(1)


@app.command()
def report(
    references: Annotated[list[str] | None, typer.Argument()] = None,
    experiment: Path | None = None,
    output_format: ReportFormat = "terminal",
    run: RunOption = None,
    output: OutputPath = None,
    title: Title = None,
) -> None:
    """Display or export a saved benchmark without rerunning it."""
    if references and run:
        raise typer.BadParameter("Choose positional references or --run")
    sources = references or ([run] if run else [])
    _check_output(output_format, output, *(Path(s.partition("#")[0]) for s in sources))
    results = (
        [r for source in sources for r in _read_runs(source, experiment)]
        if sources
        else _read_runs(None)
    )
    if len(sources) > 1 and output_format == "html":
        rows = [
            r
            for item in results
            for r in (item.reports if isinstance(item, Comparison) else [item])
        ]
        if len({(r.dataset_sha256, r.corpus_sha256, r.config.top_k) for r in rows}) != 1:
            raise ValueError("HTML comparisons require matching corpora, queries and top_k")
    _display_runs(results, output_format, output, title)


View = Literal["summary", "metrics", "procedure", "environment", "timings", "result", "artifact"]


@app.command()
def get(
    view: Annotated[View, typer.Argument()],
    reference: Annotated[str, typer.Argument()],
    experiment: Path | None = None,
    json: bool = False,
) -> None:
    """Read a scoped view of one artifact without starting PostgreSQL."""
    path, artifact = artifact_store.resolve(reference, experiment)
    emit(observe(view, path, artifact), json)


@app.command("inspect")
def inspect_query(
    reference: Annotated[str | None, typer.Argument()] = None,
    query: Annotated[str | None, typer.Option(help="Question ID in the dataset.")] = None,
    run: RunOption = None,
    strategy: Strategy | None = None,
    misses: bool = False,
    slowest: Annotated[int | None, typer.Option(min=1)] = None,
    limit: Annotated[int | None, typer.Option(min=1)] = None,
    experiment: Path | None = None,
    json: bool = False,
    output_format: FormatOption = OutputFormat.terminal,
) -> None:
    """Inspect a query in depth, or list a bounded selection of query measurements."""
    if reference and run:
        raise typer.BadParameter("Choose a reference or --run")
    if query and (misses or slowest or limit):
        raise typer.BadParameter("Use --query alone or filter a list of queries")
    saved = _read_report(reference or run, experiment)
    rows = saved.reports if isinstance(saved, Comparison) else [saved]
    rows = [row for row in rows if not strategy or row.strategy == strategy]
    if not rows:
        raise ValueError(f"No measurements for {strategy}")
    machine = json or output_format == OutputFormat.json
    if query is None:
        pairs = [
            (row.strategy, q)
            for row in rows
            for q in row.queries
            if (not misses or q.metrics.recall == 0) and (not slowest or q.latency_ms is not None)
        ]
        if slowest:
            pairs.sort(key=lambda pair: pair[1].latency_ms or 0, reverse=True)
            pairs = pairs[:slowest]
        emit(
            [
                {
                    "query": q.question.id,
                    "strategy": name,
                    "metrics": q.metrics.model_dump(),
                    "latency_ms": q.latency_ms,
                }
                for name, q in pairs[: limit or slowest or 10]
            ],
            machine,
        )
        return
    matches: dict[Strategy, QueryResult] = {
        row.strategy: q for row in rows for q in row.queries if q.question.id == query
    }
    if not matches:
        raise ValueError(f"Unknown query ID: {query}")
    if machine:
        emit(
            {key: q.model_dump(mode="json", exclude_none=True) for key, q in matches.items()}, True
        )
        return
    reporting.show_query(matches)


@app.command()
def diff(baseline: str, candidate: str, experiment: Path | None = None, json: bool = False) -> None:
    """Show only the procedure fields that changed."""
    before = artifact_store.resolve(baseline, experiment)[1]
    after = artifact_store.resolve(candidate, experiment)[1]
    emit(sdk.diff(before, after), json)


@app.command()
def lineage(reference: str, experiment: Path | None = None, json: bool = False) -> None:
    """Walk a run's ancestry back to its original procedure."""
    path, item = artifact_store.resolve(reference, experiment)
    seen: set[str] = set()
    ancestry: list[dict[str, object]] = []
    while True:
        if item.id in seen:
            raise ValueError("Cycle in artifact lineage")
        seen.add(item.id)
        ancestry.append(summary(path, item))
        if not item.parent_id:
            break
        path, item = artifact_store.resolve("@" + item.parent_id, path.parent.parent)
    emit(ancestry[::-1], json)


@app.command()
def summarize(
    procedure: Annotated[str, typer.Option(help="Procedure fingerprint or unique prefix.")],
    experiment: Path | None = None,
    json: bool = False,
) -> None:
    """Summarize compatible trials using the median and range of per-trial P95s."""
    trials = [
        a for _, a in artifact_store.entries(experiment) if a.procedure_id.startswith(procedure)
    ]
    if any(isinstance(a, sdk.IndexArtifact) for a in trials):
        raise ValueError("Trial summary requires retrieval measurements")
    emit(sdk.summarize([a for a in trials if isinstance(a, sdk.Artifact)]), json)


@app.command("list")
def discover(
    subject: Annotated[
        Literal["datasets", "strategies", "metrics", "experiments"], typer.Argument()
    ],
    json: bool = False,
) -> None:
    """Discover named datasets, strategies, metrics or local experiment directories."""
    from typing import get_args

    options: dict[str, object] = {
        "datasets": beir.datasets(),
        "strategies": get_args(Strategy),
        "metrics": ["recall", "mrr", "ndcg", "p50_ms", "p95_ms", "ann_recall", "qps"],
        "experiments": [str(p) for p in artifact_store.experiments()],
    }
    emit(options[subject], json)


@app.command()
def schema(
    subject: Annotated[Literal["procedure", "result", "artifact"], typer.Argument()],
    json: bool = False,
) -> None:
    """Print the version-matched JSON Schema for a public contract."""
    if subject == "procedure":
        data = TypeAdapter(sdk.Procedure | sdk.IndexProcedure).json_schema()
    elif subject == "result":
        data = TypeAdapter(sdk.ArtifactResult | sdk.IndexResult).json_schema()
    else:
        data = TypeAdapter(sdk.AnyArtifact).json_schema()
    emit(data, json)
