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
    inspection,
    parameters,
    reporting,
    sdk,
    storage,
    study,
)
from retrieval_lab.artifacts import load_with_ref, reports
from retrieval_lab.command import CommandGroup, emit
from retrieval_lab.experiments import Experiment, init_experiment
from retrieval_lab.exports import ExportFormat, Result, check_html
from retrieval_lab.ingestion import DocumentRecord, default_documents, read_documents, read_inputs
from retrieval_lab.iteration import diff_procedures
from retrieval_lab.manifest import DatasetManifest, Provenance, manifest
from retrieval_lab.models import (
    Chunking,
    Comparison,
    QueryResult,
    Question,
    Strategy,
)
from retrieval_lab.observations import (
    observe,
    query_change,
    scoped_summary,
    show_snapshot,
    snapshot,
    summary,
)
from retrieval_lab.pagination import AllRows, Count, Limit, Offset, paginate
from retrieval_lab.readiness import doctor
from retrieval_lab.regression import DEFAULT_THRESHOLDS
from retrieval_lab.run_cli import index, run
from retrieval_lab.statistics import compare

app = typer.Typer(
    cls=CommandGroup,
    rich_markup_mode=None,
    help="Start with init DIRECTORY, validate DIRECTORY, then run DIRECTORY. "
    "Local runs read documents directly. Only ingest replaces the workspace collection. "
    "Explore snapshot @ID, compare @ID --strategies bm25,vector or compare @ID#1 @ID#2.",
    no_args_is_help=True,
)


study.app.command("diagnose")(diagnostics.diagnose)
study.app.command("evidence")(evidence.evaluate)
app.add_typer(study.app, name="study", help="Reproduce the published two-collection study.")
app.command()(run)
app.command()(index)
app.command()(doctor)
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
    directory: Annotated[Path, typer.Argument(exists=True, readable=True)],
) -> None:
    """Replace workspace documents from a directory or JSONL. Optional for local runs."""
    documents = read_documents(directory)
    with storage.workspace() as connection:
        storage.replace_documents(connection, documents)
    typer.echo(f"Ingested {len(documents)} documents.")


@app.command()
def init(
    directory: Path,
    jsonl: Annotated[
        bool, typer.Option("--jsonl", help="Create a literal-text documents.jsonl corpus.")
    ] = False,
) -> None:
    """Create a runnable example in a new or empty directory."""
    init_experiment(directory, jsonl=jsonl)
    typer.echo(f"Created {directory}. Run retrieval-lab run {directory}")


@app.command()
def validate(
    target: Path,
    documents: Annotated[
        Path | None, typer.Option(help="JSONL corpus or document directory.")
    ] = None,
    limit: Annotated[int, typer.Option(min=1, help="Maximum issues to display.")] = 10,
    json: bool = False,
) -> None:
    """Check a local experiment directory or questions.jsonl without PostgreSQL or models."""
    root = target if target.is_dir() else target.parent
    questions = root / "questions.jsonl" if target.is_dir() else target
    corpus = documents or root / default_documents(root)
    inputs = read_inputs(questions, corpus, limit=limit)
    issues = inputs.issues
    data = None
    if not issues.total:
        data = manifest(
            root,
            os.path.relpath(questions, root),
            os.path.relpath(corpus, root),
            inputs.documents,
            inputs.questions,
            available=len(inputs.questions),
        )
    if json:
        emit(
            dict(
                issues.payload(),
                valid=not issues.total,
                manifest=data.model_dump(mode="json") if data else None,
                documents=len(inputs.documents),
                queries=len(inputs.questions),
            ),
            True,
        )
    else:
        typer.echo(
            f"{len(inputs.documents)} documents, {len(inputs.questions)} queries, "
            f"{issues.total} errors"
        )
        for error in issues.errors:
            typer.echo(str(error))
    if issues.total:
        raise typer.Exit(1)


@app.command("benchmark", hidden=True)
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
    _display_runs([(artifact.ref, artifact.result.runs)], output_format, output, title)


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
    groups: list[tuple[str | None, list[Result]]],
    output_format: ReportFormat,
    output: Path | None,
    title: str | None,
) -> None:
    results = [row for _, group in groups for row in group]
    if output_format != "terminal":
        refs = [
            f"{ref}#{i}" if ref and len(group) > 1 else ref
            for ref, group in groups
            for i in range(1, len(group) + 1)
        ]
        content = sdk.export(results, output_format, title=title, refs=refs)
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


def _input(run: str | None, experiment: Path | None = None) -> tuple[str | None, list[Result]]:
    if run:
        path, sep, selector = run.partition("#")
        if path.startswith("@"):
            selected = artifact_store.resolve(run, experiment)
            return selected.ref, selected.runs(require_queries=True)
        if Path(path).is_file():
            ref, results = load_with_ref(Path(path))
            if not sep:
                return ref or path, results
            n = artifact_store.select_number(results, selector)
            return f"{ref or path}#{n}", [results[n - 1]]
    with storage.workspace() as connection:
        saved = storage.load_report(connection, run)
    if saved is None:
        if run:
            raise ValueError(f"Unknown run: {run}")
        raise ValueError("No report. Run 'retrieval-lab run DATASET' first.")
    return run, [saved]


def _single(run: str | None, experiment: Path | None = None) -> tuple[str | None, Result]:
    ref, results = _input(run, experiment)
    if len(results) != 1:
        raise ValueError(f"Select {run}#1 through {run}#{len(results)} or use #NAME")
    return ref, results[0]


@app.command()
def history(
    limit: Limit = None,
    offset: Offset = 0,
    all_rows: AllRows = False,
    count: Count = False,
    experiment: Path | None = None,
    procedure: str = "",
    json: bool = False,
    workspace: Annotated[
        bool,
        typer.Option(
            "--workspace", help="Read legacy PostgreSQL runs instead of offline artifacts."
        ),
    ] = False,
    output_format: FormatOption = OutputFormat.terminal,
) -> None:
    """List offline artifact references. Use --workspace for legacy PostgreSQL history."""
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
        page = paginate(items, limit, offset, all_rows, count, default=20)
        if json or output_format == OutputFormat.json:
            emit(page.payload(), True)
        else:
            typer.echo(page.caption())
            for item in page.items:
                typer.echo(f"{item['ref']}  {str(item['created_at'])[:19]:19}  {item['artifact']}")
        return
    if experiment or procedure:
        raise typer.BadParameter(
            "Workspace history cannot be filtered by artifact directory or procedure"
        )
    with storage.workspace() as connection:
        runs = storage.history(connection)
    workspace_page = paginate(runs, limit, offset, all_rows, count, default=20)
    if json or output_format == OutputFormat.json:
        emit(
            workspace_page.payload()
            | {
                "items": [
                    r.model_dump(mode="json", exclude_none=True) for r in workspace_page.items
                ]
            },
            True,
        )
    else:
        typer.echo(workspace_page.caption())
        reporting.show_history(workspace_page.items)


@app.command("compare")
def compare_runs(
    baseline: str,
    candidate: Annotated[str | None, typer.Argument()] = None,
    strategies: Annotated[
        str | None, typer.Option(help="Baseline,candidate strategy names in that order.")
    ] = None,
    experiment: Path | None = None,
    json: bool = False,
    baseline_strategy: Annotated[Strategy | None, typer.Option()] = None,
    candidate_strategy: Annotated[Strategy | None, typer.Option()] = None,
    losses: Annotated[
        bool, typer.Option("--losses", help="Queries losing their last relevant hit.")
    ] = False,
    gains: Annotated[
        bool, typer.Option("--gains", help="Queries gaining their first relevant hit.")
    ] = False,
    query: Annotated[
        str | None, typer.Option(help="Show both rankings for one question ID.")
    ] = None,
    snippets: Annotated[
        bool, typer.Option("--snippets", help="Include text with --query.")
    ] = False,
    documents: Annotated[Path | None, typer.Option(help="Original corpus for --snippets.")] = None,
    queries: Annotated[bool, typer.Option("--queries", help="List all paired queries.")] = False,
    improved: Annotated[bool, typer.Option("--improved", help="Queries with higher NDCG.")] = False,
    regressed: Annotated[
        bool, typer.Option("--regressed", help="Queries with lower NDCG.")
    ] = False,
    largest_gains: Annotated[
        int | None, typer.Option(min=1, help="Largest positive NDCG changes by query.")
    ] = None,
    largest_drops: Annotated[
        int | None, typer.Option(min=1, help="Largest negative NDCG changes by query.")
    ] = None,
    limit: Limit = None,
    offset: Offset = 0,
    all_rows: AllRows = False,
    count: Count = False,
    output_format: FormatOption = OutputFormat.terminal,
) -> None:
    """Show candidate minus baseline, with paired 95% bootstrap intervals.

    Compare strategies within one run with compare @ID --strategies bm25,vector.
    Compare configurations with compare @ID#1 @ID#2. Add --queries for paired
    scores or --query ID --snippets for rankings and document excerpts.
    """
    if strategies is not None:
        if baseline_strategy or candidate_strategy:
            raise typer.BadParameter("Use --strategies alone or the two separate strategy flags")
        baseline_strategy, candidate_strategy = TypeAdapter(
            tuple[Strategy, Strategy]
        ).validate_python([s.strip() for s in strategies.split(",")])
    if (snippets and query is None) or (documents and not snippets):
        raise typer.BadParameter("Use --query ID --snippets with an optional --documents path")
    filters = [
        losses,
        gains,
        query is not None,
        improved,
        regressed,
        queries,
        largest_drops is not None,
        largest_gains is not None,
    ]
    largest = largest_drops or largest_gains
    if sum(filters) > 1 or (largest and limit):
        raise typer.BadParameter("Use one query filter and omit --limit with --largest-*")
    left, before = _single(baseline, experiment)
    right, after = _single(candidate, experiment) if candidate else (left, before)
    if (left == right or (before.run and after.run and before.run.id == after.run.id)) and (
        not baseline_strategy or not candidate_strategy or baseline_strategy == candidate_strategy
    ):
        raise typer.BadParameter(
            f"Same run on both sides. Compare two different strategies with "
            f"compare {baseline} --strategies bm25,vector or supply another run."
        )
    if any(filters) or count or offset or limit or all_rows:
        changes = sdk.compare_queries(before, after, baseline_strategy, candidate_strategy)
        if losses:
            changes = [
                c for c in changes if c.before.metrics.recall > 0 and c.after.metrics.recall == 0
            ]
        elif gains:
            changes = [
                c for c in changes if c.before.metrics.recall == 0 and c.after.metrics.recall > 0
            ]
        elif query is not None:
            changes = [c for c in changes if c.before.question.id == query]
            if not changes:
                raise ValueError(f"Unknown query ID: {query}")
        elif largest_drops or regressed:
            changes = [c for c in changes if c.delta.ndcg < 0]
        elif largest_gains or improved:
            changes = [c for c in changes if c.delta.ndcg > 0]
        if largest:
            changes.sort(key=lambda c: abs(c.delta.ndcg), reverse=True)
        page = paginate(changes, largest or limit, offset, all_rows, count)
        docs = (
            inspection.lookup(artifact_store.resolve(baseline, experiment), documents)
            if snippets
            else None
        )
        items = [
            query_change(
                c,
                left,
                right,
                detail=query is not None,
                docs=docs,
                configs=(reports(before)[0].config, reports(after)[0].config),
            )
            for c in page.items
        ]
        emit(page.payload() | {"items": items}, json or output_format == OutputFormat.json)
        return
    differences = compare(before, after, baseline_strategy, candidate_strategy)
    if json or output_format == OutputFormat.json:
        emit(
            [
                d.model_dump(exclude={"baseline_run", "candidate_run"}, exclude_none=True)
                | {
                    "baseline": {"ref": left, "strategy": d.baseline},
                    "candidate": {"ref": right, "strategy": d.candidate},
                }
                for d in differences
            ],
            True,
        )
    else:
        reporting.show_differences(differences, left, right)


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
        typer.Option(min=0, help="Allowed P95 increase in percent."),
    ] = None,
    max_p95_ms: Annotated[
        float | None,
        typer.Option(min=0, help="Absolute ceiling on candidate P95, in milliseconds."),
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
        max_p95_ms=max_p95_ms,
        require_confidence=require_confidence,
    )
    left, before = _single(baseline, experiment)
    right, after = _single(candidate, experiment)
    result = sdk.check(before, after, limits)
    if html:
        html.write_text(check_html(before, after, result, refs=[left, right]), encoding="utf-8")
    if json or output_format == "json":
        emit(dict(result.model_dump(mode="json"), baseline_ref=left, candidate_ref=right), True)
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
    groups = [_input(source, experiment) for source in sources] or [_input(None)]
    if len(sources) > 1 and output_format == "html":
        rows = [r for _, group in groups for item in group for r in reports(item)]
        if len({(r.dataset_sha256, r.corpus_sha256, r.config.top_k) for r in rows}) != 1:
            raise ValueError("HTML comparisons require matching corpora, queries and top_k")
    _display_runs(groups, output_format, output, title)


@app.command("snapshot")
def snapshot_command(reference: str, experiment: Path | None = None, json: bool = False) -> None:
    """Show configuration references, sweep parameters and headline metrics."""
    selected = artifact_store.resolve(reference, experiment)
    if json:
        emit(snapshot(selected), True)
    else:
        show_snapshot(selected)


View = Literal[
    "document",
    "manifest",
    "summary",
    "metrics",
    "procedure",
    "environment",
    "timings",
    "result",
    "artifact",
]


@app.command()
def get(
    view: Annotated[View, typer.Argument()],
    reference: Annotated[str, typer.Argument()],
    document_id: Annotated[str | None, typer.Argument(help="Document ID for get document.")] = None,
    documents: Annotated[
        Path | None, typer.Option(help="Verify and read this original corpus.")
    ] = None,
    experiment: Path | None = None,
    json: bool = False,
) -> None:
    """Read an artifact offline. Use metrics for scores, intervals and hit counts.

    See timings for stages, manifest for input hashes, and document @ID DOC_ID for
    verified original text. Use summary for measurements and fingerprints together.
    """
    selected = artifact_store.resolve(reference, experiment)
    if view == "document":
        if document_id is None:
            raise typer.BadParameter("Use get document @ID DOCUMENT_ID")
        doc = inspection.lookup(selected, documents).get(document_id)
        if doc is None:
            raise ValueError(f"Unknown document ID {document_id!r}")
        emit(doc.model_dump(exclude={"section_starts"}), json)
        return
    if document_id is not None or documents:
        raise typer.BadParameter("Use document IDs and --documents with get document")
    emit(observe(view, selected), json)


@app.command("inspect")
def inspect_query(
    reference: Annotated[str | None, typer.Argument()] = None,
    query: Annotated[str | None, typer.Option(help="Question ID in the dataset.")] = None,
    run: RunOption = None,
    strategy: Strategy | None = None,
    snippets: Annotated[
        bool, typer.Option("--snippets", help="Show local hit and target text with --query.")
    ] = False,
    documents: Annotated[Path | None, typer.Option(help="Original corpus for --snippets.")] = None,
    misses: bool = False,
    slowest: Annotated[int | None, typer.Option(min=1)] = None,
    limit: Limit = None,
    offset: Offset = 0,
    all_rows: AllRows = False,
    count: Count = False,
    experiment: Path | None = None,
    json: bool = False,
    output_format: FormatOption = OutputFormat.terminal,
) -> None:
    """Inspect a query, including relevant-document stage ranks for new runs.

    Use --query ID --snippets for local text. Export per-query measurements with
    --all --json and join .items[].query to the external question ID.
    """
    if reference and run:
        raise typer.BadParameter("Choose a reference or --run")
    if slowest and limit:
        raise typer.BadParameter("Use --slowest N or --limit N")
    if query and (misses or slowest or limit or offset or all_rows or count):
        raise typer.BadParameter("Use --query alone or filter a list of queries")
    if documents and not snippets:
        raise typer.BadParameter("Use --documents with --snippets")
    if snippets and (not query or not (reference or run)):
        raise typer.BadParameter("Use inspect @ID --query QUERY --snippets")
    _, saved = _single(reference or run, experiment)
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
        page = paginate(pairs, slowest or limit, offset, all_rows, count)
        emit(
            page.payload()
            | {
                "items": [
                    {
                        "query": q.question.id,
                        "strategy": name,
                        "metrics": q.metrics.model_dump(),
                        "relevant_ranks": {
                            h.document_id: i
                            for i, h in enumerate(q.hits, 1)
                            if q.question.relevance.get(h.document_id, 0) > 0
                        },
                        "tags": q.question.tags,
                        "latency_ms": q.latency_ms,
                    }
                    for name, q in page.items
                ]
            },
            machine,
        )
        return
    matches: dict[Strategy, QueryResult] = {
        row.strategy: q for row in rows for q in row.queries if q.question.id == query
    }
    if not matches:
        raise ValueError(f"Unknown query ID: {query}")
    excerpts: dict[Strategy, dict[str, str]] = {}
    if snippets:
        docs = inspection.lookup(
            artifact_store.resolve(reference or run or "", experiment), documents
        )
        excerpts = {key: inspection.snippets(q, rows[0].config, docs) for key, q in matches.items()}
    if machine:
        data = {key: q.model_dump(mode="json", exclude_none=True) for key, q in matches.items()}
        for key, text in excerpts.items():
            data[key]["snippets"] = text
        emit(data, True)
        return
    reporting.show_query(matches)
    for key, text in excerpts.items():
        for doc_id, excerpt in text.items():
            typer.echo(f"{key} · {doc_id} · {excerpt}")


@app.command()
def verify(
    original: str,
    replay: str,
    experiment: Path | None = None,
    score_tolerance: Annotated[
        float, typer.Option(min=0, help="Maximum absolute hit score drift.")
    ] = 1e-6,
    metrics_only: Annotated[
        bool,
        typer.Option(
            "--metrics-only",
            help="Require input, setting and metric agreement. Allow ranking drift.",
        ),
    ] = False,
    limit: Annotated[int, typer.Option(min=1, help="Maximum changed query examples.")] = 10,
    json: bool = False,
) -> None:
    """Verify replay inputs, quality, rankings and scores offline. Timings are advisory."""
    result = sdk.verify(
        artifact_store.resolve(original, experiment),
        artifact_store.resolve(replay, experiment),
        limit=limit,
        metrics_only=metrics_only,
        score_tolerance=score_tolerance,
    )
    emit(result.model_dump(), json)
    if not result.passed:
        raise typer.Exit(1)


@app.command()
def diff(baseline: str, candidate: str, experiment: Path | None = None, json: bool = False) -> None:
    """Show only the procedure fields that changed."""
    before = artifact_store.resolve(baseline, experiment).procedure
    after = artifact_store.resolve(candidate, experiment).procedure
    emit(diff_procedures(before, after), json)


@app.command()
def lineage(reference: str, experiment: Path | None = None, json: bool = False) -> None:
    """Walk a run's ancestry back to its original procedure."""
    selection = artifact_store.resolve(reference, experiment)
    seen: set[str] = set()
    ancestry: list[dict[str, object]] = []
    while True:
        item = selection.artifact
        if item.id in seen:
            raise ValueError("Cycle in artifact lineage")
        seen.add(item.id)
        ancestry.append(scoped_summary(selection))
        if not item.parent_id:
            break
        ref = "@" + item.parent_id
        if isinstance(item, sdk.Artifact) and item.parent_configuration:
            ref += f"#{item.parent_configuration}"
        selection = artifact_store.resolve(ref, selection.path.parent.parent)
    emit(ancestry[::-1], json)


@app.command()
def summarize(
    references: Annotated[
        list[str] | None, typer.Argument(help="Specific trials or sweep rows.")
    ] = None,
    procedure: Annotated[str | None, typer.Option(help="Whole procedure ID or prefix.")] = None,
    configuration: Annotated[
        str | None, typer.Option(help="Configuration ID or prefix from snapshot --json.")
    ] = None,
    experiment: Path | None = None,
    json: bool = False,
) -> None:
    """Summarize compatible trials using the median and range of per-trial P95s.

    Use --configuration to group a sweep row with its standalone replays.
    To select compatible trials across a longer history, use summarize @ID#1 @REPLAY.
    """
    if sum(map(bool, (references, procedure, configuration))) != 1:
        raise typer.BadParameter("Choose explicit references, --procedure ID or --configuration ID")
    if references:
        selected = [artifact_store.resolve(ref, experiment) for ref in references]
        emit(sdk.summarize_configuration(selected), json)
        return
    if configuration:
        matches = [
            s
            for path, artifact in artifact_store.entries(experiment)
            if isinstance(artifact, sdk.Artifact)
            for s in artifact_store.Selection(path, artifact).configurations()
            if s.configuration_id.startswith(configuration)
        ]
        emit(sdk.summarize_configuration(matches), json)
        return
    trials = [
        a
        for _, a in artifact_store.entries(experiment)
        if procedure and a.procedure_id.startswith(procedure)
    ]
    if any(isinstance(a, sdk.IndexArtifact) for a in trials):
        raise ValueError("Trial summary requires retrieval measurements")
    emit(sdk.summarize([a for a in trials if isinstance(a, sdk.Artifact)]), json)


@app.command("list")
def discover(
    subject: Annotated[
        Literal["datasets", "strategies", "metrics", "experiments", "parameters"], typer.Argument()
    ],
    json: bool = False,
) -> None:
    """Discover available names. Use describe NAME for metrics, strategies and parameters."""
    options: dict[str, object] = {
        "datasets": beir.datasets(),
        "parameters": parameters.names(),
        "strategies": list(parameters.STRATEGIES),
        "metrics": list(parameters.METRICS),
        "experiments": [str(p) for p in artifact_store.experiments()],
    }
    emit(options[subject], json)


@app.command()
def describe(parameter: str, json: bool = False) -> None:
    """Explain a metric, strategy or parameter. Try describe hybrid or describe recall."""
    emit(parameters.describe(parameter), json)


@app.command()
def schema(
    subject: Annotated[
        Literal[
            "procedure", "result", "artifact", "document", "question", "manifest", "provenance"
        ],
        typer.Argument(),
    ],
    json: bool = False,
) -> None:
    """Print the version-matched JSON Schema for a public contract."""
    if subject == "manifest":
        data = DatasetManifest.model_json_schema()
    elif subject == "provenance":
        data = Provenance.model_json_schema()
    elif subject == "document":
        data = DocumentRecord.model_json_schema()
        data["examples"] = [{"id": "70402", "text": "Why is quicksort better than mergesort?"}]
    elif subject == "question":
        data = Question.model_json_schema()
        data["examples"] = [
            {"id": "q1", "query": "Quick sort vs merge sort", "relevance": {"70402": 1}}
        ]
    elif subject == "procedure":
        data = TypeAdapter(sdk.Procedure | sdk.IndexProcedure).json_schema()
    elif subject == "result":
        data = TypeAdapter(sdk.ArtifactResult | sdk.IndexResult).json_schema()
    else:
        data = TypeAdapter(sdk.AnyArtifact).json_schema()
    emit(data, json)
