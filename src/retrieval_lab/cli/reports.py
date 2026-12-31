"""Export saved reports and support the original benchmark command."""

import os
from pathlib import Path
from typing import Annotated, Literal

import typer

from retrieval_lab import artifact_store, beir, reporting, sdk
from retrieval_lab.artifacts import reports
from retrieval_lab.cli import procedures
from retrieval_lab.cli.common import RunOption, load_runs
from retrieval_lab.exports import ExportFormat, Result
from retrieval_lab.models import Comparison

ReportFormat = Annotated[
    Literal["terminal", ExportFormat], typer.Option("--format", help="Report output format.")
]
OutputPath = Annotated[
    Path | None, typer.Option("--output", "-o", dir_okay=False, help="Write the export to a file.")
]
Title = Annotated[str | None, typer.Option(help="Title for HTML and Markdown reports.")]


def run_benchmark(
    ctx: typer.Context,
    dataset: Annotated[
        str | None,
        typer.Option(
            help="JSONL path, scifact or nfcorpus. Append :train to use training queries."
        ),
    ] = None,
    query_limit: procedures.QueryLimitOption = None,
    name: procedures.NameOption = None,
    chunking: procedures.ChunkingOption = None,
    hourly_usd: procedures.HourlyUsdOption = None,
    embedding_usd_per_million: procedures.EmbeddingUsdOption = None,
    strategies: procedures.StrategiesOption = None,
    top_k: procedures.TopKOption = None,
    candidate_count: procedures.CandidateCountOption = None,
    rerank_count: procedures.RerankCountOption = None,
    bm25_k1: procedures.Bm25K1Option = None,
    bm25_b: procedures.Bm25BOption = None,
    rrf_k: procedures.RrfKOption = None,
    chunk_size: procedures.ChunkSizeOption = None,
    overlap: procedures.OverlapOption = None,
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
        options = procedures.supplied_options(ctx, strategies)
        experiment = sdk.Procedure.model_validate({"dataset": dataset, **options})
        check_output(output_format, output, source)
        experiment.configurations()
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    artifact = sdk.execute(experiment, root)
    display_runs([(artifact.ref, artifact.result.runs)], output_format, output, title)


def check_output(output_format: str, output: Path | None, *sources: Path | None) -> None:
    if output is None:
        return
    if output_format == "terminal":
        raise typer.BadParameter("Choose --format html, markdown, csv or json with --output.")
    if (
        output.exists()
        and output.resolve().suffix == ".json"
        and artifact_store.has_artifact_header(output.read_bytes())
    ):
        raise typer.BadParameter("Cannot overwrite an experiment artifact")
    if output.exists() and any(p and p.is_file() and output.samefile(p) for p in sources):
        raise typer.BadParameter("Use a different output path to preserve the input file.")


def display_runs(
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
    check_output(output_format, output, *(Path(s.partition("#")[0]) for s in sources))
    groups = [load_runs(source, experiment) for source in sources] or [load_runs(None)]
    if len(sources) > 1 and output_format == "html":
        rows = [r for _, group in groups for item in group for r in reports(item)]
        if len({(r.dataset_sha256, r.corpus_sha256, r.config.top_k) for r in rows}) != 1:
            raise ValueError("HTML comparisons require matching corpora, queries and top_k")
    display_runs(groups, output_format, output, title)
