"""Export saved reports and support the original benchmark command."""

import os
from pathlib import Path
from typing import Annotated, Literal

import typer

from retrieval_lab import artifact_store, beir, reporting, sdk
from retrieval_lab.artifacts import reports
from retrieval_lab.cli.common import RunOption, load_runs
from retrieval_lab.experiments import Experiment
from retrieval_lab.exports import ExportFormat, Result
from retrieval_lab.models import Chunking, Comparison

ReportFormat = Annotated[
    Literal["terminal", ExportFormat], typer.Option("--format", help="Report output format.")
]
OutputPath = Annotated[
    Path | None, typer.Option("--output", "-o", dir_okay=False, help="Write the export to a file.")
]
Title = Annotated[str | None, typer.Option(help="Title for HTML and Markdown reports.")]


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
