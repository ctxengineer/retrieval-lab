"""Compile CLI options or JSON stdin into the same typed procedure."""

import json
import os
import sys
from pathlib import Path
from typing import Annotated

import typer
from pydantic import TypeAdapter, ValidationError

from retrieval_lab import artifact_store, beir, sdk
from retrieval_lab.artifacts import reports
from retrieval_lab.command import emit, fail
from retrieval_lab.models import Chunking, ParameterRangeError
from retrieval_lab.observations import summary


def _grid(options: list[str]) -> dict[str, list[object]]:
    grid: dict[str, list[object]] = {}
    for option in options:
        key, _, values = option.partition("=")
        if not values or key in grid:
            raise typer.BadParameter("Use --sweep field=value,value once per field")
        grid[key] = [v.strip() if key == "chunking" else json.loads(v) for v in values.split(",")]
    return grid


def _options(
    ctx: typer.Context, sweep: list[str] | None, strategies: str | None
) -> dict[str, object]:
    fields = (set(sdk.Procedure.model_fields) | set(sdk.IndexProcedure.model_fields)) - {
        "command",
        "sweep",
        "dataset",
        "strategies",
    }
    options = {
        key: value for key, value in ctx.params.items() if key in fields and value is not None
    }
    if strategies is not None:
        options["strategies"] = [s.strip() for s in strategies.split(",")]
    if sweep:
        options["sweep"] = _grid(sweep)
    return options


def run(
    ctx: typer.Context,
    target: Annotated[
        str | None,
        typer.Argument(
            help="Dataset, directory or JSONL for run. Artifact path or @ID for replay."
        ),
    ] = None,
    procedure: Annotated[
        Path | None, typer.Option(help="Read JSON from a file or - for stdin.")
    ] = None,
    experiment: Annotated[
        Path | None, typer.Option(help="Experiment directory containing results/.")
    ] = None,
    documents: Annotated[
        str | None, typer.Option(help="Local Markdown document directory.")
    ] = None,
    name: str | None = None,
    strategies: Annotated[
        str | None, typer.Option(help="Comma-separated bm25,vector,hybrid,rerank.")
    ] = None,
    query_limit: int | None = None,
    top_k: int | None = None,
    chunking: Chunking | None = None,
    chunk_size: int | None = None,
    overlap: int | None = None,
    candidate_count: int | None = None,
    rerank_count: int | None = None,
    rrf_k: int | None = None,
    bm25_k1: float | None = None,
    bm25_b: float | None = None,
    bootstrap_samples: int | None = None,
    seed: int | None = None,
    hourly_usd: float | None = None,
    embedding_usd_per_million: float | None = None,
    sweep: Annotated[
        list[str] | None, typer.Option(help="Repeat --sweep field=value,value for a grid.")
    ] = None,
    rows: Annotated[int | None, typer.Option(help="Index replay only.")] = None,
    queries: Annotated[int | None, typer.Option(help="Index replay only.")] = None,
    clients: Annotated[int | None, typer.Option(help="Index replay only.")] = None,
    skip_hnsw: Annotated[bool | None, typer.Option(help="Index replay only.")] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print the validated procedure without executing.")
    ] = False,
    json_output: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Benchmark a dataset. Persist one artifact for the full parameter grid."""
    parent = None
    if ctx.info_name == "replay":
        if not target or procedure or documents:
            raise typer.BadParameter("Supply one artifact reference or file for replay")
        source, parent = artifact_store.resolve(target, experiment)
        experiment = source.parent.parent
    try:
        options = _options(ctx, sweep, strategies)
        if parent:
            if isinstance(parent, sdk.IndexArtifact):
                spec = sdk.IndexProcedure.model_validate(parent.procedure.model_dump() | options)
            else:
                spec = _override(parent.procedure, options)
        elif procedure is not None:
            if target or options:
                raise typer.BadParameter("Use either a complete --procedure or dataset and options")
            raw = sys.stdin.read() if str(procedure) == "-" else procedure.read_bytes()
            spec = TypeAdapter(sdk.Procedure | sdk.IndexProcedure).validate_json(raw)
        elif target:
            spec, experiment = _dataset(target, options, experiment, documents)
        else:
            raise typer.BadParameter("Supply a dataset or --procedure FILE")
        if isinstance(spec, sdk.Procedure):
            spec.configurations()
    except ValidationError:
        raise
    except ParameterRangeError as exc:
        fail(
            json_output,
            "INVALID_CONFIGURATION",
            str(exc),
            2,
            field=exc.field,
            value=exc.value,
            allowed_range=exc.bounds,
        )
    except ValueError as exc:
        fail(json_output, "INVALID_CONFIGURATION", str(exc), 2)
    _perform(spec, experiment, parent, dry_run, json_output)


def _override(original: sdk.Procedure, options: dict[str, object]) -> sdk.Procedure:
    # An explicit value fixes that dimension instead of silently losing to a sweep.
    if "sweep" not in options:
        options["sweep"] = {k: v for k, v in original.sweep.items() if k not in options}
    return sdk.Procedure.model_validate(original.model_dump() | options)


def _dataset(
    target: str, options: dict[str, object], experiment: Path | None, documents: str | None
) -> tuple[sdk.Procedure, Path]:
    root = experiment or artifact_store.DEFAULT_EXPERIMENT
    if beir.resolve(target):
        return sdk.Procedure.model_validate({"dataset": target, **options}), root
    if not Path(target).is_dir():
        if documents:
            options["documents"] = os.path.relpath(documents, root)
        return sdk.Procedure.model_validate(
            {"dataset": os.path.relpath(target, root), **options}
        ), root
    if experiment or documents:
        raise typer.BadParameter("Directory input already sets the experiment and documents")
    root = Path(target)
    baseline = root / "results" / "baseline.json"
    if baseline.is_file():
        record = sdk.load_artifact(baseline)
        if not isinstance(record, sdk.Artifact):
            raise ValueError("Expected a retrieval baseline")
        return _override(record.procedure, options), root
    defaults = {"dataset": "questions.jsonl", "documents": "documents", "name": root.resolve().name}
    return sdk.Procedure.model_validate(defaults | options), root


def _perform(
    spec: sdk.Procedure | sdk.IndexProcedure,
    experiment: Path | None,
    parent: sdk.AnyArtifact | None,
    dry_run: bool,
    machine: bool,
) -> None:
    if dry_run:
        emit(spec.model_dump(mode="json"), machine)
        return
    if isinstance(spec, sdk.IndexProcedure):
        if isinstance(parent, sdk.Artifact):
            raise ValueError("Index replay requires an index artifact")
        root = experiment or Path("experiments/vector-indexing")
        artifact = sdk.execute_index(spec, root, parent=parent)
    else:
        if isinstance(parent, sdk.IndexArtifact):
            raise ValueError("Retrieval replay requires a retrieval artifact")
        root = experiment or artifact_store.DEFAULT_EXPERIMENT
        artifact = sdk.execute(spec, root, parent=parent)
    path = root / "results" / f"{artifact.id}.json"
    response = summary(path, artifact)
    if parent and (
        parent.metadata.environment != artifact.metadata.environment
        or parent.metadata.threads != artifact.metadata.threads
    ):
        response["warnings"] = ["Execution environment differs from the parent"]
    if machine:
        emit(response, True)
    else:
        typer.echo(f"{artifact.ref}  {path}")
        if "warnings" in response:
            typer.echo("Execution environment differs from the parent", err=True)
        if isinstance(artifact, sdk.Artifact):
            for item in artifact.result.runs[:5]:
                label = item.run.name if item.run else spec.command
                for row in reports(item):
                    p95 = f"{row.performance.p95_ms:.2f} ms" if row.performance else "n/a"
                    typer.echo(
                        f"{label}  {row.strategy}  NDCG@{row.config.top_k} "
                        f"{row.metrics.ndcg:.4f}  P95 {p95}"
                    )
            if len(artifact.result.runs) > 5:
                typer.echo(f"All configurations: retrieval-lab get metrics {artifact.ref}")
        else:
            typer.echo(
                f"{artifact.procedure.rows} vectors · "
                f"{len(artifact.result.measurements)} measurements"
            )


def index(
    rows: int = 100_000,
    queries: int = 100,
    clients: int = 4,
    seed: int = 42,
    skip_hnsw: bool = False,
    experiment: Path | None = None,
    dry_run: bool = False,
    json: bool = False,
) -> None:
    """Benchmark exact, IVFFlat and HNSW search on synthetic vectors."""
    _perform(
        sdk.IndexProcedure(
            rows=rows, queries=queries, clients=clients, seed=seed, skip_hnsw=skip_hnsw
        ),
        experiment,
        None,
        dry_run,
        json,
    )
