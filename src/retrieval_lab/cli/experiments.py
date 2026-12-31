"""Compile CLI options or JSON stdin into the same typed procedure."""

import json
import os
import sys
from collections.abc import Generator
from contextlib import contextmanager, redirect_stderr
from difflib import get_close_matches
from pathlib import Path
from time import monotonic
from typing import Annotated

import typer
from pydantic import ValidationError

from retrieval_lab import artifact_store, beir, sdk
from retrieval_lab.artifact_store import Selection
from retrieval_lab.cli import procedures
from retrieval_lab.command import emit, fail
from retrieval_lab.execution import resume_execution
from retrieval_lab.experiments import validate_sweep_key
from retrieval_lab.models import ParameterRangeError
from retrieval_lab.observations import scoped_summary, show_snapshot
from retrieval_lab.parameters import PARAMETERS
from retrieval_lab.progress import Progress, silent
from retrieval_lab.readiness import report_readiness

Preflight = Annotated[
    bool,
    typer.Option(
        "--preflight",
        help="Estimate work and check inputs, services and caches without running or downloading.",
    ),
]


def _terminal_progress() -> Progress:
    previous = ""
    last = 0.0

    def update(stage: str, completed: int, total: int) -> None:
        nonlocal previous, last
        now = monotonic()
        if stage != previous or completed == total or now - last >= 5 or stage == "configuration":
            count = f" {completed:,}/{total:,}" if total else ""
            typer.echo(f"{stage}{count}", err=True)
            previous, last = stage, now

    return update


@contextmanager
def _progress(*, machine: bool, quiet: bool) -> Generator[Progress]:
    if machine:
        # Model loaders also print progress. Restore stderr before the CLI emits an error.
        with open(os.devnull, "w", encoding="utf-8") as sink, redirect_stderr(sink):
            yield silent
    else:
        yield silent if quiet else _terminal_progress()


def _grid(options: list[str]) -> dict[str, list[object]]:
    grid: dict[str, list[object]] = {}
    for option in options:
        key, _, values = option.partition("=")
        key = key.strip().replace("-", "_")
        validate_sweep_key(key)
        if not values or key in grid:
            raise typer.BadParameter("Use --sweep field=value,value once per field")
        try:
            grid[key] = [
                v.strip() if key == "chunking" else json.loads(v) for v in values.split(",")
            ]
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Expected numeric values for {key}. Try --sweep {key}={PARAMETERS[key].example}"
            ) from exc
    return grid


def run(
    ctx: typer.Context,
    target: Annotated[
        str | None,
        typer.Argument(help="Dataset, directory or JSONL for run. Replay @ID, @ID#2 or a file."),
    ] = None,
    procedure: Annotated[
        Path | None, typer.Option(help="Read JSON from a file or - for stdin.")
    ] = None,
    experiment: Annotated[
        Path | None, typer.Option(help="Experiment directory containing results/.")
    ] = None,
    documents: Annotated[
        str | None, typer.Option(help="JSONL corpus or Markdown, HTML or PDF directory.")
    ] = None,
    name: procedures.NameOption = None,
    strategies: procedures.StrategiesOption = None,
    query_limit: procedures.QueryLimitOption = None,
    top_k: procedures.TopKOption = None,
    chunking: procedures.ChunkingOption = None,
    chunk_size: procedures.ChunkSizeOption = None,
    overlap: procedures.OverlapOption = None,
    candidate_count: procedures.CandidateCountOption = None,
    rerank_count: procedures.RerankCountOption = None,
    rrf_k: procedures.RrfKOption = None,
    bm25_k1: procedures.Bm25K1Option = None,
    bm25_b: procedures.Bm25BOption = None,
    bootstrap_samples: Annotated[
        int | None, typer.Option(help=PARAMETERS["bootstrap_samples"].description)
    ] = None,
    seed: Annotated[int | None, typer.Option(help=PARAMETERS["seed"].description)] = None,
    hourly_usd: procedures.HourlyUsdOption = None,
    embedding_usd_per_million: procedures.EmbeddingUsdOption = None,
    sweep: Annotated[
        list[str] | None,
        typer.Option(help="Repeat --sweep chunk-size=128,256 for a grid. See describe NAME."),
    ] = None,
    rows: Annotated[int | None, typer.Option(help="Index replay only.")] = None,
    queries: Annotated[int | None, typer.Option(help="Index replay only.")] = None,
    clients: Annotated[int | None, typer.Option(help="Index replay only.")] = None,
    skip_hnsw: Annotated[bool | None, typer.Option(help="Index replay only.")] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print the validated procedure without executing.")
    ] = False,
    preflight: Preflight = False,
    quiet: Annotated[
        bool, typer.Option("--quiet", help="Suppress Retrieval Lab progress on stderr.")
    ] = False,
    json_output: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Benchmark a dataset. Persist one artifact for the full parameter grid.

    Run a local directory directly with questions.jsonl and either documents.jsonl
    or documents/. Relevance keys match JSONL IDs or relative paths without extensions.
    Prefer documents.jsonl when both exist, or pass --documents PATH.
    Use validate DIRECTORY first. See schema document and schema question.
    Optional provenance.json records source hashes. See schema provenance.

    Try run scifact:train --sweep chunk-size=128,256 --dry-run.
    Use --preflight to see sample size, searches and rerank pairs. Use list
    parameters and describe NAME for defaults, constraints and examples.
    """
    parent = None
    if ctx.info_name == "replay":
        if not target or procedure or documents:
            raise typer.BadParameter("Supply one artifact reference or file for replay")
        parent = artifact_store.resolve(target, experiment)
        experiment = parent.path.parent.parent
    try:
        options = procedures.supplied_options(ctx, strategies)
        if sweep:
            options["sweep"] = _grid(sweep)
        if parent:
            original = parent.procedure
            if isinstance(original, sdk.IndexProcedure):
                spec = sdk.IndexProcedure.model_validate(original.model_dump() | options)
            else:
                spec = procedures.override(original, options)
        elif procedure is not None:
            if target or options:
                raise typer.BadParameter("Use either a complete --procedure or dataset and options")
            raw = sys.stdin.read() if str(procedure) == "-" else procedure.read_bytes()
            spec = procedures.PROCEDURE_INPUT.validate_json(raw)
        elif target:
            spec, experiment = _dataset(target, options, experiment, documents)
        else:
            raise typer.BadParameter("Supply a dataset or --procedure FILE")
        if isinstance(spec, sdk.Procedure):
            spec.configurations()
            _validate_dataset(spec.dataset, experiment or artifact_store.DEFAULT_EXPERIMENT)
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
    _perform(spec, experiment, parent, dry_run, preflight, json_output, quiet=quiet)


def _validate_dataset(dataset: str, root: Path) -> None:
    # A relative JSONL path may traverse a default experiment directory created on first run.
    path = root / dataset
    if beir.resolve(dataset) or path.resolve().is_file():
        return
    name, sep, split = path.name.partition(":")
    datasets = beir.datasets()
    matches = get_close_matches(name, datasets, n=1)
    hint = ""
    if matches:
        suffix = sep + split if split in datasets[matches[0]] else ""
        hint = f" Try {matches[0]}{suffix}."
    raise ValueError(
        f"Unknown dataset or missing JSONL file {os.path.normpath(path)!r}.{hint} "
        "See 'retrieval-lab list datasets'."
    )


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
    if experiment and experiment.resolve() != Path(target).resolve():
        raise typer.BadParameter("Directory input already sets the experiment directory")
    root = Path(target)
    return procedures.directory_procedure(root, options), root


def _perform(
    spec: sdk.Procedure | sdk.IndexProcedure,
    experiment: Path | None,
    selection: Selection | None,
    dry_run: bool,
    preflight: bool,
    machine: bool,
    *,
    quiet: bool = False,
) -> None:
    parent = selection.artifact if selection else None
    if preflight:
        if dry_run:
            raise typer.BadParameter("Use --dry-run or --preflight separately")
        report_readiness(machine, spec, experiment, selection)
        return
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
        with _progress(machine=machine, quiet=quiet) as progress:
            artifact = sdk.execute(
                spec,
                root,
                parent=parent,
                parent_configuration=selection.number if selection else None,
                progress=progress,
            )
    _show_result(root, artifact, machine, parent)


def _show_result(
    root: Path,
    artifact: sdk.AnyArtifact,
    machine: bool,
    parent: sdk.AnyArtifact | None = None,
) -> None:
    path = root / "results" / f"{artifact.id}.json"
    selection = Selection(path, artifact)
    response = scoped_summary(selection)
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
        show_snapshot(selection)


def index(
    rows: int = 100_000,
    queries: int = 100,
    clients: int = 4,
    seed: int = 42,
    skip_hnsw: bool = False,
    experiment: Path | None = None,
    dry_run: bool = False,
    preflight: Preflight = False,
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
        preflight,
        json,
    )


def pending(json: bool = False) -> None:
    """List retrieval executions with committed results awaiting publication."""
    rows = [
        {
            "id": item.id,
            "experiment": str(item.experiment),
            "name": item.procedure.name,
            "state": item.state,
            "completed": len(item.run_ids),
            "total": item.total,
        }
        for item in sdk.pending()
    ]
    if json:
        emit(rows, True)
    else:
        for row in rows:
            typer.echo(
                f"{row['id']}  {row['state']}  {row['completed']}/{row['total']}  "
                f"{row['name']}  {row['experiment']}"
            )


def resume(identifier: str, json: bool = False, quiet: bool = False) -> None:
    """Continue a pending execution by full ID, preserving completed configurations."""
    with _progress(machine=json, quiet=quiet) as progress:
        root, artifact = resume_execution(identifier, progress)
    _show_result(root, artifact, json)
