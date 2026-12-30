"""Read-only checks for running an experiment, without loading models or downloading data."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import typer
from sqlalchemy import Connection, create_engine, text
from sqlalchemy.exc import SQLAlchemyError

from retrieval_lab import beir, storage
from retrieval_lab.artifact_store import DEFAULT_EXPERIMENT, Selection
from retrieval_lab.artifacts import Artifact
from retrieval_lab.command import DATABASE_HINT, emit
from retrieval_lab.execution import expected_report
from retrieval_lab.experiments import Procedure, prepare_inputs, workload
from retrieval_lab.indexing import IndexProcedure
from retrieval_lab.ingestion import InvalidDataset
from retrieval_lab.models import Document
from retrieval_lab.rerank import RERANKER, RERANKER_REVISION
from retrieval_lab.vector import ENCODER, ENCODER_REVISION


@dataclass(frozen=True)
class Check:
    status: Literal["ok", "warning", "error", "download"]
    detail: str
    action: str | None = None


def _pgvector(connection: Connection) -> Check:
    row = connection.execute(
        text("""
        SELECT installed_version, default_version, current_setting('is_superuser') = 'on'
        FROM pg_available_extensions WHERE name = 'vector'
    """)
    ).first()
    if row and row[0]:
        return Check("ok", f"Installed {row[0]}")
    if row and row[2]:
        return Check("ok", f"Available {row[1]}, enabled on first use")
    return Check(
        "error",
        "Extension unavailable or requires an administrator.",
        "Use the Compose database or ask an administrator to install vector.",
    )


def _database(checks: dict[str, Check], *, vector: bool, workspace: bool) -> list[Document]:
    engine = None
    try:
        engine = create_engine(storage.database_url(), connect_args={"connect_timeout": 3})
        with engine.connect() as connection:
            connection.exec_driver_sql("SET TRANSACTION READ ONLY")
            version = connection.scalar(text("SHOW server_version"))
            checks["postgresql"] = Check("ok", f"PostgreSQL {version}")
            if vector:
                checks["pgvector"] = _pgvector(connection)
            if workspace and connection.scalar(text("SELECT to_regclass('lab_documents')")):
                return storage.load_documents(connection)
    except (SQLAlchemyError, ValueError):
        checks["postgresql"] = Check("error", "Cannot access PostgreSQL.", DATABASE_HINT)
        if vector:
            checks["pgvector"] = Check("warning", "Requires a working PostgreSQL connection.")
    finally:
        if engine is not None:
            engine.dispose()
    return []


def _model(repo: str, revision: str, *, required: bool) -> Check:
    from huggingface_hub import constants, try_to_load_from_cache

    files = ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"]
    if repo == ENCODER:
        files += ["modules.json", "1_Pooling/config.json"]
    missing = [
        name
        for name in files
        if not isinstance(try_to_load_from_cache(repo, name, revision=revision), str)
    ]
    detail = f"{repo}@{revision}"
    if not missing:
        return Check("ok", detail)
    offline = constants.HF_HUB_OFFLINE
    return Check(
        ("error" if offline else "download") if required else "warning",
        f"{detail} missing {', '.join(missing)}",
        ("Disable HF_HUB_OFFLINE or populate the Hugging Face cache. " if offline else "")
        + "The first online run downloads this revision.",
    )


def _dataset(name: str, *, required: bool) -> tuple[Check, Path | None]:
    try:
        path = beir.cached(name)
    except (ValueError, OSError) as exc:
        return Check("error" if required else "warning", str(exc)), None
    if path:
        return Check("ok", f"Verified {path}"), path
    return Check(
        "download" if required else "warning",
        f"{name} needs an online download.",
        f"retrieval-lab datasets download {name}",
    ), None


@dataclass(frozen=True, kw_only=True)
class InputCheck(Check):
    documents: int
    queries: int
    workload: dict[str, int]
    manifest: dict[str, object]


@dataclass(frozen=True, kw_only=True)
class FailedInputs(Check):
    validation: dict[str, object]


def _inputs(
    checks: dict[str, Check],
    spec: Procedure,
    root: Path,
    parent: Selection | None,
    documents: list[Document],
) -> None:
    try:
        archive = None
        if source := beir.resolve(spec.dataset):
            name, _ = source
            checks[name], archive = _dataset(name, required=True)
            if not archive:
                return
        elif not spec.documents and checks["postgresql"].status == "error":
            return
        original = parent.artifact if parent and isinstance(parent.artifact, Artifact) else None
        expected = expected_report(spec, original, parent.number if parent else None)
        prepared = prepare_inputs(
            spec,
            root,
            expected,
            cached_archive=archive,
            workspace=documents,
            previous=original.metadata.manifest if original else None,
        )
        data = prepared.manifest
        plan = workload(spec, data.selected_count)
        checks["inputs"] = InputCheck(
            "ok",
            f"Documents {data.document_count:,} · queries {data.selected_count:,} · "
            f"{plan['timed_searches']:,} timed searches · "
            f"up to {plan['max_rerank_pairs']:,} rerank pairs",
            documents=data.document_count,
            queries=data.selected_count,
            workload=plan,
            manifest=data.model_dump(mode="json"),
        )
    except InvalidDataset as exc:
        issue = exc.issues.errors[0]
        checks["inputs"] = FailedInputs(
            "error", str(exc), issue.action, validation=exc.issues.payload()
        )
    except (ValueError, OSError) as exc:
        checks["inputs"] = Check("error", str(exc))


def report_readiness(
    machine: bool,
    spec: Procedure | IndexProcedure | None = None,
    experiment: Path | None = None,
    parent: Selection | None = None,
) -> None:
    checks: dict[str, Check] = {}
    run = spec if isinstance(spec, Procedure) else None
    vector = run is None or any(s != "bm25" for s in run.strategies)
    workspace = run is not None and not run.documents and not beir.resolve(run.dataset)
    documents = _database(checks, vector=vector, workspace=workspace)
    if spec is None:
        for name in beir.datasets():
            checks[name], _ = _dataset(name, required=False)
    if run:
        _inputs(checks, run, experiment or DEFAULT_EXPERIMENT, parent, documents)
    if spec is None or (run and vector):
        checks["embedding"] = _model(ENCODER, ENCODER_REVISION, required=run is not None)
    if spec is None or (run and "rerank" in run.strategies):
        checks["reranker"] = _model(RERANKER, RERANKER_REVISION, required=run is not None)

    ready = all(check.status != "error" for check in checks.values())
    if machine:
        emit({"ready": ready, "checks": {k: asdict(v) for k, v in checks.items()}}, True)
    else:
        for key, check in checks.items():
            typer.echo(f"{check.status:8} {key}  {check.detail}")
            if check.action:
                typer.echo(f"         {check.action}")
    if not ready:
        raise typer.Exit(1)


def doctor(json: bool = False) -> None:
    """Check PostgreSQL, pgvector, dataset archives and pinned model caches without downloads."""
    report_readiness(json)
