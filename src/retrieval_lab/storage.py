"""PostgreSQL collection and immutable benchmark history."""

import os
from collections.abc import Generator
from contextlib import contextmanager

from pydantic import TypeAdapter
from sqlalchemy import (
    JSON,
    URL,
    Boolean,
    Column,
    Connection,
    Identity,
    Integer,
    MetaData,
    Table,
    Text,
    create_engine,
    func,
    make_url,
    select,
    text,
)
from sqlalchemy.exc import ArgumentError
from sqlalchemy.schema import CreateTable

from retrieval_lab import retries
from retrieval_lab.errors import ArtifactError, ConfigurationError
from retrieval_lab.models import Comparison, Document, Report, RunInfo, RunSummary

DEFAULT_DATABASE_URL = (
    "postgresql+psycopg://retrieval_lab:retrieval_lab@127.0.0.1:55432/retrieval_lab"
)

metadata = MetaData()
documents = Table(
    "lab_documents",
    metadata,
    Column("id", Text, primary_key=True),
    Column("text", Text, nullable=False),
)
sections = Table(
    "lab_sections",
    metadata,
    Column("document_id", Text, primary_key=True),
    Column("starts", JSON, nullable=False),
)
reports = Table(
    "lab_reports",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=False),
    Column("payload", JSON, nullable=False),
)
# Keep history lookups independent of the potentially large per-query payloads.
# Existing databases reserve report 1 for their last pre-history benchmark.
runs = Table(
    "lab_runs",
    metadata,
    Column("report_id", Integer, Identity(start=2), primary_key=True),
    Column("run_id", Text, unique=True, nullable=False),
    Column("name", Text, nullable=False),
    Column("summary", JSON, nullable=False),
    Column("current", Boolean, nullable=False),
)


pending = Table(
    "lab_pending_executions",
    metadata,
    Column("id", Text, primary_key=True),
    Column("completed", Integer, nullable=False),
    Column("payload", JSON, nullable=False),
)


def _register_legacy_report(connection: Connection) -> None:
    missing = ~select(runs.c.report_id).where(runs.c.report_id == 1).exists()
    payload = connection.scalar(select(reports.c.payload).where(reports.c.id == 1, missing))
    if payload is None:
        return
    old = TypeAdapter(Report | Comparison).validate_python(payload)
    items = old.reports if isinstance(old, Comparison) else [old]
    header = RunSummary(
        id="legacy",
        name="legacy",
        created_at=items[0].created_at,
        strategies=[r.strategy for r in items],
        config=items[0].config,
    )
    connection.execute(
        runs.insert().values(
            report_id=1,
            run_id=header.id,
            name=header.name,
            summary=header.model_dump(mode="json"),
            current=True,
        )
    )


def database_url(variable: str = "RETRIEVAL_LAB_DATABASE_URL") -> URL:
    try:
        url = make_url(os.environ.get(variable, DEFAULT_DATABASE_URL))
    except (ArgumentError, ValueError) as exc:
        raise ConfigurationError(f"Invalid PostgreSQL URL in {variable}") from exc
    if url.drivername not in {"postgresql", "postgresql+psycopg"}:
        raise ConfigurationError(
            f"{variable} must be a PostgreSQL URL (postgresql:// or postgresql+psycopg://)"
        )
    if "connect_timeout" not in url.query and "PGCONNECT_TIMEOUT" not in os.environ:
        url = url.update_query_dict({"connect_timeout": "5"})
    return url.set(drivername="postgresql+psycopg")


@contextmanager
def session() -> Generator[Connection]:
    """Own a physical session so temporary tables cannot leak into another run."""
    engine = create_engine(database_url(), hide_parameters=True)
    try:
        with retries.connect(engine.connect) as connection:
            yield connection
    finally:
        engine.dispose()


@contextmanager
def workspace() -> Generator[Connection]:
    with session() as connection, connection.begin():
        for table in metadata.sorted_tables:
            connection.execute(CreateTable(table, if_not_exists=True))
        _register_legacy_report(connection)
        yield connection


def _archive_current(connection: Connection) -> None:
    # Serialize only the final publication of a new run, never the benchmark itself.
    connection.execute(text("LOCK TABLE lab_runs IN SHARE ROW EXCLUSIVE MODE"))
    connection.execute(runs.update().where(runs.c.current).values(current=False))


def replace_documents(connection: Connection, collection: list[Document]) -> None:
    _archive_current(connection)
    connection.execute(sections.delete())
    connection.execute(documents.delete())
    connection.execute(documents.insert(), [{"id": d.id, "text": d.text} for d in collection])
    offsets = [
        {"document_id": d.id, "starts": d.section_starts} for d in collection if d.section_starts
    ]
    if offsets:
        connection.execute(sections.insert(), offsets)


def load_documents(connection: Connection) -> list[Document]:
    rows = connection.execute(
        select(documents, sections.c.starts).outerjoin(
            sections, documents.c.id == sections.c.document_id
        )
    )
    return [Document(id=r.id, text=r.text, section_starts=r.starts or []) for r in rows]


def save_report(connection: Connection, report: Report | Comparison) -> None:
    info = report.run
    if info is None:
        raise ValueError("Cannot save a report without a run ID")
    _archive_current(connection)
    key = connection.scalar(
        runs.insert()
        .values(run_id=info.id, name=info.name, summary=info.model_dump(mode="json"), current=True)
        .returning(runs.c.report_id)
    )
    connection.execute(reports.insert().values(id=key, payload=report.model_dump(mode="json")))


def history_count(connection: Connection) -> int:
    return connection.scalar(select(func.count()).select_from(runs)) or 0


def history(
    connection: Connection, limit: int | None = None, offset: int = 0
) -> list[RunInfo | RunSummary]:
    rows = connection.scalars(
        select(runs.c.summary).order_by(runs.c.report_id.desc()).offset(offset).limit(limit)
    )
    adapter = TypeAdapter(RunInfo | RunSummary)
    return [adapter.validate_python(row) for row in rows]


def load_report(connection: Connection, run: str | None = None) -> Report | Comparison | None:
    statement = select(reports.c.payload).join(runs, reports.c.id == runs.c.report_id)
    if run is None:
        statement = statement.where(runs.c.current)
    else:
        by_id = runs.c.run_id == run
        statement = statement.where(by_id | (runs.c.name == run)).order_by(
            by_id.desc(), runs.c.report_id.desc()
        )
    payload = connection.scalar(statement.limit(1))
    return (
        TypeAdapter(Report | Comparison).validate_python(payload) if payload is not None else None
    )


def checkpoint(
    connection: Connection, identifier: str, completed: int, payload: dict[str, object]
) -> None:
    """Advance exactly one position in the same transaction as the report."""
    if completed == 1:
        connection.execute(pending.insert().values(id=identifier, completed=1, payload=payload))
        return
    advanced = connection.scalar(
        pending.update()
        .where(pending.c.id == identifier, pending.c.completed == completed - 1)
        .values(completed=completed, payload=payload)
        .returning(pending.c.id)
    )
    if advanced is None:
        raise ArtifactError("Execution was already advanced by another process")


def pending_records(connection: Connection, identifier: str | None = None) -> list[object]:
    statement = select(pending.c.payload).order_by(pending.c.id)
    if identifier is not None:
        statement = statement.where(pending.c.id == identifier)
    return list(connection.scalars(statement))


def completed_runs(connection: Connection, ids: list[str]) -> list[Report | Comparison]:
    rows = connection.execute(
        select(runs.c.run_id, reports.c.payload)
        .join(reports, reports.c.id == runs.c.report_id)
        .where(runs.c.run_id.in_(ids))
    )
    adapter = TypeAdapter(Report | Comparison)
    found = {row.run_id: adapter.validate_python(row.payload) for row in rows}
    if set(found) != set(ids):
        raise ArtifactError("Checkpoint refers to missing workspace reports")
    return [found[key] for key in ids]


def finish_execution(connection: Connection, identifier: str) -> None:
    connection.execute(pending.delete().where(pending.c.id == identifier))
