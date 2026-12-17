"""Single-collection PostgreSQL workspace."""

import os
from collections.abc import Generator
from contextlib import contextmanager

from pydantic import TypeAdapter
from sqlalchemy import (
    JSON,
    URL,
    Column,
    Connection,
    Integer,
    MetaData,
    Table,
    Text,
    create_engine,
    make_url,
    select,
)
from sqlalchemy.schema import CreateTable

from retrieval_lab.models import Comparison, Document, Report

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
reports = Table(
    "lab_reports",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=False),
    Column("payload", JSON, nullable=False),
)


def database_url(variable: str = "RETRIEVAL_LAB_DATABASE_URL") -> URL:
    url = make_url(os.environ.get(variable, DEFAULT_DATABASE_URL))
    if url.drivername not in {"postgresql", "postgresql+psycopg"}:
        raise ValueError(
            f"{variable} must be a PostgreSQL URL (postgresql:// or postgresql+psycopg://)"
        )
    return url.set(drivername="postgresql+psycopg")


@contextmanager
def workspace() -> Generator[Connection]:
    engine = create_engine(database_url(), hide_parameters=True)
    try:
        with engine.begin() as connection:
            # Always create in the first schema, even if another schema exposes the same names.
            for table in metadata.sorted_tables:
                connection.execute(CreateTable(table, if_not_exists=True))
            yield connection
    finally:
        engine.dispose()


def replace_documents(connection: Connection, collection: list[Document]) -> None:
    connection.execute(reports.delete())
    connection.execute(documents.delete())
    connection.execute(documents.insert(), [doc.model_dump() for doc in collection])


def load_documents(connection: Connection) -> list[Document]:
    rows = connection.execute(select(documents)).mappings()
    return [Document.model_validate(row) for row in rows]


def save_report(connection: Connection, report: Report | Comparison) -> None:
    connection.execute(reports.delete())
    connection.execute(reports.insert().values(id=1, payload=report.model_dump(mode="json")))


def load_report(connection: Connection) -> Report | Comparison | None:
    payload = connection.scalar(select(reports.c.payload).where(reports.c.id == 1))
    return (
        TypeAdapter(Report | Comparison).validate_python(payload) if payload is not None else None
    )
