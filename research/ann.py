"""Benchmark pgvector access paths on seeded, clustered 384-dimensional vectors."""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from math import ceil, sqrt
from pathlib import Path
from statistics import fmean, median
from time import perf_counter
from typing import Annotated, Literal, cast
from uuid import uuid4

import numpy as np
import psycopg
import typer
from numpy.typing import NDArray
from pgvector.psycopg import register_vector
from psycopg import sql
from study import Row, write_csv

from retrieval_lab.storage import database_url

DIMENSIONS = 384
CLUSTERS = 2048
K = 10
type Matrix = NDArray[np.float32]
type Client = psycopg.Connection[tuple[object, ...]]
type Method = Literal["exact", "ivfflat", "hnsw"]


def vectors(size: int, centers: Matrix, seed: int) -> Iterator[Matrix]:
    random = np.random.default_rng(seed)
    for start in range(0, size, 2048):
        n = min(2048, size - start)
        groups = random.integers(CLUSTERS, size=n)
        noise = random.standard_normal((n, DIMENSIONS), dtype=np.float32)
        yield (centers[groups] + np.float32(1.25) * noise).astype(np.float32, copy=False)


def connect() -> Client:
    url = database_url().set(drivername="postgresql").render_as_string(hide_password=False)
    return psycopg.connect(url, autocommit=True, prepare_threshold=None)


def load(client: Client, table: sql.Identifier, start: int, batches: Iterator[Matrix]) -> float:
    begin = perf_counter()
    with (
        client.cursor() as cursor,
        cursor.copy(sql.SQL("COPY {} FROM STDIN (FORMAT BINARY)").format(table)) as copy,
    ):
        copy.set_types(["int4", "vector"])
        for batch in batches:
            for i, vector in enumerate(batch, start):
                copy.write_row((i, vector))
            start += len(batch)
    return perf_counter() - begin


@dataclass(frozen=True)
class Index:
    method: Method
    options: sql.Composable
    search: tuple[int, ...]


def build(
    client: Client, table: sql.Identifier, index: Index, rows: int, centers: Matrix, seed: int
) -> Row:
    added = rows // 100
    initial = rows - added
    load(client, table, 0, vectors(initial, centers, seed + 1))
    elapsed = 0.0
    if index.method != "exact":
        start = perf_counter()
        client.execute(
            sql.SQL("CREATE INDEX ON {} USING {} (embedding vector_cosine_ops) WITH ({})").format(
                table, sql.Identifier(index.method), index.options
            )
        )
        elapsed = perf_counter() - start
    update = load(client, table, initial, vectors(added, centers, seed + 2))
    client.execute(sql.SQL("ANALYZE {}").format(table))
    sizes = client.execute(
        "SELECT pg_table_size(%s), pg_indexes_size(%s)", (table.as_string(), table.as_string())
    ).fetchone()
    if sizes is None:
        raise RuntimeError("Missing relation sizes")
    return {
        "method": index.method,
        "build_options": index.options.as_string(),
        "build_s": elapsed,
        "table_bytes": cast(int, sizes[0]),
        "index_bytes": cast(int, sizes[1]),
        "added": added,
        "append_s": update,
    }


def search(
    clients: list[Client], table: sql.Identifier, queries: Matrix, method: Method, effort: int
) -> tuple[Row, list[set[int]]]:
    statement = sql.SQL("SELECT id FROM {} ORDER BY embedding <=> %s LIMIT {}").format(table, K)
    for client in clients:
        client.execute("SET max_parallel_workers_per_gather = 0")
        if method != "exact":
            client.execute("SET enable_seqscan = off")
            if method == "hnsw":
                client.execute(sql.SQL("SET hnsw.ef_search = {}").format(effort))
            else:
                client.execute(sql.SQL("SET ivfflat.probes = {}").format(effort))
        plan = client.execute(sql.SQL("EXPLAIN ") + statement, (queries[0],)).fetchall()
        expected = "Seq Scan" if method == "exact" else "Index Scan"
        if not any(expected in str(line[0]) for line in plan):
            raise RuntimeError(f"Expected {expected} for {method}, got {plan}")
        client.execute(statement, (queries[0],)).fetchall()

    timings = [0.0] * len(queries)
    hits: list[set[int]] = [set() for _ in queries]

    def worker(i: int) -> None:
        for j in range(i, len(queries), len(clients)):
            query = queries[j]
            start = perf_counter()
            result = clients[i].execute(statement, (query,)).fetchall()
            timings[j] = (perf_counter() - start) * 1000
            hits[j] = {cast(int, row[0]) for row in result}

    with ThreadPoolExecutor(max_workers=len(clients)) as pool:
        begin = perf_counter()
        list(pool.map(worker, range(len(clients))))
        wall = perf_counter() - begin
    return {
        "clients": len(clients),
        "effort": effort,
        "qps": len(queries) / wall,
        "p50_ms": median(timings),
        "p95_ms": sorted(timings)[ceil(0.95 * len(queries)) - 1],
    }, hits


def benchmark(
    output: Path,
    rows: Annotated[int, typer.Option(min=1000)] = 100_000,
    queries: Annotated[int, typer.Option(min=4)] = 100,
    clients: Annotated[int, typer.Option(min=2)] = 4,
    seed: Annotated[int, typer.Option(min=0)] = 42,
    skip_hnsw: bool = False,
) -> None:
    """Measure exact top-10 agreement, latency and throughput after a 1% append."""
    if output.exists():
        raise typer.BadParameter("Choose a new output path to preserve previous results")
    if queries < clients:
        raise typer.BadParameter("Need at least one query per client")
    output.parent.mkdir(parents=True, exist_ok=True)
    centers = np.random.default_rng(seed).standard_normal((CLUSTERS, DIMENSIONS), dtype=np.float32)
    workload = np.concatenate(list(vectors(queries, centers, seed + 3)))
    lists = round(sqrt(rows))
    methods = [
        Index("exact", sql.SQL(""), (0,)),
        Index("ivfflat", sql.SQL("lists = {}").format(lists), (1, round(sqrt(lists)))),
    ]
    if not skip_hnsw:
        methods.append(Index("hnsw", sql.SQL("m = 12, ef_construction = 48"), (40, 120)))
    table = sql.Identifier("lab_ann_" + uuid4().hex)
    results: list[Row] = []
    reference: list[set[int]] = []
    with ExitStack() as stack:
        admin = stack.enter_context(connect())
        admin.execute("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public")
        admin.execute("SET maintenance_work_mem = '512MB'")
        admin.execute("SET max_parallel_maintenance_workers = 0")
        pool = [stack.enter_context(connect()) for _ in range(clients)]
        for client in [admin, *pool]:
            register_vector(client)
        version = admin.execute(
            "SELECT current_setting('server_version'), extversion FROM pg_extension "
            "WHERE extname = 'vector'"
        ).fetchone()
        if version is None:
            raise RuntimeError("Missing pgvector")
        for index in methods:
            typer.echo(f"Testing {index.method} on {rows:,} rows")
            admin.execute(
                sql.SQL("CREATE UNLOGGED TABLE {} (id int, embedding vector({}))").format(
                    table, DIMENSIONS
                )
            )
            try:
                info = build(admin, table, index, rows, centers, seed)
                for effort in index.search:
                    for count in (1, clients):
                        timing, hits = search(pool[:count], table, workload, index.method, effort)
                        if not reference:
                            if any(len(ids) != K for ids in hits):
                                raise RuntimeError("Incomplete exact reference")
                            reference = hits
                        recall = fmean(len(a & b) / K for a, b in zip(reference, hits, strict=True))
                        if index.method == "exact" and recall != 1:
                            raise RuntimeError("Exact search changed under load")
                        results.append(
                            {
                                "postgres": str(version[0]),
                                "pgvector": str(version[1]),
                                "rows": rows,
                                "dimensions": DIMENSIONS,
                                "queries": queries,
                                "seed": seed,
                                "k": K,
                                **info,
                                **timing,
                                "ann_recall": recall,
                            }
                        )
                        write_csv(output, results)
                        typer.echo(f"{count} clients, effort {effort}, recall {recall:.3f}")
            finally:
                admin.execute(sql.SQL("DROP TABLE {}").format(table))


if __name__ == "__main__":
    typer.run(benchmark)
