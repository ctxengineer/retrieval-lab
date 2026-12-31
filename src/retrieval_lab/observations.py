"""Small, offline views of an artifact."""

from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from pydantic import JsonValue
from rich.console import Console
from rich.table import Table

from retrieval_lab.artifact_store import Selection
from retrieval_lab.artifacts import AnyArtifact, Artifact, HistoryArtifact, IndexArtifact, reports
from retrieval_lab.exports import Result
from retrieval_lab.inspection import SnippetSource, snippets
from retrieval_lab.models import QueryResult, Strategy
from retrieval_lab.statistics import QueryDifference


class ArtifactSummary(TypedDict):
    ref: str
    id: str
    procedure_id: str
    parent_id: str | None
    artifact: str
    status: Literal["completed"]
    command: Literal["run", "index"]
    parent_ref: NotRequired[str]
    rows: NotRequired[int]
    measurements: NotRequired[int]
    omitted_queries: NotRequired[int]
    dataset: NotRequired[str]
    configurations: NotRequired[int]


class RetrievalSnapshot(TypedDict):
    ref: str
    dataset: str
    queries: int
    runs: list[dict[str, JsonValue]]


class ExecutionSummary(ArtifactSummary, total=False):
    queries: int
    runs: list[dict[str, JsonValue]]
    configuration_id: str
    fingerprints: dict[str, JsonValue]
    warnings: list[str]


class QuerySide(TypedDict):
    ref: str | None
    strategy: Strategy
    metrics: dict[str, float]
    relevant_ranks: dict[str, int]
    hits: NotRequired[list[dict[str, JsonValue]]]
    relevant_stages: NotRequired[dict[str, JsonValue] | None]
    latency_ms: NotRequired[float | None]
    snippets: NotRequired[dict[str, str]]


class QueryChange(TypedDict):
    query: str
    baseline: QuerySide
    candidate: QuerySide
    delta: dict[str, float]
    question: NotRequired[dict[str, JsonValue]]


def measurements(run: Result, view: str) -> dict[str, JsonValue]:
    if view == "timings":
        return {
            r.strategy: r.performance.model_dump(mode="json") if r.performance else None
            for r in reports(run)
        }
    return {
        r.strategy: {
            **r.metrics.model_dump(),
            "p50_ms": r.performance.p50_ms if r.performance else None,
            "p95_ms": r.performance.p95_ms if r.performance else None,
            "confidence_95": {k: v.model_dump() for k, v in r.confidence_95.items()}
            if r.confidence_95
            else None,
            "hit_at_1": sum(q.metrics.mrr == 1 for q in r.queries) if r.queries else None,
            "hit_at_k": sum(q.metrics.recall > 0 for q in r.queries) if r.queries else None,
        }
        for r in reports(run)
    }


def summary(path: Path, artifact: AnyArtifact | HistoryArtifact) -> ArtifactSummary:
    result: ArtifactSummary = {
        "ref": artifact.ref,
        "id": artifact.id,
        "procedure_id": artifact.procedure_id,
        "parent_id": artifact.parent_id,
        "artifact": str(path),
        "status": "completed",
        "command": artifact.procedure.command,
    }
    if artifact.parent_id:
        result["parent_ref"] = f"@{artifact.parent_id[:8]}" + (
            f"#{artifact.parent_configuration}"
            if not isinstance(artifact, IndexArtifact) and artifact.parent_configuration
            else ""
        )
    if isinstance(artifact, IndexArtifact):
        result["rows"] = artifact.procedure.rows
        result["measurements"] = len(artifact.result.measurements)
        return result
    if artifact.metadata.omitted_queries:
        result["omitted_queries"] = artifact.metadata.omitted_queries
    result["dataset"] = artifact.procedure.dataset
    result["configurations"] = len(artifact.result.runs)
    return result


def _varying_fields(artifact: Artifact) -> list[str]:
    return [key for key, values in artifact.procedure.sweep.items() if len(values) > 1]


def snapshot(
    selection: Selection, view: str = "metrics", *, compact: bool = True
) -> RetrievalSnapshot | dict[str, JsonValue]:
    artifact = selection.artifact
    if isinstance(artifact, IndexArtifact):
        keys = {"method", "clients", "effort", "p95_ms", "p50_ms", "qps", "ann_recall"}
        return {
            "ref": selection.ref,
            "measurements": [r.model_dump(include=keys) for r in artifact.result.measurements],
        }
    return _retrieval_snapshot(artifact, selection, view, compact)


def _retrieval_snapshot(
    artifact: Artifact, selection: Selection, view: str, compact: bool
) -> RetrievalSnapshot:
    runs = selection.runs()
    fields = set(_varying_fields(artifact)) if compact else None
    queries = artifact.metadata.omitted_queries or len(reports(runs[0])[0].queries)
    return {
        "ref": selection.ref,
        "dataset": artifact.procedure.dataset,
        "queries": queries,
        "runs": [
            {
                "ref": row.ref,
                "configuration_id": row.configuration_id,
                "config": reports(r)[0].config.model_dump(include=fields),
                "top_k": reports(r)[0].config.top_k,
                view: measurements(r, view),
            }
            for row, r in zip(selection.configurations(), runs, strict=True)
        ],
    }


def show_snapshot(selection: Selection) -> None:
    artifact = selection.artifact
    console = Console(markup=False, highlight=False)
    if isinstance(artifact, IndexArtifact):
        table = Table(
            "Method",
            "Clients",
            "Effort",
            "Recall@10",
            "P95 ms",
            "Queries/s",
            title=f"{selection.ref} · {artifact.procedure.rows:,} vectors",
        )
        for m in artifact.result.measurements:
            table.add_row(
                m.method,
                str(m.clients),
                str(m.effort),
                f"{m.ann_recall:.4f}",
                f"{m.p95_ms:.2f}",
                f"{m.qps:.1f}",
            )
    else:
        runs = selection.runs()
        queries = artifact.metadata.omitted_queries or len(reports(runs[0])[0].queries)
        keys = _varying_fields(artifact)
        title = f"{artifact.procedure.dataset} · {queries} queries"
        if "top_k" not in keys:
            title += f" · K={reports(runs[0])[0].config.top_k}"
        table = Table(
            "Ref",
            "Strategy",
            *keys,
            "Recall",
            "MRR",
            "NDCG",
            "P50 ms",
            "P95 ms",
            padding=(0, 0),
            title=title,
        )
        for row, run in zip(selection.configurations(), runs, strict=True):
            for r in reports(run):
                config = r.config.model_dump()
                table.add_row(
                    row.ref,
                    r.strategy,
                    *(str(config[k]) for k in keys),
                    f"{r.metrics.recall:.4f}",
                    f"{r.metrics.mrr:.4f}",
                    f"{r.metrics.ndcg:.4f}",
                    f"{r.performance.p50_ms:.2f}" if r.performance else "—",
                    f"{r.performance.p95_ms:.2f}" if r.performance else "—",
                )
    console.print(table)


def dataset_details(artifact: Artifact) -> dict[str, JsonValue]:
    if artifact.metadata.manifest:
        return artifact.metadata.manifest.model_dump(mode="json", exclude_none=True)
    first = reports(artifact.result.runs[0])[0]
    return {
        "dataset": artifact.procedure.dataset,
        "documents": artifact.procedure.documents,
        "document_count": first.document_count,
        "selected_count": artifact.metadata.omitted_queries or len(first.queries),
        "corpus_sha256": first.corpus_sha256,
        "dataset_sha256": first.dataset_sha256,
        "raw_sha256": None,
    }


def scoped_summary(selection: Selection) -> ExecutionSummary:
    result: ExecutionSummary = {**summary(selection.path, selection.artifact)}
    if isinstance(selection.artifact, Artifact):
        selected = _retrieval_snapshot(selection.artifact, selection, "metrics", True)
        result["ref"] = selected["ref"]
        result["queries"] = selected["queries"]
        result["runs"] = selected["runs"]
        result["configurations"] = len(selected["runs"])
        if result["configurations"] == 1:
            result["configuration_id"] = selection.configuration_id
        result["fingerprints"] = {
            k: v for k, v in dataset_details(selection.artifact).items() if k.endswith("_sha256")
        }
    return result


def observe(view: str, selection: Selection) -> JsonValue | ExecutionSummary | RetrievalSnapshot:
    artifact = selection.artifact
    if view == "manifest":
        if not isinstance(artifact, Artifact):
            raise ValueError("Synthetic index runs have no retrieval dataset")
        return dataset_details(artifact)
    if view == "summary":
        return scoped_summary(selection)
    if view == "environment":
        return artifact.metadata.model_dump(mode="json")["environment"]
    if view == "procedure":
        return selection.procedure.model_dump(mode="json")
    if view == "result":
        if selection.number:
            return {"runs": [selection.runs()[0].model_dump(mode="json")]}
        return artifact.result.model_dump(mode="json")
    if view == "artifact":
        return artifact.model_dump(mode="json", exclude_unset=True)
    return snapshot(selection, view, compact=False)


def query_change(
    change: QueryDifference,
    left: str | None,
    right: str | None,
    *,
    detail: bool,
    baseline_source: SnippetSource | None,
    candidate_source: SnippetSource | None,
) -> QueryChange:
    def side(
        ref: str | None, strategy: Strategy, row: QueryResult, source: SnippetSource | None
    ) -> QuerySide:
        result: QuerySide = {
            "ref": ref,
            "strategy": strategy,
            "metrics": row.metrics.model_dump(),
            "relevant_ranks": {
                hit.document_id: rank
                for rank, hit in enumerate(row.hits, 1)
                if row.question.relevance.get(hit.document_id, 0) > 0
            },
        }
        if detail:
            result["hits"] = [hit.model_dump(exclude_none=True) for hit in row.hits]
            result["relevant_stages"] = row.model_dump(mode="json", exclude_none=True).get(
                "relevant_stages"
            )
            result["latency_ms"] = row.latency_ms
        if source is not None:
            result["snippets"] = snippets(row, *source)
        return result

    item: QueryChange = {
        "query": change.before.question.id,
        "baseline": side(left, change.baseline_strategy, change.before, baseline_source),
        "candidate": side(right, change.candidate_strategy, change.after, candidate_source),
        "delta": change.delta.model_dump(),
    }
    if detail:
        item["question"] = change.before.question.model_dump()
    return item
