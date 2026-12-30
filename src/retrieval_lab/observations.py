"""Small, offline views of an artifact."""

from pathlib import Path

from rich.console import Console
from rich.table import Table

from retrieval_lab.artifact_store import Selection
from retrieval_lab.artifacts import AnyArtifact, Artifact, IndexArtifact, reports
from retrieval_lab.exports import Result
from retrieval_lab.inspection import snippets
from retrieval_lab.models import BenchmarkConfig, Document, QueryResult
from retrieval_lab.statistics import QueryDifference


def measurements(run: Result, view: str) -> dict[str, object]:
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


def summary(path: Path, artifact: AnyArtifact) -> dict[str, object]:
    result: dict[str, object] = {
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
            if isinstance(artifact, Artifact) and artifact.parent_configuration
            else ""
        )
    if isinstance(artifact, IndexArtifact):
        return dict(
            result, rows=artifact.procedure.rows, measurements=len(artifact.result.measurements)
        )
    if artifact.metadata.omitted_queries:
        result["omitted_queries"] = artifact.metadata.omitted_queries
    result.update(dataset=artifact.procedure.dataset, configurations=len(artifact.result.runs))
    return result


def _row_ref(selection: Selection, number: int) -> str:
    if (
        selection.number
        or not isinstance(selection.artifact, Artifact)
        or len(selection.artifact.result.runs) == 1
    ):
        return selection.ref
    return f"{selection.ref}#{number}"


def _varying_fields(artifact: Artifact) -> list[str]:
    return [key for key, values in artifact.procedure.sweep.items() if len(values) > 1]


def snapshot(
    selection: Selection, view: str = "metrics", *, compact: bool = True
) -> dict[str, object]:
    artifact = selection.artifact
    if isinstance(artifact, IndexArtifact):
        keys = {"method", "clients", "effort", "p95_ms", "p50_ms", "qps", "ann_recall"}
        return {
            "ref": selection.ref,
            "measurements": [r.model_dump(include=keys) for r in artifact.result.measurements],
        }
    runs = selection.runs()
    fields = set(_varying_fields(artifact)) if compact else None
    queries = artifact.metadata.omitted_queries or len(reports(runs[0])[0].queries)
    return {
        "ref": selection.ref,
        "dataset": artifact.procedure.dataset,
        "queries": queries,
        "runs": [
            {
                "ref": _row_ref(selection, n),
                "config": reports(r)[0].config.model_dump(include=fields),
                "top_k": reports(r)[0].config.top_k,
                view: measurements(r, view),
            }
            for n, r in enumerate(runs, 1)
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
        for n, run in enumerate(runs, 1):
            for r in reports(run):
                config = r.config.model_dump()
                table.add_row(
                    _row_ref(selection, n),
                    r.strategy,
                    *(str(config[k]) for k in keys),
                    f"{r.metrics.recall:.4f}",
                    f"{r.metrics.mrr:.4f}",
                    f"{r.metrics.ndcg:.4f}",
                    f"{r.performance.p50_ms:.2f}" if r.performance else "—",
                    f"{r.performance.p95_ms:.2f}" if r.performance else "—",
                )
    console.print(table)


def dataset_details(artifact: Artifact) -> dict[str, object]:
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


def scoped_summary(selection: Selection) -> dict[str, object]:
    result = summary(selection.path, selection.artifact)
    if isinstance(selection.artifact, Artifact):
        result.update(snapshot(selection), configurations=len(selection.runs()))
        result["fingerprints"] = {
            k: v for k, v in dataset_details(selection.artifact).items() if k.endswith("_sha256")
        }
    return result


def observe(view: str, selection: Selection) -> object:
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
    docs: dict[str, Document] | None,
    configs: tuple[BenchmarkConfig, BenchmarkConfig],
) -> dict[str, object]:
    def side(
        ref: str | None, strategy: str, row: QueryResult, config: BenchmarkConfig
    ) -> dict[str, object]:
        result: dict[str, object] = {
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
            result.update(
                hits=[hit.model_dump(exclude_none=True) for hit in row.hits],
                relevant_stages=row.model_dump(mode="json", exclude_none=True).get(
                    "relevant_stages"
                ),
                latency_ms=row.latency_ms,
            )
        if docs is not None:
            result["snippets"] = snippets(row, config, docs)
        return result

    item: dict[str, object] = {
        "query": change.before.question.id,
        "baseline": side(left, change.baseline_strategy, change.before, configs[0]),
        "candidate": side(right, change.candidate_strategy, change.after, configs[1]),
        "delta": change.delta.model_dump(),
    }
    if detail:
        item["question"] = change.before.question.model_dump()
    return item
