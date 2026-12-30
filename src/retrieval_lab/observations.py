"""Small, offline views of an artifact."""

from pathlib import Path

from retrieval_lab.artifacts import AnyArtifact, IndexArtifact, reports
from retrieval_lab.exports import Result


def metrics(run: Result) -> dict[str, object]:
    return {
        row.strategy: {
            **row.metrics.model_dump(),
            "p95_ms": row.performance.p95_ms if row.performance else None,
        }
        for row in reports(run)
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
    if isinstance(artifact, IndexArtifact):
        return dict(
            result, rows=artifact.procedure.rows, measurements=len(artifact.result.measurements)
        )
    if artifact.metadata.omitted_queries:
        result["omitted_queries"] = artifact.metadata.omitted_queries
    runs = artifact.result.runs
    result.update(dataset=artifact.procedure.dataset, configurations=len(runs))
    if len(runs) == 1:
        result["metrics"] = metrics(runs[0])
    return result


def measurements(run: Result, view: str) -> dict[str, object]:
    if view == "timings":
        return {
            r.strategy: r.performance.model_dump(mode="json") if r.performance else None
            for r in reports(run)
        }
    return metrics(run)


def observe(view: str, path: Path, artifact: AnyArtifact) -> object:
    if view == "summary":
        return summary(path, artifact)
    if view == "environment":
        return artifact.metadata.model_dump(mode="json")["environment"]
    if view == "procedure":
        return artifact.procedure.model_dump(mode="json")
    if view == "result":
        return artifact.result.model_dump(mode="json")
    if view == "artifact":
        return artifact.model_dump(mode="json")
    if isinstance(artifact, IndexArtifact):
        keys = {"method", "clients", "effort", "p95_ms", "p50_ms", "qps", "ann_recall"}
        return [r.model_dump(include=keys) for r in artifact.result.measurements]
    runs = artifact.result.runs
    if len(runs) == 1:
        return measurements(runs[0], view)
    return [
        {
            "run": r.run.name if r.run else None,
            "config": reports(r)[0].config.model_dump(),
            view: measurements(r, view),
        }
        for r in runs
    ]
