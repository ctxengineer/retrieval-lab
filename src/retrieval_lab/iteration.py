"""Compare resolved settings and aggregate repeated measurements without pooling queries."""

from collections.abc import Sequence
from statistics import median
from typing import TypedDict

from pydantic import JsonValue

from retrieval_lab.artifact_store import Selection
from retrieval_lab.artifacts import AnyArtifact, Artifact, reports
from retrieval_lab.experiments import Procedure
from retrieval_lab.exports import Result
from retrieval_lab.indexing import IndexProcedure
from retrieval_lab.models import Report, Strategy
from retrieval_lab.statistics import require_distinct_runs, validate_metrics


class ParameterChange(TypedDict):
    before: JsonValue
    after: JsonValue


class StrategySummary(TypedDict):
    strategy: Strategy
    recall: float
    mrr: float
    ndcg: float
    p95_ms: float
    min_p95_ms: float
    max_p95_ms: float


class RunAggregate(TypedDict):
    config: dict[str, str | int | float | None]
    metrics: list[StrategySummary]


class TrialSummary(TypedDict):
    trials: int
    runs: list[RunAggregate]


class ProcedureSummary(TrialSummary):
    procedure_id: str


class ConfigurationSummary(TrialSummary):
    configuration_id: str
    refs: list[str]


def diff(before: AnyArtifact, after: AnyArtifact) -> dict[str, ParameterChange]:
    return diff_procedures(before.procedure, after.procedure)


def diff_procedures(
    before: Procedure | IndexProcedure, after: Procedure | IndexProcedure
) -> dict[str, ParameterChange]:
    left = before.model_dump(mode="json")
    right = after.model_dump(mode="json")
    return {
        k: {"before": left.get(k), "after": right.get(k)}
        for k in sorted(left.keys() | right.keys())
        if left.get(k) != right.get(k)
    }


def _models(row: Report) -> dict[str, tuple[str, str]]:
    return {
        m.model: (m.revision, m.device)
        for m in (row.performance.embeddings, row.performance.reranker)
        if m
    }


def _aggregate(rows: Sequence[Report]) -> StrategySummary:
    first = rows[0]
    timings: list[float] = []
    for row in rows:
        validate_metrics(row)
        if (
            row.dataset_sha256 != first.dataset_sha256
            or row.corpus_sha256 != first.corpus_sha256
            or row.config != first.config
            or row.strategy != first.strategy
            or _models(row) != _models(first)
            or row.chunk_count != first.chunk_count
            or row.document_count != first.document_count
            or row.metrics != first.metrics
            or [(q.question.id, q.metrics) for q in row.queries]
            != [(q.question.id, q.metrics) for q in first.queries]
        ):
            raise ValueError("Cannot aggregate incompatible inputs, models or query measurements")
        timings.append(row.performance.p95_ms)
    return {
        "strategy": first.strategy,
        "recall": first.metrics.recall,
        "mrr": first.metrics.mrr,
        "ndcg": first.metrics.ndcg,
        "p95_ms": median(timings),
        "min_p95_ms": min(timings),
        "max_p95_ms": max(timings),
    }


def summarize(artifacts: Sequence[Artifact]) -> ProcedureSummary:
    if not artifacts:
        raise ValueError("No artifacts match this procedure")
    first = artifacts[0]
    if any(a.procedure_id != first.procedure_id for a in artifacts):
        raise ValueError("Multiple procedures match. Supply a longer procedure fingerprint.")
    return {
        "procedure_id": first.procedure_id,
        **_trials(artifacts, [a.result.runs for a in artifacts]),
    }


def summarize_configuration(selections: Sequence[Selection]) -> ConfigurationSummary:
    """Include both a selected sweep configuration and its standalone replays."""
    if not selections:
        raise ValueError("No artifacts match this configuration")
    ids = {s.configuration_id for s in selections}
    if len(ids) != 1:
        raise ValueError(
            "Multiple configurations match. Supply a longer configuration fingerprint."
        )
    return {
        "configuration_id": ids.pop(),
        "refs": [s.ref for s in selections],
        **_trials(
            [s.artifact for s in selections], [s.runs(require_queries=True) for s in selections]
        ),
    }


def _trials(artifacts: Sequence[AnyArtifact], runs: Sequence[list[Result]]) -> TrialSummary:
    first = artifacts[0]
    if len({a.id for a in artifacts}) != len(artifacts):
        raise ValueError("A trial may only be counted once")
    if any(
        a.metadata.environment != first.metadata.environment
        or a.metadata.threads != first.metadata.threads
        for a in artifacts
    ):
        raise ValueError("Incompatible execution environments or thread settings")
    require_distinct_runs([run for trial in runs for run in trial])
    if any(reports(run)[0].config.chunking == "section" for run in runs[0]):
        sections = {
            a.metadata.manifest.sections_sha256 for a in artifacts if isinstance(a, Artifact)
        }
        if len(sections) != 1:
            raise ValueError("Cannot aggregate trials with different section boundaries")
    groups = zip(*runs, strict=True)
    return {
        "trials": len(artifacts),
        "runs": [
            {
                "config": reports(group[0])[0].config.model_dump(),
                "metrics": [
                    _aggregate(rows) for rows in zip(*(reports(run) for run in group), strict=True)
                ],
            }
            for group in groups
        ],
    }
