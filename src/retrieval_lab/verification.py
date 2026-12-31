"""Offline replay verification independent of database state and timing variance."""

from math import isfinite
from typing import TypedDict

from pydantic import BaseModel, Field

from retrieval_lab.artifact_store import Selection
from retrieval_lab.artifacts import Artifact, reports
from retrieval_lab.models import Report, Strategy
from retrieval_lab.statistics import require_distinct_runs, validate_metrics


class Change(BaseModel):
    configuration: int
    strategy: Strategy
    query: str
    differences: list[str]
    baseline_ids: list[str]
    candidate_ids: list[str]


class TimingComparison(TypedDict):
    configuration: int
    strategy: Strategy
    baseline_p95_ms: float | None
    candidate_p95_ms: float | None


class Verification(BaseModel):
    baseline: str
    candidate: str
    procedure_match: bool
    raw_inputs_match: bool
    environment_match: bool
    configuration_match: bool = True
    inputs_match: bool = True
    question_order_match: bool = True
    aggregates_match: bool = True
    evaluated: int = 0
    metric_changes: int = 0
    membership_changes: int = 0
    order_changes: int = 0
    source_rank_changes: int = 0
    score_changes: int = 0
    source_score_changes: int = 0
    max_abs_source_score_delta: float = 0
    max_abs_score_delta: float = 0
    score_tolerance: float
    metrics_only: bool
    changed_queries: int = 0
    examples: list[Change] = Field(default_factory=list[Change])
    timings: list[TimingComparison] = Field(default_factory=list[TimingComparison])
    passed: bool = False


def _compare_report(result: Verification, number: int, a: Report, b: Report, limit: int) -> None:
    validate_metrics(a)
    validate_metrics(b)
    result.configuration_match &= a.config == b.config
    result.inputs_match &= (a.dataset_sha256, a.corpus_sha256, a.document_count) == (
        b.dataset_sha256,
        b.corpus_sha256,
        b.document_count,
    )
    result.aggregates_match &= a.metrics == b.metrics and a.confidence_95 == b.confidence_95
    result.timings.append(
        {
            "configuration": number,
            "strategy": a.strategy,
            "baseline_p95_ms": a.performance.p95_ms if a.performance else None,
            "candidate_p95_ms": b.performance.p95_ms if b.performance else None,
        }
    )
    left = {q.question.id: q for q in a.queries}
    right = {q.question.id: q for q in b.queries}
    if len(left) != len(a.queries) or len(right) != len(b.queries):
        raise ValueError("Verification requires unique query IDs")
    result.question_order_match &= list(left) == list(right)
    result.inputs_match &= left.keys() == right.keys()
    for key, before in left.items():
        if key not in right:
            continue
        after = right[key]
        result.evaluated += 1
        differences: list[str] = []
        if before.question != after.question:
            differences.append("question")
            result.inputs_match = False
        if before.metrics != after.metrics:
            differences.append("metrics")
            result.metric_changes += 1
        old = {h.document_id: h for h in before.hits}
        new = {h.document_id: h for h in after.hits}
        if len(old) != len(before.hits) or len(new) != len(after.hits):
            raise ValueError("Verification requires unique document IDs in each ranking")
        if old.keys() != new.keys():
            differences.append("membership")
            result.membership_changes += 1
        elif list(old) != list(new):
            differences.append("order")
            result.order_changes += 1
        rank_changed = False
        score_changed = False
        source_score_changed = False
        for doc in old.keys() & new.keys():
            x, y = old[doc], new[doc]
            rank_changed |= (x.chunk_index, x.bm25_rank, x.vector_rank, x.hybrid_rank) != (
                y.chunk_index,
                y.bm25_rank,
                y.vector_rank,
                y.hybrid_rank,
            )
            delta = abs(x.score - y.score)
            if not isfinite(delta):
                raise ValueError("Verification requires finite scores")
            if delta:
                result.score_changes += 1
                result.max_abs_score_delta = max(result.max_abs_score_delta, delta)
                score_changed |= delta > result.score_tolerance
            for left_score, right_score in (
                (x.bm25_score, y.bm25_score),
                (x.vector_score, y.vector_score),
            ):
                # Older artifacts retained only source ranks.
                if left_score is None or right_score is None:
                    continue
                shift = abs(left_score - right_score)
                if not isfinite(shift):
                    raise ValueError("Verification requires finite source scores")
                if shift:
                    result.source_score_changes += 1
                    result.max_abs_source_score_delta = max(
                        result.max_abs_source_score_delta, shift
                    )
                    source_score_changed |= shift > result.score_tolerance
        if source_score_changed:
            differences.append("source_score")
        if rank_changed:
            result.source_rank_changes += 1
            differences.append("source_rank_or_chunk")
        if score_changed:
            differences.append("score")
        if differences:
            result.changed_queries += 1
            if len(result.examples) < limit:
                result.examples.append(
                    Change(
                        configuration=number,
                        strategy=a.strategy,
                        query=key,
                        differences=differences,
                        baseline_ids=list(old),
                        candidate_ids=list(new),
                    )
                )


def verify(
    original: Selection,
    replay: Selection,
    *,
    score_tolerance: float = 1e-6,
    limit: int = 10,
    metrics_only: bool = False,
) -> Verification:
    """Compare like configurations. Score differences are aligned by document, never rank."""
    if not isfinite(score_tolerance) or score_tolerance < 0 or limit < 1:
        raise ValueError("Use a finite nonnegative score tolerance and a positive limit")
    if not isinstance(original.artifact, Artifact) or not isinstance(replay.artifact, Artifact):
        raise ValueError("Verification requires retrieval artifacts")
    if original.artifact.id == replay.artifact.id:
        raise ValueError("Verification requires distinct executions")
    first, second = original.artifact.metadata, replay.artifact.metadata
    raw = first.manifest.raw_sha256 == second.manifest.raw_sha256
    result = Verification(
        baseline=original.ref,
        candidate=replay.ref,
        procedure_match=original.procedure == replay.procedure,
        raw_inputs_match=raw,
        environment_match=first.environment == second.environment
        and first.threads == second.threads,
        score_tolerance=score_tolerance,
        metrics_only=metrics_only,
    )
    result.inputs_match = first.manifest.sections_sha256 == second.manifest.sections_sha256
    before = original.runs(require_queries=True)
    after = replay.runs(require_queries=True)
    require_distinct_runs([*before, *after])
    if len(before) != len(after):
        raise ValueError("Different sweep sizes. Select one configuration from each with #N.")
    for number, (left, right) in enumerate(zip(before, after, strict=True), 1):
        old = {r.strategy: r for r in reports(left)}
        new = {r.strategy: r for r in reports(right)}
        if old.keys() != new.keys():
            raise ValueError("Verification requires the same strategies. Use compare for subsets.")
        for strategy, a in old.items():
            _compare_report(result, number, a, new[strategy], limit)
    quality = (
        result.inputs_match
        and result.configuration_match
        and result.question_order_match
        and result.aggregates_match
        and not result.metric_changes
        and result.evaluated > 0
    )
    result.passed = quality and (
        metrics_only or (result.procedure_match and raw and not result.changed_queries)
    )
    return result
