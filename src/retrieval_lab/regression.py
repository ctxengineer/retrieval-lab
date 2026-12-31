"""Check matched retrieval runs against explicit quality and latency budgets."""

from math import isclose, isfinite
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field

from retrieval_lab.models import Comparison, Interval, Report, Strategy
from retrieval_lab.statistics import compare, require_distinct_runs

Drop = Annotated[float, Field(ge=0, le=1)]
type Status = Literal["pass", "fail", "uncertain", "advisory"]
type Quality = Literal["recall", "mrr", "ndcg"]


class Thresholds(BaseModel):
    """Quality drops are absolute score differences. P95 increases are percentages."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)

    max_recall_drop: Drop = 0.02
    max_mrr_drop: Drop = 0.02
    max_ndcg_drop: Drop = 0.02
    max_p95_increase_pct: float | None = Field(default=None, ge=0)
    max_p95_ms: float | None = Field(default=None, ge=0)
    require_confidence: bool = False

    def quality_limits(self) -> dict[Quality, float]:
        return {
            "recall": self.max_recall_drop,
            "mrr": self.max_mrr_drop,
            "ndcg": self.max_ndcg_drop,
        }


DEFAULT_THRESHOLDS = Thresholds()


class MetricCheck(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    strategy: Strategy
    metric: Quality | Literal["p95_ms"]
    baseline: float | None
    candidate: float | None
    delta: float | None
    confidence_95: Interval | None = None
    increase_pct: float | None = None
    status: Status


class CheckResult(BaseModel):
    thresholds: Thresholds
    top_k: int
    queries: int
    checks: list[MetricCheck]

    @computed_field
    @property
    def passed(self) -> bool:
        return all(row.status != "fail" for row in self.checks)


def _reports(result: Report | Comparison) -> dict[Strategy, Report]:
    reports = result.reports if isinstance(result, Comparison) else [result]
    by_strategy: dict[Strategy, Report] = {r.strategy: r for r in reports}
    if len(by_strategy) != len(reports):
        raise ValueError("Each strategy must appear exactly once per run")
    first = reports[0]
    expected = {q.question.id for q in first.queries}
    for report in reports:
        if (report.corpus_sha256, report.dataset_sha256, report.config.top_k) != (
            first.corpus_sha256,
            first.dataset_sha256,
            first.config.top_k,
        ):
            raise ValueError("All strategies in a run must use the same corpus, dataset and top_k")
        ids = {q.question.id for q in report.queries}
        if not ids or len(ids) != len(report.queries) or ids != expected:
            raise ValueError("All strategies must cover the same nonempty set of unique query IDs")
    return by_strategy


def _exceeds(value: float, limit: float) -> bool:
    # Subtracting decimal scores can move an exact boundary by a few ulps.
    return value > limit and not isclose(value, limit, rel_tol=0, abs_tol=1e-12)


def _latency(before: Report, after: Report, limits: Thresholds) -> MetricCheck:
    a = before.performance.p95_ms if before.performance else None
    b = after.performance.p95_ms if after.performance else None
    if any(x is not None and (x < 0 or not isfinite(x)) for x in (a, b)):
        raise ValueError("P95 latency must be finite and nonnegative")
    delta = b - a if a is not None and b is not None else None
    pct = delta / a * 100 if delta is not None and a else None
    status: Status = "advisory"
    if (limit := limits.max_p95_increase_pct) is not None:
        if pct is None:
            raise ValueError("A P95 limit requires both timings and a positive baseline latency")
        status = "fail" if _exceeds(pct, limit) else "pass"
    if limits.max_p95_ms is not None:
        if b is None:
            raise ValueError("An absolute P95 budget requires candidate timing")
        if _exceeds(b, limits.max_p95_ms):
            status = "fail"
        elif status == "advisory":
            status = "pass"
    return MetricCheck(
        strategy=before.strategy,
        metric="p95_ms",
        baseline=a,
        candidate=b,
        delta=delta,
        increase_pct=pct,
        status=status,
    )


def check(
    baseline: Report | Comparison,
    candidate: Report | Comparison,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> CheckResult:
    """Check every strategy. Optionally require the entire paired CI to exceed the budget."""
    require_distinct_runs([baseline, candidate])
    before, after = _reports(baseline), _reports(candidate)
    if before.keys() != after.keys():
        raise ValueError("Checks require the same strategies in the baseline and candidate")
    differences = {d.candidate: d for d in compare(baseline, candidate)}
    checks: list[MetricCheck] = []
    for strategy, a in before.items():
        diff = differences[strategy]
        b = after[strategy]
        for metric, limit in thresholds.quality_limits().items():
            delta = getattr(diff.delta, metric)
            ci = diff.confidence_95[metric]
            if not isfinite(ci.low) or not isfinite(ci.high):
                raise ValueError("Cannot check non-finite query scores")
            status: Status = "pass"
            if _exceeds(-delta, limit):
                status = "fail"
                if thresholds.require_confidence and not _exceeds(-ci.high, limit):
                    status = "uncertain"
            checks.append(
                MetricCheck(
                    strategy=strategy,
                    metric=metric,
                    baseline=getattr(a.metrics, metric),
                    candidate=getattr(b.metrics, metric),
                    delta=delta,
                    confidence_95=ci,
                    status=status,
                )
            )
        checks.append(_latency(a, b, thresholds))
    first = next(iter(before.values()))
    return CheckResult(
        thresholds=thresholds, top_k=first.config.top_k, queries=len(first.queries), checks=checks
    )
