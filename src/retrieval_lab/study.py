"""Trial validation and analysis for the controlled retrieval study."""

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import TypedDict

from retrieval_lab import sdk
from retrieval_lab.artifacts import reports
from retrieval_lab.exports import Result
from retrieval_lab.models import Environment, ModelStats, QueryResult, Report, RunInfo
from retrieval_lab.statistics import validate_metrics

EXPERIMENTS = Path("experiments")
ROOT = EXPERIMENTS / "retrieval-strategies"
SWEEPS = ("chunking-sweep", "hybrid-tuning", "reranking-depth")
TESTS = ("strategy-comparison", "nfcorpus")
FUSION = {"strategy-comparison": "scifact-fusion", "nfcorpus": "nfcorpus-fusion"}
TRIALS = 3
THREADS = {
    "OMP_NUM_THREADS": "6",
    "MKL_NUM_THREADS": "6",
    "OPENBLAS_NUM_THREADS": "1",
    "TOKENIZERS_PARALLELISM": "false",
}


def definition(study: str) -> sdk.Procedure:
    artifact = sdk.load_artifact(ROOT / "results" / f"{study}.json")
    if not isinstance(artifact, sdk.Artifact):
        raise ValueError(f"{study} is not a retrieval experiment")
    return artifact.procedure


def archive(directory: Path, study: str, trial: int = 1) -> Path:
    suffix = "" if trial == 1 else f"-{trial}"
    return directory / f"{study}{suffix}.json"


def read_trial(path: Path, study: str) -> list[Result]:
    experiment = definition(study)
    results = sdk.load(path)
    for result, config in zip(results, experiment.configurations(), strict=True):
        rows = reports(result)
        if (
            result.run is None
            or result.run.dataset != experiment.dataset
            or result.run.query_limit != experiment.query_limit
            or [row.strategy for row in rows] != experiment.strategies
            or any(row.config != config for row in rows)
            or (experiment.query_limit and len(rows[0].queries) != experiment.query_limit)
        ):
            raise ValueError(f"{path} does not match {study}")
        for report in rows:
            validate_metrics(report)
    return results


type Cell = str | int | float | None
type Row = dict[str, Cell]

TITLES = {
    "strategy-comparison": "SciFact",
    "nfcorpus": "NFCorpus",
    "chunking-sweep": "BM25 chunking",
    "hybrid-tuning": "Hybrid fusion",
    "reranking-depth": "Reranking depth",
}


def label(study: str, report: Report) -> str:
    config = report.config
    if study == "chunking-sweep":
        return f"{config.chunking} {config.chunk_size}"
    if study == "hybrid-tuning":
        return f"{config.candidate_count} per source / k={config.rrf_k}"
    if study == "reranking-depth":
        return f"Top {config.rerank_count}"
    if report.strategy == "hybrid" and config.rrf_k != 60:
        return f"hybrid-k{config.rrf_k}"
    return report.strategy


def summarize_trials(study: str, trials: tuple[Report, ...]) -> Row:
    first = trials[0]
    grades = [sum(value > 0 for value in q.question.relevance.values()) for q in first.queries]
    ceiling = sum(min(first.config.top_k, n) / n for n in grades) / len(grades)
    durations: list[float] = []
    medians: list[float] = []
    for report in trials:
        if (
            report.performance is None
            or report.strategy != first.strategy
            or report.config != first.config
            or report.dataset_sha256 != first.dataset_sha256
            or report.corpus_sha256 != first.corpus_sha256
            or report.metrics != first.metrics
            or [q.metrics for q in report.queries] != [q.metrics for q in first.queries]
        ):
            raise ValueError(f"Inconsistent trials for {study} / {first.strategy}")
        durations.append(report.performance.p95_ms)
        medians.append(report.performance.p50_ms)
    return {
        "study": study,
        "setting": label(study, first),
        "queries": len(first.queries),
        "documents": first.document_count,
        "chunks": first.chunk_count,
        "top_k": first.config.top_k,
        "recall": first.metrics.recall,
        "mrr": first.metrics.mrr,
        "ndcg": first.metrics.ndcg,
        "max_recall": ceiling,
        "trials": len(trials),
        "p50_ms": median(medians),
        "p95_ms": median(durations),
        "min_p95_ms": min(durations),
        "max_p95_ms": max(durations),
    }


def paired(study: str, before: Report, after: Report) -> Row:
    (difference,) = sdk.compare(before, after)
    base = {q.question.id: q.metrics.recall for q in before.queries}
    changes = [q.metrics.recall - base[q.question.id] for q in after.queries]
    row: Row = {
        "study": study,
        "baseline": label(study, before),
        "candidate": label(study, after),
        "recall_wins": sum(x > 0 for x in changes),
        "recall_ties": changes.count(0.0),
        "recall_losses": sum(x < 0 for x in changes),
    }
    for metric, interval in difference.confidence_95.items():
        row[metric] = getattr(difference.delta, metric)
        row[f"{metric}_low"] = interval.low
        row[f"{metric}_high"] = interval.high
    return row


def contrasts(study: str, rows: list[Report]) -> list[tuple[Report, Report]]:
    if study in TESTS:
        by_strategy = {label(study, r): r for r in rows}
        return [
            (by_strategy[baseline], by_strategy[candidate])
            for baseline, candidate in [
                ("bm25", "vector"),
                ("bm25", "hybrid"),
                ("vector", "hybrid"),
                ("hybrid", "rerank"),
                ("bm25", "rerank"),
                ("hybrid", "hybrid-k10"),
                ("bm25", "hybrid-k10"),
                ("hybrid-k10", "rerank"),
            ]
        ]
    defaults = {
        "chunking-sweep": "fixed 256",
        "hybrid-tuning": "50 per source / k=60",
        "reranking-depth": "Top 30",
    }
    baseline = next(r for r in rows if label(study, r) == defaults[study])
    return [(baseline, r) for r in rows if r is not baseline]


def timing(study: str, trial: int, report: Report, run: RunInfo) -> Row:
    perf = report.performance
    if not perf:
        raise ValueError("Missing latency measurements")
    return {
        "study": study,
        "setting": label(study, report),
        "trial": trial,
        "run_id": run.id,
        "p50_ms": perf.p50_ms,
        "p95_ms": perf.p95_ms,
        "index_ms": perf.index_ms,
        "encoder_load_ms": perf.embeddings.load_ms if perf.embeddings else None,
        "reranker_load_ms": perf.reranker.load_ms if perf.reranker else None,
        "new_embeddings": perf.embeddings.encoded if perf.embeddings else None,
        "cached_embeddings": perf.embeddings.cached if perf.embeddings else None,
        "query_tokens": perf.embeddings.query_tokens if perf.embeddings else None,
        "rerank_p95_ms": perf.stages["rerank"].p95_ms if "rerank" in perf.stages else None,
    }


def relevant_hits(result: QueryResult, report: Report) -> str:
    matches: list[str] = []
    for rank, hit in enumerate(result.hits, 1):
        if not result.question.relevance.get(hit.document_id):
            continue
        detail = f"{hit.document_id} at #{rank}"
        if report.strategy == "rerank" and hit.hybrid_rank:
            detail += f" (from fused #{hit.hybrid_rank})"
        matches.append(detail)
    return ", ".join(matches)


def examples(study: str, before: Report, after: Report) -> list[Row]:
    reference = {q.question.id: q for q in before.queries}
    cases: list[Row] = []
    for candidate in after.queries:
        question = candidate.question
        base = reference[question.id]
        change = candidate.metrics.recall - base.metrics.recall
        if not change:
            continue
        cases.append(
            {
                "id": question.id,
                "query": question.query,
                "before": label(study, before),
                "after": label(study, after),
                "change": change,
                "hits_before": relevant_hits(base, before),
                "hits_after": relevant_hits(candidate, after),
            }
        )
    # Show an improvement and a regression where available, with deterministic tie breaking.
    cases.sort(key=lambda x: (float(x["change"] or 0), str(x["id"])))
    if len(cases) < 2:
        return cases
    loss = cases[:1] if float(cases[0]["change"] or 0) < 0 else []
    win = cases[-1:] if float(cases[-1]["change"] or 0) > 0 else []
    return win + loss


class TrialInput(TypedDict):
    file: str
    sha256: str
    run_ids: list[str]
    dataset_sha256: str
    corpus_sha256: str
    experiment: str
    dataset: str | None
    query_limit: int | None
    sampling_seed: int | None
    git_dirty: bool | None


def load_round(
    directory: Path, study: str, trial: int, provenance: list[TrialInput] | None = None
) -> list[Result]:
    combined: list[Result] = []
    for name in [study, FUSION[study]] if study in FUSION else [study]:
        path = archive(directory, name, trial)
        loaded = read_trial(path, name)
        combined.extend(loaded)
        if provenance is None:
            continue
        first = reports(loaded[0])[0]
        run = loaded[0].run
        provenance.append(
            {
                "file": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "run_ids": [r.run.id for r in loaded if r.run],
                "dataset_sha256": first.dataset_sha256,
                "corpus_sha256": first.corpus_sha256,
                "experiment": f"experiments/retrieval-strategies/results/{name}.json",
                "dataset": run.dataset if run else None,
                "query_limit": run.query_limit if run else None,
                "sampling_seed": run.sampling_seed if run else None,
                "git_dirty": run.environment.git_dirty if run and run.environment else None,
            }
        )
    return combined


@dataclass
class StudyAnalysis:
    """Collect comparable measurements and their source records across trials."""

    scores: list[Row] = field(default_factory=list[Row])
    differences: list[Row] = field(default_factory=list[Row])
    times: list[Row] = field(default_factory=list[Row])
    cases: dict[str, list[Row]] = field(default_factory=dict[str, list[Row]])
    provenance: list[TrialInput] = field(default_factory=list[TrialInput])
    models: dict[str, dict[str, str]] = field(default_factory=dict[str, dict[str, str]])
    environment: Environment | None = None
    _run_ids: set[str] = field(default_factory=set[str])

    def _record_model(self, study: str, model: ModelStats | None) -> None:
        if model:
            settings = {"revision": model.revision, "device": model.device}
            if self.models.setdefault(model.model, settings) != settings:
                raise ValueError(f"Model settings changed in {study}")

    def record(self, study: str, trial: int, loaded: list[Result]) -> list[Report]:
        rows: list[Report] = []
        for result in loaded:
            run = result.run
            if run is None:
                raise ValueError(f"No run metadata in {study}")
            if run.id in self._run_ids:
                raise ValueError(f"Reused run {run.id} in {study}")
            self._run_ids.add(run.id)
            if run.environment is None:
                raise ValueError(f"No environment metadata in {study}")
            # Local output files can change git status between successive trials.
            current = run.environment.model_copy(update={"git_dirty": None})
            if self.environment is None:
                self.environment = current
            if current != self.environment:
                raise ValueError(f"Environment changed in {study}")
            for report in reports(result):
                if report.performance:
                    self._record_model(study, report.performance.embeddings)
                    self._record_model(study, report.performance.reranker)
                rows.append(report)
                self.times.append(timing(study, trial, report, run))
        first = rows[0]
        if not all(
            r.dataset_sha256 == first.dataset_sha256 and r.corpus_sha256 == first.corpus_sha256
            for r in rows
        ):
            raise ValueError(f"Mixed inputs in {study}")
        return rows

    def summarize(self, study: str, rounds: list[list[Report]]) -> None:
        self.scores.extend(summarize_trials(study, group) for group in zip(*rounds, strict=True))
        for before, after in contrasts(study, rounds[0]):
            self.differences.append(paired(study, before, after))
            if study in TESTS and (label(study, before), label(study, after)) in {
                ("bm25", "hybrid"),
                ("hybrid", "rerank"),
                ("hybrid", "hybrid-k10"),
            }:
                self.cases.setdefault(study, []).extend(examples(study, before, after))
