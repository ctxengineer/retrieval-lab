"""Compare query slices and export coverage changes without publishing benchmark text."""

from collections import Counter
from pathlib import Path
from statistics import fmean

from retrieval_lab import beir, sdk
from retrieval_lab.artifacts import reports
from retrieval_lab.evaluation import fingerprint
from retrieval_lab.ingestion import tokenize
from retrieval_lab.models import Document, Report
from retrieval_lab.statistics import confidence_intervals
from retrieval_lab.study import (
    TESTS,
    Row,
    label,
    load_round,
    read_trial,
    relevant_hits,
)
from retrieval_lab.study_reports import write_csv

COLLECTIONS: dict[str, beir.Collection] = {"strategy-comparison": "scifact", "nfcorpus": "nfcorpus"}


def trial(directory: Path, study: str) -> tuple[list[Document], dict[str, Report]]:
    """Verify that text and labels used for analysis match every trial-one ranking."""
    documents, questions = beir.load(COLLECTIONS[study], "test")
    documents.sort(key=lambda d: d.id)
    corpus = fingerprint(documents)
    dataset = fingerprint(questions)
    rankings: dict[str, Report] = {}
    chunk_settings: set[tuple[str, int, int]] = set()
    for result in load_round(directory, study, 1):
        for row in reports(result):
            if (
                row.corpus_sha256 != corpus
                or row.dataset_sha256 != dataset
                or [q.question for q in row.queries] != questions
            ):
                raise ValueError(f"Unexpected corpus or query set in {study}")
            cfg = row.config
            chunk_settings.add((cfg.chunking, cfg.chunk_size, cfg.overlap))
            rankings[label(study, row)] = row
    if len(chunk_settings) != 1:
        raise ValueError(f"Cannot replay shared passage offsets across chunk settings in {study}")
    return documents, rankings


def slices(documents: list[Document], report: Report) -> dict[str, list[int]]:
    terms = {d.id: set(tokenize(d.text)) for d in documents}
    frequency = Counter(t for tokens in terms.values() for t in tokens)
    groups: dict[str, list[int]] = {"All queries": list(range(len(report.queries)))}
    for i, result in enumerate(report.queries):
        question = result.question
        tokens = tokenize(question.query)
        unique = set(tokens)
        relevant = [doc for doc, grade in question.relevance.items() if grade > 0]
        overlap = max(len(terms[doc] & unique) for doc in relevant) / max(1, len(unique))
        mixed = any(any(c.isalpha() for c in t) and any(c.isdigit() for c in t) for t in tokens)
        rare = any(0 < frequency[t] <= len(terms) / 1000 for t in unique)
        for group in (
            "Mixed letters and digits" if mixed else "No mixed token",
            "Rare term" if rare else "No rare term",
            "8+ tokens" if len(tokens) >= 8 else "Under 8 tokens",
            "Multiple relevant" if len(relevant) > 1 else "Single relevant",
            "Under 50% overlap" if overlap < 0.5 else "At least 50% overlap",
        ):
            groups.setdefault(group, []).append(i)
    return groups


def summarize(study: str, group: str, indices: list[int], before: Report, after: Report) -> Row:
    base = [before.queries[i] for i in indices]
    candidate = [after.queries[i] for i in indices]
    bounds = confidence_intervals(
        candidate, after.config.bootstrap_samples, after.config.seed, base
    )["ndcg"]
    misses = {i for i in indices if not before.queries[i].metrics.recall}
    remaining = {i for i in indices if not after.queries[i].metrics.recall}
    a = fmean(q.metrics.ndcg for q in base)
    b = fmean(q.metrics.ndcg for q in candidate)
    return {
        "study": study,
        "baseline": label(study, before),
        "candidate": label(study, after),
        "slice": group,
        "queries": len(indices),
        "misses": len(misses),
        "recovered": len(misses - remaining),
        "lost": len(remaining - misses),
        "net": len(misses) - len(remaining),
        "baseline_ndcg": a,
        "candidate_ndcg": b,
        "delta": b - a,
        "low": bounds.low,
        "high": bounds.high,
    }


def cases(study: str, rankings: dict[str, Report]) -> list[Row]:
    changes: list[Row] = []
    for i, base in enumerate(rankings["bm25"].queries):
        tuned = rankings["hybrid-k10"].queries[i]
        if bool(base.metrics.recall) == bool(tuned.metrics.recall):
            continue
        row: Row = {
            "study": study,
            "query_id": base.question.id,
            "outcome": "recovered" if tuned.metrics.recall else "lost",
            "delta_ndcg": tuned.metrics.ndcg - base.metrics.ndcg,
        }
        for setting, report in rankings.items():
            row[setting] = relevant_hits(report.queries[i], report)
        changes.append(row)
    return changes


def model_settings(report: Report) -> tuple[tuple[str, str, str], ...]:
    perf = report.performance
    if not perf or not perf.reranker or not perf.embeddings:
        raise ValueError("Missing model metadata in reranking comparison")
    return tuple((m.model, m.revision, m.device) for m in (perf.embeddings, perf.reranker))


def depths(directory: Path, study: str, rankings: dict[str, Report]) -> dict[str, Report]:
    name = f"{COLLECTIONS[study]}-depth"
    results = read_trial(directory / f"{name}.json", name)
    baseline = rankings["hybrid-k10"]
    reference_models = model_settings(rankings["rerank"])
    # Only rerank depth should change. Rankings can come from a later code revision.
    candidates: dict[str, Report] = {}
    for report in results:
        if (
            not isinstance(report, Report)
            or model_settings(report) != reference_models
            or report.config
            != baseline.config.model_copy(update={"rerank_count": report.config.rerank_count})
            or report.dataset_sha256 != baseline.dataset_sha256
            or report.corpus_sha256 != baseline.corpus_sha256
            or [q.question for q in report.queries] != [q.question for q in baseline.queries]
        ):
            raise ValueError(f"Incompatible tuned reranking inputs in {name}")
        candidates[f"k10-top{report.config.rerank_count}"] = report
    return candidates


def depth_scores(study: str, baseline: Report, sweep: dict[str, Report]) -> list[Row]:
    rows: list[Row] = []
    for setting, report in sweep.items():
        run = report.run
        if not run or not run.environment or not report.performance:
            raise ValueError(f"Missing measurements for {setting}")
        row: Row = {
            "study": study,
            "setting": setting,
            "queries": len(report.queries),
            "depth": report.config.rerank_count,
            "recall": report.metrics.recall,
            "mrr": report.metrics.mrr,
            "ndcg": report.metrics.ndcg,
            "p50_ms": report.performance.p50_ms,
            "p95_ms": report.performance.p95_ms,
            "rerank_p95_ms": report.performance.stages["rerank"].p95_ms,
            "run": run.id,
            "git": run.environment.git_commit,
            "dirty": str(run.environment.git_dirty),
        }
        for key, reference in (("vs_hybrid", baseline), ("vs_30", sweep["k10-top30"])):
            (change,) = sdk.compare(reference, report)
            ci = change.confidence_95["ndcg"]
            row[key] = change.delta.ndcg
            row[f"{key}_low"] = ci.low
            row[f"{key}_high"] = ci.high
        rows.append(row)
    return rows


def diagnose(directory: Path, include_depths: bool = False) -> None:
    """Analyze first trials in DIRECTORY with checksum-verified BEIR corpora."""
    output = directory / "results"
    output.mkdir(exist_ok=True)
    summaries: list[Row] = []
    changes: list[Row] = []
    supplemental: list[Row] = []
    for study in TESTS:
        docs, rankings = trial(directory, study)
        groups = slices(docs, rankings["bm25"])
        for base, candidate in (
            ("bm25", "hybrid-k10"),
            ("bm25", "vector"),
            ("hybrid", "rerank"),
            ("hybrid", "hybrid-k10"),
        ):
            for group, indices in groups.items():
                summaries.append(
                    summarize(study, group, indices, rankings[base], rankings[candidate])
                )
        changes.extend(cases(study, rankings))
        if include_depths:
            sweep = depths(directory, study, rankings)
            supplemental.extend(depth_scores(study, rankings["hybrid-k10"], sweep))
    if supplemental:
        write_csv(output / "depths.csv", supplemental)
    write_csv(output / "slices.csv", summaries)
    write_csv(output / "cases.csv", changes)
