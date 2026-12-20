"""Compare query slices and export coverage changes without publishing benchmark text."""

from collections import Counter
from pathlib import Path
from statistics import fmean

import typer
from study import TESTS, Row, label, load_round, relevant_hits, reports, write_csv

from retrieval_lab import beir
from retrieval_lab.evaluation import fingerprint
from retrieval_lab.ingestion import tokenize
from retrieval_lab.models import Document, Report
from retrieval_lab.statistics import confidence_intervals

COLLECTIONS: dict[str, beir.Collection] = {"strategy-comparison": "scifact", "nfcorpus": "nfcorpus"}


def trial(directory: Path, study: str) -> tuple[list[Document], dict[str, Report]]:
    """Verify that text and labels used for analysis match every trial-one ranking."""
    documents, questions = beir.load(COLLECTIONS[study], "test")
    documents.sort(key=lambda d: d.id)
    corpus = fingerprint(documents)
    dataset = fingerprint(questions)
    rankings: dict[str, Report] = {}
    for result in load_round(directory, study, 1, []):
        for row in reports(result):
            if (
                row.corpus_sha256 != corpus
                or row.dataset_sha256 != dataset
                or [q.question for q in row.queries] != questions
            ):
                raise ValueError(f"Unexpected corpus or query set in {study}")
            rankings[label(study, row)] = row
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


def diagnose(directory: Path) -> None:
    """Analyze first trials in DIRECTORY with checksum-verified BEIR corpora."""
    output = directory / "results"
    output.mkdir(exist_ok=True)
    summaries: list[Row] = []
    changes: list[Row] = []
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
    write_csv(output / "slices.csv", summaries)
    write_csv(output / "cases.csv", changes)


if __name__ == "__main__":
    typer.run(diagnose)
