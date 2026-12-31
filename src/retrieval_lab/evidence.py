"""Measure complete SciFact rationales in the passages selected by archived rankings."""

import re
from collections.abc import Iterator
from pathlib import Path
from statistics import fmean
from tarfile import TarFile

from pydantic import BaseModel, Field

from retrieval_lab import beir, sdk
from retrieval_lab.context import ContextScore, Evidence
from retrieval_lab.diagnostics import depths, trial
from retrieval_lab.models import Document, Report
from retrieval_lab.study import Row
from retrieval_lab.study_reports import write_csv

URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
SHA256 = "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be"


class Abstract(BaseModel):
    doc_id: int
    title: str
    abstract: list[str]

    def spans(self, text: str) -> list[sdk.EvidenceSpan]:
        # BEIR folds whitespace between sentences. Align by word position, never substring.
        if " ".join([self.title, *self.abstract]).split() != text.split():
            raise ValueError(f"Unaligned SciFact abstract {self.doc_id}")
        words = list(re.finditer(r"\S+", text))
        index = len(self.title.split())
        spans: list[sdk.EvidenceSpan] = []
        for sentence in self.abstract:
            count = len(sentence.split())
            if not count:
                raise ValueError(f"Blank sentence in abstract {self.doc_id}")
            spans.append(sdk.EvidenceSpan(words[index].start(), words[index + count - 1].end()))
            index += count
        return spans


class Rationale(BaseModel):
    sentences: list[int] = Field(min_length=1)


class Claim(BaseModel):
    id: int
    claim: str
    evidence: dict[str, list[Rationale]]


def records[T: BaseModel](archive: TarFile, name: str, model: type[T]) -> Iterator[T]:
    stream = archive.extractfile(f"data/{name}.jsonl")
    if stream is None:
        raise ValueError(f"Missing {name}")
    with stream:
        for line in stream:
            yield model.model_validate_json(line)


def judgments(documents: list[Document], report: Report) -> dict[str, Evidence]:
    path = beir.verified_download(URL, "scifact-evidence.tar.gz", SHA256)
    with TarFile.open(path, "r:gz") as archive:
        claims = {str(c.id): c for c in records(archive, "claims_dev", Claim)}
        corpus = {str(a.doc_id): a for a in records(archive, "corpus", Abstract)}
    texts = {d.id: d.text for d in documents}
    labels: dict[str, Evidence] = {}
    for result in report.queries:
        q = result.question
        claim = claims[q.id]
        if claim.claim != q.query or not claim.evidence.keys() <= q.relevance.keys():
            raise ValueError(f"Misaligned SciFact claim {q.id}")
        if not claim.evidence:
            continue
        labels[q.id] = {}
        for doc, alternatives in claim.evidence.items():
            spans = corpus[doc].spans(texts[doc])
            labels[q.id][doc] = [
                sdk.EvidenceSpan(spans[min(r.sentences)].start, spans[max(r.sentences)].end)
                for r in alternatives
            ]
    return labels


def summarize(
    setting: str, budget: int | None, scores: list[ContextScore], reference: list[ContextScore]
) -> Row:
    outcomes = [s.outcome for s in scores]
    flips = [
        int(s.outcome == "covered") - int(b.outcome == "covered")
        for s, b in zip(scores, reference, strict=True)
    ]
    return {
        "setting": setting,
        "budget": budget or "full",
        "queries": len(scores),
        "mean_tokens": fmean(s.tokens for s in scores),
        "context_precision": fmean(s.precision for s in scores),
        "context_recall": fmean(s.recall for s in scores),
        "document_miss": outcomes.count("document_miss"),
        "incomplete_chunk": outcomes.count("incomplete_chunk"),
        "budget_loss": outcomes.count("budget_loss"),
        "covered": outcomes.count("covered"),
        "gained_vs_k10": flips.count(1),
        "lost_vs_k10": flips.count(-1),
    }


def evaluate(directory: Path, include_depths: bool = False) -> None:
    """Replay SciFact test rankings from DIRECTORY using SciFact development rationales."""
    docs, rankings = trial(directory, "strategy-comparison")
    if include_depths:
        rankings.update(depths(directory, "strategy-comparison", rankings))
    baseline = rankings["hybrid-k10"]
    labels = judgments(docs, baseline)
    evaluator = sdk.ContextEvaluator(docs, baseline.config)
    rows: list[Row] = []
    for budget in (256, 512, 1024, None):
        scores = {
            setting: [
                evaluator.score(q.hits, labels[q.question.id], max_tokens=budget)
                for q in report.queries
                if q.question.id in labels
            ]
            for setting, report in rankings.items()
        }
        for setting, results in scores.items():
            rows.append(summarize(setting, budget, results, scores["hybrid-k10"]))
    output = directory / "results"
    output.mkdir(exist_ok=True)
    write_csv(output / "context.csv", rows)
