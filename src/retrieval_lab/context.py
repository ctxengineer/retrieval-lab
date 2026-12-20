"""Score the representative passages actually available to a downstream reader."""

from dataclasses import dataclass
from typing import Literal

from tokenizers import Tokenizer

from retrieval_lab.chunking import chunk_document
from retrieval_lab.models import BenchmarkConfig, Chunk, Document, SearchResult
from retrieval_lab.vector import ENCODER, ENCODER_REVISION


@dataclass(frozen=True, slots=True)
class EvidenceSpan:
    """Half-open character range from the first to last required sentence in one document."""

    start: int
    end: int


type Evidence = dict[str, list[EvidenceSpan]]
type ContextFailure = Literal["document_miss", "incomplete_chunk", "budget_loss"]
type Outcome = ContextFailure | Literal["covered"]
type AnswerOutcome = ContextFailure | Literal["incorrect_answer", "citation_miss", "passed"]


@dataclass(frozen=True, slots=True)
class ContextScore:
    outcome: Outcome
    tokens: int
    passages: tuple[Chunk, ...]
    evidence_documents: frozenset[str]
    precision: float
    recall: float

    def assess_answer(self, *, correct: bool, citations: set[str]) -> AnswerOutcome:
        """Audit an independently graded single-claim answer and its cited document IDs."""
        if self.outcome != "covered":
            return self.outcome
        if not correct:
            return "incorrect_answer"
        if not citations or not citations.issubset(self.evidence_documents):
            return "citation_miss"
        return "passed"


class ContextEvaluator:
    """Replay a ranked prefix with a shared WordPiece budget, clipping its last passage."""

    def __init__(self, documents: list[Document], config: BenchmarkConfig) -> None:
        self._lengths = {d.id: len(d.text) for d in documents}
        self._chunks = {
            (c.document_id, c.index): c for d in documents for c in chunk_document(d, config)
        }
        self._top_k = config.top_k
        self._tokenizer = Tokenizer.from_pretrained(ENCODER, revision=ENCODER_REVISION)
        self._tokenizer.no_padding()
        self._tokenizer.no_truncation()
        self._ends: dict[tuple[str, int], list[int]] = {}

    def score(
        self, hits: list[SearchResult], evidence: Evidence, *, max_tokens: int | None = None
    ) -> ContextScore:
        """Award one hit per document if any complete alternative rationale survives."""
        if max_tokens is not None and max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if len(hits) > self._top_k or len({hit.document_id for hit in hits}) != len(hits):
            raise ValueError("Expected at most top_k distinct documents")
        if not evidence:
            raise ValueError("Evidence judgments are required")
        for doc, alternatives in evidence.items():
            if not alternatives or any(
                not 0 <= s.start < s.end <= self._lengths.get(doc, 0) for s in alternatives
            ):
                raise ValueError(f"Missing or invalid evidence span for {doc}")

        passages: list[Chunk] = []
        covered: set[str] = set()
        tokens = 0
        matched = complete = False
        for hit in hits:
            key = (hit.document_id, hit.chunk_index)
            chunk = self._chunks.get(key)
            if chunk is None:
                raise ValueError(f"Unknown chunk {key}")
            alternatives = evidence.get(hit.document_id, [])
            matched |= bool(alternatives)
            required = [
                s.end - chunk.start
                for s in alternatives
                if chunk.start <= s.start and s.end <= chunk.start + len(chunk.text)
            ]
            complete |= bool(required)
            if max_tokens == tokens:
                continue  # Keep checking unbudgeted hits for failure attribution.
            if key not in self._ends:
                encoding = self._tokenizer.encode(chunk.text, add_special_tokens=False)
                self._ends[key] = [end for _, end in encoding.offsets]
            ends = self._ends[key]
            take = len(ends) if max_tokens is None else min(len(ends), max_tokens - tokens)
            if take:
                tokens += take
                end = len(chunk.text) if take == len(ends) else ends[take - 1]
                passages.append(Chunk(hit.document_id, chunk.index, chunk.text[:end], chunk.start))
                if any(stop <= end for stop in required):
                    covered.add(hit.document_id)

        outcome: Outcome = "covered"
        if not matched:
            outcome = "document_miss"
        elif not complete:
            outcome = "incomplete_chunk"
        elif not covered:
            outcome = "budget_loss"
        return ContextScore(
            outcome=outcome,
            tokens=tokens,
            passages=tuple(passages),
            evidence_documents=frozenset(covered),
            precision=len(covered) / len(passages) if passages else 0.0,
            recall=len(covered) / len(evidence),
        )
