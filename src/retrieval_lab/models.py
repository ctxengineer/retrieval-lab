"""Data contracts shared by ingestion, retrieval and evaluation."""

from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from retrieval_lab.errors import ConfigurationError

NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Grade = Annotated[int, Field(strict=True, ge=0)]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class Document(BaseModel):
    id: NonBlank
    text: NonBlank
    section_starts: list[int] = Field(default_factory=list[int])


@dataclass(frozen=True, slots=True)
class Chunk:
    document_id: str
    index: int
    text: str
    start: int


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: NonBlank
    query: NonBlank
    relevance: dict[NonBlank, Grade] = Field(
        min_length=1,
        description="Map document IDs to integer grades. At least one grade must be positive.",
    )
    tags: list[NonBlank] = Field(default_factory=list)

    @field_validator("relevance")
    @classmethod
    def require_positive_grade(cls, grades: dict[str, int]) -> dict[str, int]:
        if not any(grades.values()):
            raise ValueError("at least one document must have a positive relevance grade")
        return grades


Chunking = Literal["fixed", "recursive", "section"]
Strategy = Literal["bm25", "vector", "hybrid", "rerank"]


class ParameterRangeError(ConfigurationError):
    def __init__(self, field: str, value: int, low: int, high: int) -> None:
        self.field, self.value, self.bounds = field, value, (low, high)
        super().__init__(f"{field}={value} must be between {low} and {high}")


class BenchmarkParameters(BaseModel):
    """Individual field constraints shared by procedures and their resolved settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    top_k: int = Field(default=5, gt=0)
    chunking: Chunking = "fixed"
    chunk_size: int = Field(default=256, gt=0)
    overlap: int = Field(default=0, ge=0)
    candidate_count: int = Field(default=50, gt=0)
    rerank_count: int = Field(default=30, gt=0)
    rrf_k: int = Field(default=60, ge=0)
    bm25_k1: float = Field(default=1.5, gt=0, allow_inf_nan=False)
    bm25_b: float = Field(default=0.75, ge=0, le=1)
    seed: int = Field(default=42, ge=0)
    bootstrap_samples: int = Field(default=2000, ge=100)
    hourly_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    embedding_usd_per_million: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class BenchmarkConfig(BenchmarkParameters):
    """One configuration, with cross-field constraints checked after sweep expansion."""

    @model_validator(mode="after")
    def check_overlap(self) -> Self:
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be smaller than chunk size")
        return self

    def validate_for(self, strategies: list[Strategy]) -> None:
        if not strategies or len(set(strategies)) != len(strategies):
            raise ConfigurationError("Choose at least one strategy, with no duplicates")
        if {"hybrid", "rerank"}.intersection(strategies) and self.candidate_count < self.top_k:
            raise ConfigurationError("candidate_count must be at least top_k")
        if "rerank" in strategies and not self.top_k <= self.rerank_count <= self.candidate_count:
            raise ParameterRangeError(
                "rerank_count", self.rerank_count, self.top_k, self.candidate_count
            )


class SearchResult(BaseModel):
    document_id: str
    chunk_index: int
    score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None
    hybrid_rank: int | None = None
    bm25_score: float | None = None
    vector_score: float | None = None


class Metrics(BaseModel):
    recall: float
    mrr: float
    ndcg: float


class Interval(BaseModel):
    low: float
    high: float


class RunSummary(BaseModel):
    id: str
    name: str
    created_at: datetime
    strategies: list[Strategy]
    config: BenchmarkConfig


class Environment(BaseModel):
    system: str
    machine: str
    logical_cpus: int | None
    python: str
    versions: dict[str, str]
    code_sha256: Digest | None = None
    git_commit: str | None = None
    git_dirty: bool | None = None


class RunInfo(RunSummary):
    environment: Environment | None = None
    dataset: str | None = None
    query_limit: int | None = None
    sampling_seed: int | None = None
    elapsed_s: float
    cpu_s: float
    process_peak_rss_mib: float | None = None
    embedding_tokens: int
    compute_usd: float | None = None
    embedding_usd: float | None = None


class ModelStats(BaseModel):
    model: str
    revision: str
    device: str
    load_ms: float


class EmbeddingStats(ModelStats):
    encoded: int
    cached: int
    index_tokens: int = 0
    query_tokens: int = 0


class Latency(BaseModel):
    p50_ms: float
    p95_ms: float


class Performance(Latency):
    index_ms: float
    embeddings: EmbeddingStats | None = None
    reranker: ModelStats | None = None
    stages: dict[str, Latency] = Field(default_factory=dict)


class StageRank(BaseModel):
    status: Literal["ranked", "outside_pool", "outside_cutoff"]
    depth: int
    rank: int | None = None
    score: float | None = None


class QueryResult(BaseModel):
    relevant_stages: dict[str, dict[str, StageRank]] | None = None
    question: Question
    hits: list[SearchResult]
    metrics: Metrics
    latency_ms: float | None = None
    stage_ms: dict[str, float] = Field(default_factory=dict)


class Report(BaseModel):
    schema_version: Literal[1] = 1
    created_at: datetime
    strategy: Strategy
    config: BenchmarkConfig
    corpus_sha256: str
    dataset_sha256: str
    document_count: int
    chunk_count: int
    metrics: Metrics
    queries: list[QueryResult]
    performance: Performance | None = None
    confidence_95: dict[str, Interval] | None = None
    run: RunInfo | None = None


class Comparison(BaseModel):
    schema_version: Literal[2] = 2
    reports: list[Report] = Field(min_length=1)
    run: RunInfo | None = None
