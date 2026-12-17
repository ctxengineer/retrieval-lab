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

NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Grade = Annotated[int, Field(strict=True, ge=0)]


class Document(BaseModel):
    id: NonBlank
    text: NonBlank


@dataclass(frozen=True, slots=True)
class Chunk:
    document_id: str
    index: int
    tokens: list[str]


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: NonBlank
    query: NonBlank
    relevance: dict[NonBlank, Grade]
    tags: list[NonBlank] = Field(default_factory=list)

    @field_validator("relevance")
    @classmethod
    def require_positive_grade(cls, grades: dict[str, int]) -> dict[str, int]:
        if not any(grades.values()):
            raise ValueError("at least one document must have a positive relevance grade")
        return grades


class BenchmarkConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    top_k: int = Field(default=5, gt=0)
    chunk_size: int = Field(default=256, gt=0)
    overlap: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def check_overlap(self) -> Self:
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be smaller than chunk size")
        return self


class SearchResult(BaseModel):
    document_id: str
    chunk_index: int
    score: float


class Metrics(BaseModel):
    recall: float
    mrr: float
    ndcg: float


class QueryResult(BaseModel):
    question: Question
    hits: list[SearchResult]
    metrics: Metrics


class Report(BaseModel):
    schema_version: Literal[1] = 1
    created_at: datetime
    strategy: Literal["bm25"] = "bm25"
    config: BenchmarkConfig
    corpus_sha256: str
    dataset_sha256: str
    document_count: int
    chunk_count: int
    metrics: Metrics
    queries: list[QueryResult]
