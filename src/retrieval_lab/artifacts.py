"""Versioned execution records. A procedure describes the work, an ID identifies one attempt."""

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

from retrieval_lab.errors import ArtifactError
from retrieval_lab.experiments import Procedure
from retrieval_lab.exports import Result as Run
from retrieval_lab.indexing import IndexProcedure, IndexResult
from retrieval_lab.manifest import DatasetManifest
from retrieval_lab.models import Comparison, Digest, Environment, Report, RunSummary

ExecutionId = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]


def procedure_id(procedure: BaseModel) -> str:
    canonical = json.dumps(
        procedure.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def reports(run: Run) -> list[Report]:
    return run.reports if isinstance(run, Comparison) else [run]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Result(Record):
    runs: list[Run] = Field(min_length=1)


class Metadata(Record):
    created_at: datetime
    environment: Environment
    threads: dict[str, str]


class RetrievalMetadata(Metadata):
    manifest: DatasetManifest
    source_sha256: Digest | None = None
    omitted_queries: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def verify_summary(self) -> Self:
        if (self.source_sha256 is None) != (self.omitted_queries is None):
            raise ValueError("Published summaries require a source digest and omitted query count")
        if self.omitted_queries and self.omitted_queries != self.manifest.selected_count:
            raise ValueError("Omitted query count differs from the manifest")
        return self


class Execution[Spec: BaseModel, Data: BaseModel, Meta: Metadata](Record):
    schema_version: Literal[2]
    id: ExecutionId
    parent_id: ExecutionId | None = None
    procedure_id: str
    procedure: Spec
    result: Data
    metadata: Meta

    @model_validator(mode="after")
    def verify(self) -> Self:
        if self.procedure_id != procedure_id(self.procedure):
            raise ValueError("Procedure fingerprint mismatch")
        if self.parent_id == self.id:
            raise ValueError("An artifact cannot be its own parent")
        return self

    @property
    def ref(self) -> str:
        return f"@{self.id[:8]}"


class RetrievalExecution[Data: BaseModel](Execution[Procedure, Data, RetrievalMetadata]):
    parent_configuration: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def verify_parent(self) -> Self:
        if self.parent_configuration and not self.parent_id:
            raise ValueError("A parent configuration requires a parent ID")
        return self


class Artifact(RetrievalExecution[Result]):
    @model_validator(mode="after")
    def verify_runs(self) -> Self:
        configs = self.procedure.configurations()
        for config, run in zip(configs, self.result.runs, strict=True):
            rows = reports(run)
            data = self.metadata.manifest
            if (
                data.dataset != self.procedure.dataset
                or data.documents != self.procedure.documents
                or any(
                    r.corpus_sha256 != data.corpus_sha256
                    or r.dataset_sha256 != data.dataset_sha256
                    or r.document_count != data.document_count
                    or len(r.queries) + (self.metadata.omitted_queries or 0) != data.selected_count
                    for r in rows
                )
            ):
                raise ValueError("Stored results do not match the dataset manifest")
            if any((not r.queries) != (self.metadata.omitted_queries is not None) for r in rows):
                raise ValueError("Inconsistent query detail for this artifact")
            if (
                run.run is None
                or run.run.environment != self.metadata.environment
                or run.run.config != config
                or run.run.strategies != self.procedure.strategies
                or run.run.query_limit != self.procedure.query_limit
                or [r.strategy for r in rows] != self.procedure.strategies
                or any(r.config != config for r in rows)
            ):
                raise ValueError("Stored results do not match the procedure")
        return self


class IndexArtifact(Execution[IndexProcedure, IndexResult, Metadata]):
    @model_validator(mode="after")
    def verify_measurements(self) -> Self:
        p = self.procedure
        if any(
            (r.rows, r.queries, r.seed, r.k, r.dimensions)
            != (p.rows, p.queries, p.seed, p.k, p.dimensions)
            or r.clients not in (1, p.clients)
            or (p.skip_hnsw and r.method == "hnsw")
            for r in self.result.measurements
        ):
            raise ValueError("Index measurements do not match procedure")
        return self


type AnyArtifact = Artifact | IndexArtifact


class _RunHeader(BaseModel):
    # Pydantic skips the rankings, labels and per-query measurements during JSON decoding.
    run: RunSummary


class _RunHeaders(Record):
    runs: list[_RunHeader] = Field(min_length=1)


type HistoryArtifact = RetrievalExecution[_RunHeaders] | IndexArtifact
ARTIFACT = TypeAdapter(AnyArtifact)
HISTORY = TypeAdapter(HistoryArtifact)


def load_artifact(path: Path) -> AnyArtifact:
    return parse_record(path.read_bytes(), ARTIFACT)


def parse_record[T](data: bytes, adapter: TypeAdapter[T]) -> T:
    try:
        return adapter.validate_json(data)
    except ValidationError as exc:
        error = exc.errors(include_input=False, include_url=False)[0]
        # Keep the failing field without leaking Pydantic's internal union names.
        location = error["loc"]
        field = f" ({location[-1]})" if location else ""
        raise ArtifactError(f"Invalid artifact{field}: {error['msg']}") from exc


def retrieval_results(artifact: AnyArtifact) -> list[Run]:
    if isinstance(artifact, IndexArtifact):
        raise ValueError("Index results require get metrics or get result")
    if artifact.metadata.omitted_queries:
        raise ValueError("Published summary omits queries. Replay first for query-level analysis.")
    return artifact.result.runs


def load_results(path: Path) -> list[Run]:
    return load_with_ref(path)[1]


def load_with_ref(path: Path) -> tuple[str | None, list[Run]]:
    """Read an execution artifact or a JSON export produced by report."""
    data = path.read_bytes()
    if data.lstrip().startswith(b"["):
        return None, parse_record(data, TypeAdapter(Annotated[list[Run], Field(min_length=1)]))
    result = parse_record(data, TypeAdapter(AnyArtifact | Run))
    if isinstance(result, (Artifact, IndexArtifact)):
        return result.ref, retrieval_results(result)
    return None, [result]
