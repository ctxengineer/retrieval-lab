"""Recover committed configurations without replaying their measurements."""

from math import prod
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from retrieval_lab import artifact_store, storage
from retrieval_lab.artifacts import (
    Artifact,
    ExecutionId,
    Result,
    RetrievalMetadata,
    load_artifact,
    procedure_id,
)
from retrieval_lab.errors import ArtifactError
from retrieval_lab.experiments import Procedure
from retrieval_lab.exports import Result as Run
from retrieval_lab.manifest import DatasetManifest
from retrieval_lab.models import Environment


class Checkpoint(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: ExecutionId
    experiment: Path
    procedure: Procedure
    parent_id: ExecutionId | None
    parent_configuration: int | None
    manifest: DatasetManifest
    environment: Environment
    threads: dict[str, str]
    run_ids: list[str] = Field(default_factory=list)

    @property
    def total(self) -> int:
        return prod(len(values) for values in self.procedure.sweep.values())

    @property
    def state(self) -> Literal["partial", "ready_to_publish"]:
        return "ready_to_publish" if len(self.run_ids) == self.total else "partial"

    def record(self, result: Run) -> None:
        if result.run is None:
            raise ArtifactError("Missing execution metadata")
        self.run_ids.append(result.run.id)
        with storage.workspace() as connection:
            storage.save_report(connection, result)
            storage.checkpoint(connection, self.id, len(self.run_ids), self.model_dump(mode="json"))

    def publish(self, runs: list[Run]) -> Artifact:
        first = runs[0].run
        if first is None:
            raise ArtifactError("Missing execution metadata")
        artifact = Artifact(
            id=self.id,
            schema_version=2,
            procedure=self.procedure,
            procedure_id=procedure_id(self.procedure),
            parent_id=self.parent_id,
            parent_configuration=self.parent_configuration,
            result=Result(runs=runs),
            metadata=RetrievalMetadata(
                created_at=first.created_at,
                manifest=self.manifest,
                environment=self.environment,
                threads=self.threads,
            ),
        )
        try:
            artifact_store.save(artifact, self.experiment)
        except OSError as exc:
            # A prior attempt may have linked the file just before losing the connection.
            path = self.experiment / "results" / f"{self.id}.json"
            if not isinstance(exc, FileExistsError) or not path.is_file():
                raise ArtifactError(
                    f"Publication failed. Use 'resume {self.id}' after fixing {exc}"
                ) from exc
            if load_artifact(path) != artifact:
                raise ArtifactError(
                    f"Refusing to overwrite a different artifact at {path}"
                ) from None
        with storage.workspace() as connection:
            storage.finish_execution(connection, self.id)
        return artifact


def pending() -> list[Checkpoint]:
    with storage.workspace() as connection:
        return [Checkpoint.model_validate(row) for row in storage.pending_records(connection)]


def restore(identifier: str) -> tuple[Checkpoint, list[Run]]:
    with storage.workspace() as connection:
        rows = storage.pending_records(connection, identifier)
        if not rows:
            raise ArtifactError(f"Unknown pending execution {identifier}. See 'pending'.")
        checkpoint = Checkpoint.model_validate(rows[0])
        return checkpoint, storage.completed_runs(connection, checkpoint.run_ids)
