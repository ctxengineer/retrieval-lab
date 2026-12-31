"""Compile a validated procedure into a durable execution record."""

import os
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from retrieval_lab import artifact_store, indexing
from retrieval_lab.artifacts import Artifact, IndexArtifact, Metadata, procedure_id, reports
from retrieval_lab.errors import ArtifactError
from retrieval_lab.experiments import (
    Prepared,
    Procedure,
    environment_info,
    prepare_inputs,
    run_prepared,
)
from retrieval_lab.exports import Result as Run
from retrieval_lab.models import Document
from retrieval_lab.progress import Progress, silent
from retrieval_lab.recovery import Checkpoint, restore

THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "TOKENIZERS_PARALLELISM",
)


def _threads() -> dict[str, str]:
    return {k: os.environ[k] for k in THREAD_VARIABLES if k in os.environ}


def prepare_execution(
    procedure: Procedure,
    experiment: Path,
    parent: Artifact | None,
    parent_configuration: int | None,
    *,
    cached_archive: Path | None = None,
    workspace: list[Document] | None = None,
) -> Prepared:
    """Apply the same replay constraints to preflight and execution."""
    if parent_configuration is not None and (
        not parent or not 1 <= parent_configuration <= len(parent.result.runs)
    ):
        raise ValueError("Invalid parent configuration")
    expected = None
    resampling = False
    if parent:
        previous = parent.procedure
        if (previous.dataset, previous.documents) != (procedure.dataset, procedure.documents):
            raise ValueError("Use run to change the input collection")
        expected = reports(parent.result.runs[(parent_configuration or 1) - 1])[0]
        resampling = previous.query_limit != procedure.query_limit or (
            previous.query_limit is not None and previous.seed != procedure.seed
        )
    return prepare_inputs(
        procedure,
        experiment,
        expected,
        resampling=resampling,
        previous=parent.metadata.manifest if parent else None,
        cached_archive=cached_archive,
        workspace=workspace,
    )


def execute(
    procedure: Procedure,
    experiment: Path = artifact_store.DEFAULT_EXPERIMENT,
    *,
    parent: Artifact | None = None,
    parent_configuration: int | None = None,
    progress: Progress = silent,
) -> Artifact:
    """Persist one execution. Relative local inputs are relative to the experiment directory."""
    procedure.configurations()
    progress("validating inputs", 0, 0)
    inputs = prepare_execution(procedure, experiment, parent, parent_configuration)
    checkpoint = Checkpoint(
        id=uuid4().hex,
        experiment=experiment.resolve(),
        procedure=procedure,
        parent_id=parent.id if parent else None,
        parent_configuration=parent_configuration,
        manifest=inputs.manifest,
        environment=environment_info(),
        threads=_threads(),
    )
    return _complete(checkpoint, inputs, [], progress)


def resume_execution(identifier: str, progress: Progress) -> tuple[Path, Artifact]:
    """Resume a retrieval execution from its last committed configuration."""
    checkpoint, runs = restore(identifier)
    if checkpoint.state == "ready_to_publish":
        return checkpoint.experiment, checkpoint.publish(runs)
    environment = environment_info()
    if checkpoint.environment.code_sha256 is None:
        raise ArtifactError("Checkpoint lacks a source fingerprint. Start a new run.")
    if environment.code_sha256 != checkpoint.environment.code_sha256:
        raise ArtifactError("Execution code changed. Restore the original code or start a new run.")
    if environment != checkpoint.environment or _threads() != checkpoint.threads:
        raise ArtifactError("Execution environment changed. Restore it or start a new run.")
    progress("validating inputs", 0, 0)
    inputs = prepare_inputs(checkpoint.procedure, checkpoint.experiment)
    if inputs.manifest != checkpoint.manifest:
        raise ArtifactError("Execution inputs changed. Restore them or start a new run.")
    return checkpoint.experiment, _complete(checkpoint, inputs, runs, progress)


def _complete(
    checkpoint: Checkpoint, inputs: Prepared, runs: list[Run], progress: Progress
) -> Artifact:
    procedure = checkpoint.procedure
    for result in run_prepared(
        procedure,
        procedure.configurations(),
        inputs,
        progress,
        completed=len(runs),
        environment=checkpoint.environment,
    ):
        checkpoint.record(result)
        runs.append(result)
    progress("saving artifact", 0, 0)
    return checkpoint.publish(runs)


def execute_index(
    procedure: indexing.IndexProcedure,
    experiment: Path = Path("experiments/vector-indexing"),
    *,
    parent: IndexArtifact | None = None,
) -> IndexArtifact:
    metadata = Metadata(
        created_at=datetime.now(UTC),
        environment=environment_info(),
        threads=_threads(),
    )
    artifact = IndexArtifact(
        id=uuid4().hex,
        schema_version=1,
        procedure=procedure,
        procedure_id=procedure_id(procedure),
        parent_id=parent.id if parent else None,
        result=indexing.benchmark(procedure),
        metadata=metadata,
    )
    artifact_store.save(artifact, experiment)
    return artifact
