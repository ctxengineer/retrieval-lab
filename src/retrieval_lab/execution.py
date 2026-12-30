"""Compile a validated procedure into a durable execution record."""

import os
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from retrieval_lab import artifact_store, indexing
from retrieval_lab.artifacts import Artifact, IndexArtifact, Metadata, Result, procedure_id, reports
from retrieval_lab.experiments import Procedure, environment_info, prepare_inputs, run_prepared
from retrieval_lab.models import Report
from retrieval_lab.progress import Progress, silent

THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "TOKENIZERS_PARALLELISM",
)


def expected_report(
    procedure: Procedure, parent: Artifact | None, parent_configuration: int | None
) -> Report | None:
    if parent_configuration is not None and (
        not parent or not 1 <= parent_configuration <= len(parent.result.runs)
    ):
        raise ValueError("Invalid parent configuration")
    if parent:
        previous = parent.procedure
        if (previous.dataset, previous.documents) != (procedure.dataset, procedure.documents):
            raise ValueError("Use run to change the input collection")
        if previous.query_limit == procedure.query_limit and (
            not previous.query_limit or previous.seed == procedure.seed
        ):
            return reports(parent.result.runs[(parent_configuration or 1) - 1])[0]
    return None


def execute(
    procedure: Procedure,
    experiment: Path = artifact_store.DEFAULT_EXPERIMENT,
    *,
    parent: Artifact | None = None,
    parent_configuration: int | None = None,
    progress: Progress = silent,
) -> Artifact:
    """Persist one execution. Relative local inputs are relative to the experiment directory."""
    configs = procedure.configurations()
    expected = expected_report(procedure, parent, parent_configuration)
    progress("validating inputs", 0, 0)
    inputs = prepare_inputs(
        procedure, experiment, expected, previous=parent.metadata.manifest if parent else None
    )
    runs = run_prepared(procedure, configs, inputs, progress)
    progress("saving artifact", 0, 0)
    first = runs[0].run
    if first is None or first.environment is None:
        raise ValueError("Missing execution metadata")
    artifact = Artifact(
        id=uuid4().hex,
        schema_version=1,
        procedure=procedure,
        procedure_id=procedure_id(procedure),
        parent_id=parent.id if parent else None,
        parent_configuration=parent_configuration,
        result=Result(runs=runs),
        metadata=Metadata(
            created_at=first.created_at,
            manifest=inputs.manifest,
            environment=first.environment,
            threads={k: os.environ[k] for k in THREAD_VARIABLES if k in os.environ},
        ),
    )
    artifact_store.save(artifact, experiment)
    return artifact


def execute_index(
    procedure: indexing.IndexProcedure,
    experiment: Path = Path("experiments/vector-indexing"),
    *,
    parent: IndexArtifact | None = None,
) -> IndexArtifact:
    metadata = Metadata(
        created_at=datetime.now(UTC),
        environment=environment_info(),
        threads={k: os.environ[k] for k in THREAD_VARIABLES if k in os.environ},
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
