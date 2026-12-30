"""Compile a validated procedure into a durable execution record."""

import os
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from retrieval_lab import artifact_store, indexing
from retrieval_lab.artifacts import Artifact, IndexArtifact, Metadata, Result, procedure_id, reports
from retrieval_lab.experiments import Procedure, environment_info, run_experiment

THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "TOKENIZERS_PARALLELISM",
)


def execute(
    procedure: Procedure,
    experiment: Path = artifact_store.DEFAULT_EXPERIMENT,
    *,
    parent: Artifact | None = None,
) -> Artifact:
    """Persist one execution. Relative local inputs are relative to the experiment directory."""
    configs = procedure.configurations()
    expected = None
    if parent:
        previous = parent.procedure
        if (previous.dataset, previous.documents) != (procedure.dataset, procedure.documents):
            raise ValueError("Use run to change the input collection")
        if previous.query_limit == procedure.query_limit and (
            not previous.query_limit or previous.seed == procedure.seed
        ):
            expected = reports(parent.result.runs[0])[0]
    runs = run_experiment(procedure, configs, root=experiment, expected=expected)
    first = runs[0].run
    if first is None or first.environment is None:
        raise ValueError("Missing execution metadata")
    artifact = Artifact(
        id=uuid4().hex,
        schema_version=1,
        procedure=procedure,
        procedure_id=procedure_id(procedure),
        parent_id=parent.id if parent else None,
        result=Result(runs=runs),
        metadata=Metadata(
            created_at=first.created_at,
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
