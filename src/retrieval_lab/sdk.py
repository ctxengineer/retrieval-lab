"""Typed procedures, persistent execution and offline evaluation of saved results."""

from pathlib import Path

from retrieval_lab.artifacts import (
    AnyArtifact,
    Artifact,
    IndexArtifact,
    Metadata,
    Procedure,
    RetrievalMetadata,
    load_artifact,
    load_results,
)
from retrieval_lab.artifacts import Result as ArtifactResult
from retrieval_lab.context import ContextEvaluator, EvidenceSpan
from retrieval_lab.execution import execute, execute_index, resume_execution
from retrieval_lab.experiments import Experiment, run_experiment
from retrieval_lab.exports import Result, export
from retrieval_lab.indexing import IndexProcedure, IndexResult
from retrieval_lab.iteration import diff, summarize, summarize_configuration
from retrieval_lab.progress import Progress, silent
from retrieval_lab.recovery import pending
from retrieval_lab.regression import Thresholds, check
from retrieval_lab.statistics import compare, compare_queries
from retrieval_lab.verification import verify

__all__ = [
    "AnyArtifact",
    "Artifact",
    "ArtifactResult",
    "ContextEvaluator",
    "EvidenceSpan",
    "Experiment",
    "IndexArtifact",
    "IndexProcedure",
    "IndexResult",
    "Metadata",
    "Procedure",
    "RetrievalMetadata",
    "Thresholds",
    "check",
    "compare",
    "compare_queries",
    "diff",
    "execute",
    "execute_index",
    "export",
    "load",
    "load_artifact",
    "pending",
    "resume",
    "run",
    "summarize",
    "summarize_configuration",
    "verify",
]


def run(experiment: Procedure) -> list[Result]:
    """Evaluate a procedure in the current working directory without writing an artifact."""
    return run_experiment(experiment, experiment.configurations())


def resume(identifier: str, *, progress: Progress = silent) -> Artifact:
    """Resume a pending retrieval execution by full ID."""
    return resume_execution(identifier, progress)[1]


def load(path: str | Path) -> list[Result]:
    """Read a single result, a strategy comparison or a sweep from a JSON file."""
    return load_results(Path(path))
