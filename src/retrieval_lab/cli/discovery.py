"""Discover commands, parameters and schemas."""

from typing import Annotated, Literal

import typer
from pydantic import TypeAdapter

from retrieval_lab import artifact_store, beir, parameters, sdk
from retrieval_lab.cli.procedures import PROCEDURE_INPUT
from retrieval_lab.command import emit
from retrieval_lab.ingestion import DocumentRecord
from retrieval_lab.manifest import DatasetManifest, Provenance
from retrieval_lab.models import Question


def discover(
    subject: Annotated[
        Literal["datasets", "strategies", "metrics", "experiments", "parameters"], typer.Argument()
    ],
    json: bool = False,
) -> None:
    """Discover available names. Use describe NAME for metrics, strategies and parameters."""
    options: dict[str, object] = {
        "datasets": beir.datasets(),
        "parameters": parameters.names(),
        "strategies": list(parameters.STRATEGIES),
        "metrics": list(parameters.METRICS),
        "experiments": [str(p) for p in artifact_store.experiments()],
    }
    emit(options[subject], json)


def describe(parameter: str, json: bool = False) -> None:
    """Explain a metric, strategy or parameter. Try describe hybrid or describe recall."""
    emit(parameters.describe(parameter), json)


def schema(
    subject: Annotated[
        Literal[
            "procedure", "result", "artifact", "document", "question", "manifest", "provenance"
        ],
        typer.Argument(),
    ],
    json: bool = False,
) -> None:
    """Print the version-matched JSON Schema for a public contract."""
    if subject == "manifest":
        data = DatasetManifest.model_json_schema()
    elif subject == "provenance":
        data = Provenance.model_json_schema()
    elif subject == "document":
        data = DocumentRecord.model_json_schema()
        data["examples"] = [{"id": "70402", "text": "Why is quicksort better than mergesort?"}]
    elif subject == "question":
        data = Question.model_json_schema()
        data["examples"] = [
            {"id": "q1", "query": "Quick sort vs merge sort", "relevance": {"70402": 1}}
        ]
    elif subject == "procedure":
        data = PROCEDURE_INPUT.json_schema()
    elif subject == "result":
        data = TypeAdapter(sdk.ArtifactResult | sdk.IndexResult).json_schema()
    else:
        data = TypeAdapter(sdk.AnyArtifact).json_schema()
    emit(data, json)
