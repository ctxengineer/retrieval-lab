"""Procedure input contracts shared by CLI commands."""

import os
from pathlib import Path
from typing import Annotated

import typer
from pydantic import BeforeValidator, Field, JsonValue, TypeAdapter

from retrieval_lab import sdk
from retrieval_lab.ingestion import default_documents
from retrieval_lab.models import Chunking
from retrieval_lab.parameters import PARAMETERS

NameOption = Annotated[str | None, typer.Option(help=PARAMETERS["name"].description)]
StrategiesOption = Annotated[
    str | None, typer.Option(help="Comma-separated bm25,vector,hybrid,rerank.")
]
QueryLimitOption = Annotated[int | None, typer.Option(help=PARAMETERS["query_limit"].description)]
TopKOption = Annotated[int | None, typer.Option(help=PARAMETERS["top_k"].description)]
ChunkingOption = Annotated[Chunking | None, typer.Option(help=PARAMETERS["chunking"].description)]
ChunkSizeOption = Annotated[int | None, typer.Option(help=PARAMETERS["chunk_size"].description)]
OverlapOption = Annotated[int | None, typer.Option(help=PARAMETERS["overlap"].description)]
CandidateCountOption = Annotated[
    int | None, typer.Option(help=PARAMETERS["candidate_count"].description)
]
RerankCountOption = Annotated[int | None, typer.Option(help=PARAMETERS["rerank_count"].description)]
RrfKOption = Annotated[int | None, typer.Option(help=PARAMETERS["rrf_k"].description)]
Bm25K1Option = Annotated[float | None, typer.Option(help=PARAMETERS["bm25_k1"].description)]
Bm25BOption = Annotated[float | None, typer.Option(help=PARAMETERS["bm25_b"].description)]
HourlyUsdOption = Annotated[float | None, typer.Option(help=PARAMETERS["hourly_usd"].description)]
EmbeddingUsdOption = Annotated[
    float | None, typer.Option(help=PARAMETERS["embedding_usd_per_million"].description)
]


def _default_run(data: JsonValue) -> JsonValue:
    # Older retrieval recipes specified a dataset without an explicit command.
    if isinstance(data, dict) and "dataset" in data and "command" not in data:
        return {**data, "command": "run"}
    return data


# The discriminator requires an explicit index command even though the SDK constructor
# supplies it implicitly. Reflect this constraint in the CLI's procedure schema too.
_IndexInput = Annotated[sdk.IndexProcedure, Field(json_schema_extra={"required": ["command"]})]
_ProcedureInput = Annotated[
    sdk.Procedure | _IndexInput, Field(discriminator="command"), BeforeValidator(_default_run)
]
PROCEDURE_INPUT = TypeAdapter(_ProcedureInput)


def supplied_options(ctx: typer.Context, strategies: str | None) -> dict[str, object]:
    """Let the procedure or its baseline supply defaults for omitted flags."""
    fields = (set(sdk.Procedure.model_fields) | set(sdk.IndexProcedure.model_fields)) - {
        "command",
        "sweep",
        "dataset",
        "strategies",
    }
    options = {
        key: value for key, value in ctx.params.items() if key in fields and value is not None
    }
    if strategies is not None:
        options["strategies"] = [s.strip() for s in strategies.split(",")]
    return options


def override(original: sdk.Procedure, options: dict[str, object]) -> sdk.Procedure:
    # An explicit value fixes that dimension instead of silently losing to a sweep.
    sweep = {key: values for key, values in original.sweep.items() if key not in options}
    return sdk.Procedure.model_validate(original.model_dump() | {"sweep": sweep} | options)


def directory_procedure(root: Path, options: dict[str, object]) -> sdk.Procedure:
    """Resolve local defaults and baseline paths identically for validate and run."""
    if isinstance(documents := options.get("documents"), str | Path):
        options = options | {"documents": os.path.relpath(documents, root)}
    baseline = root / "results" / "baseline.json"
    if baseline.is_file():
        record = sdk.load_artifact(baseline)
        if not isinstance(record, sdk.Artifact):
            raise ValueError("Expected a retrieval baseline")
        return override(record.procedure, options)
    defaults = {
        "dataset": "questions.jsonl",
        "documents": default_documents(root),
        "name": root.resolve().name,
    }
    return sdk.Procedure.model_validate(defaults | options)
