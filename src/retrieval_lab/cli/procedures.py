"""Procedure input contracts shared by CLI commands."""

import os
from pathlib import Path
from typing import Annotated

from pydantic import BeforeValidator, Field, JsonValue, TypeAdapter

from retrieval_lab import sdk
from retrieval_lab.ingestion import default_documents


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
