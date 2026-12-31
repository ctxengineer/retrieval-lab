"""Initialize and validate experiments, ingest documents and cache BEIR data."""

import os
from pathlib import Path
from typing import Annotated

import typer

from retrieval_lab import beir, storage
from retrieval_lab.cli.procedures import directory_procedure
from retrieval_lab.command import emit
from retrieval_lab.experiments import init_experiment
from retrieval_lab.ingestion import default_documents, read_documents, read_inputs
from retrieval_lab.manifest import manifest


def download(name: beir.Collection) -> None:
    """Download the checksum-verified BEIR archive."""
    typer.echo(beir.download(name))


def ingest(
    directory: Annotated[Path, typer.Argument(exists=True, readable=True)],
) -> None:
    """Replace workspace documents from a directory or JSONL. Optional for local runs."""
    documents = read_documents(directory)
    with storage.workspace() as connection:
        storage.replace_documents(connection, documents)
    typer.echo(f"Ingested {len(documents)} documents.")


def init(
    directory: Path,
    jsonl: Annotated[
        bool, typer.Option("--jsonl", help="Create a literal-text documents.jsonl corpus.")
    ] = False,
) -> None:
    """Create a runnable example in a new or empty directory."""
    init_experiment(directory, jsonl=jsonl)
    typer.echo(f"Created {directory}. Run retrieval-lab run {directory}")


def validate(
    target: Path,
    documents: Annotated[
        Path | None, typer.Option(help="JSONL corpus or document directory.")
    ] = None,
    limit: Annotated[int, typer.Option(min=1, help="Maximum issues to display.")] = 10,
    json: bool = False,
) -> None:
    """Check a local experiment directory or questions.jsonl without PostgreSQL or models."""
    if target.is_dir():
        root = target
        spec = directory_procedure(root, {"documents": documents} if documents else {})
        if spec.documents is None:
            raise typer.BadParameter(
                "This baseline has no local corpus. Use run DIRECTORY --preflight."
            )
        dataset, source = spec.dataset, spec.documents
    else:
        root, dataset = target.parent, target.name
        source = os.path.relpath(documents, root) if documents else default_documents(root)
    inputs = read_inputs(root / dataset, root / source, limit=limit)
    issues = inputs.issues
    data = None
    if not issues.total:
        data = manifest(
            root,
            dataset,
            source,
            inputs.documents,
            inputs.questions,
            available=len(inputs.questions),
        )
    if json:
        emit(
            dict(
                issues.payload(),
                valid=not issues.total,
                manifest=data.model_dump(mode="json") if data else None,
                documents=len(inputs.documents),
                queries=len(inputs.questions),
            ),
            True,
        )
    else:
        typer.echo(
            f"{len(inputs.documents)} documents, {len(inputs.questions)} queries, "
            f"{issues.total} errors"
        )
        for error in issues.errors:
            typer.echo(str(error))
    if issues.total:
        raise typer.Exit(1)
