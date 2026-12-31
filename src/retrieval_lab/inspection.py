"""On-demand document views. A saved artifact never embeds the corpus."""

from pathlib import Path

from retrieval_lab import beir
from retrieval_lab.artifact_store import Selection
from retrieval_lab.artifacts import Artifact, reports
from retrieval_lab.chunking import chunk_document
from retrieval_lab.evaluation import fingerprint
from retrieval_lab.ingestion import read_documents
from retrieval_lab.manifest import section_fingerprint
from retrieval_lab.models import BenchmarkConfig, Document, QueryResult


def lookup(selection: Selection, source: Path | None = None) -> dict[str, Document]:
    artifact = selection.artifact
    if not isinstance(artifact, Artifact):
        raise ValueError("Only retrieval artifacts have documents")
    spec = artifact.procedure
    if source:
        docs = read_documents(source)
    elif collection := beir.resolve(spec.dataset):
        archive = beir.cached(collection[0])
        if not archive:
            raise ValueError(f"Run retrieval-lab datasets download {collection[0]} first.")
        docs, _ = beir.read_archive(archive, *collection)
    elif spec.documents:
        root = selection.path.parent.parent.resolve()
        path = (root / spec.documents).resolve()
        if not path.is_relative_to(root):
            raise ValueError("For sources outside the experiment, supply --documents explicitly.")
        docs = read_documents(path)
    else:
        raise ValueError("Supply the original workspace collection with --documents.")
    expected = reports(artifact.result.runs[0])[0].corpus_sha256
    ordered = sorted(docs, key=lambda d: d.id)
    data = artifact.metadata.manifest
    if fingerprint(ordered) != expected or (
        data and section_fingerprint(ordered) != data.sections_sha256
    ):
        raise ValueError("Corpus fingerprint differs. Supply the original inputs with --documents.")
    return {doc.id: doc for doc in docs}


type SnippetSource = tuple[BenchmarkConfig, dict[str, Document]]


def snippet_source(selection: Selection, source: Path | None = None) -> SnippetSource:
    """Bind a selected run's chunk settings to its verified document boundaries."""
    return reports(selection.runs()[0])[0].config, lookup(selection, source)


def snippets(
    row: QueryResult, config: BenchmarkConfig, docs: dict[str, Document]
) -> dict[str, str]:
    """Show the returned chunk, or the start of a missed relevant document."""
    text = {key: docs[key].text for key, grade in row.question.relevance.items() if grade > 0}
    for hit in row.hits:
        chunks = chunk_document(docs[hit.document_id], config)
        chunk = next((c for c in chunks if c.index == hit.chunk_index), None)
        if chunk is None:
            raise ValueError(f"Missing chunk {hit.chunk_index} of {hit.document_id}")
        text[hit.document_id] = chunk.text
    return {key: value[:240] + ("…" if len(value) > 240 else "") for key, value in text.items()}
