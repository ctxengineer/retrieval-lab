"""Read Markdown and labeled JSONL, with deterministic IDs and token boundaries."""

from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

from markdown_it import MarkdownIt
from markdown_it.token import Token
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from retrieval_lab.chunking import WORD
from retrieval_lab.errors import DatasetError
from retrieval_lab.models import Document, NonBlank, Question

_MARKDOWN = MarkdownIt("commonmark").enable("table")


def tokenize(text: str) -> list[str]:
    """Keep identifiers like E-104 and v2.1 intact in both documents and queries."""
    return WORD.findall(text.casefold())


def _inline_text(tokens: list[Token]) -> str:
    parts: list[str] = []
    for token in tokens:
        if token.type in {"text", "code_inline"}:
            parts.append(token.content)
        elif token.type in {"softbreak", "hardbreak"}:
            parts.append(" ")
        elif token.type == "image":
            parts.append(_inline_text(token.children or []))
    return "".join(parts)


def _markdown_sections(source: str) -> Iterator[str]:
    blocks: list[str] = []
    for token in _MARKDOWN.parse(source):
        if token.type == "heading_open" and blocks:
            yield "\n".join(blocks)
            blocks.clear()
        elif token.type == "inline":
            blocks.append(_inline_text(token.children or []))
        elif token.type == "html_block" and token.content.lstrip().startswith("<?"):
            # A title such as "<?php ... " is parsed as a processing instruction.
            blocks.append(token.content)
        elif token.type in {"fence", "code_block"}:
            blocks.append(token.content)
    yield "\n".join(blocks)


def _read_sections(path: Path) -> Iterator[str]:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        from pypdf.errors import PyPdfError

        try:
            reader = PdfReader(path)
            for page in reader.pages:
                yield page.extract_text()
            return
        except (PyPdfError, ValueError) as exc:
            raise ValueError(f"{path}: could not read PDF: {exc}") from exc

    if path.suffix.lower() in {".html", ".htm"}:
        from bs4 import BeautifulSoup

        page = BeautifulSoup(path.read_bytes(), "html.parser")
        for element in page(["script", "style", "noscript", "template"]):
            element.decompose()
        for heading in page.find_all(["h1", "h2", "h3", "h4", "h5", "h6"]):
            heading.insert_before("\f")
        for block in page.find_all(["p", "li", "br", "div"]):
            block.insert_after("\n")
        for section in page.get_text(" ").split("\f"):
            yield "\n".join(line.strip() for line in section.splitlines() if line.strip())
        return

    try:
        yield from _markdown_sections(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path}: expected UTF-8 Markdown") from exc


def document_paths(directory: Path) -> Iterator[Path]:
    def fail_on_unreadable_folder(error: OSError) -> None:
        # Never silently replace a workspace with a partially read collection.
        raise error

    for root, folders, files in directory.walk(on_error=fail_on_unreadable_folder):
        folders[:] = [name for name in folders if not name.startswith(".")]
        for name in files:
            path = root / name
            if name.startswith(".") or path.suffix.lower() not in {".md", ".html", ".htm", ".pdf"}:
                continue
            if not path.is_symlink() and path.is_file():
                yield path


class DocumentRecord(BaseModel):
    """One JSONL line. Text is literal, including code, tags and punctuation."""

    model_config = ConfigDict(extra="forbid", strict=True)
    id: NonBlank = Field(description="Unique string matched by questions' relevance keys.")
    text: NonBlank = Field(description="Searchable text, without Markdown or HTML parsing.")


@dataclass(frozen=True)
class InputIssue:
    path: str
    line: int | None
    code: str
    message: str
    action: str

    def __str__(self) -> str:
        location = self.path if self.line is None else f"{self.path}:{self.line}"
        return f"{location}: {self.message}. {self.action}"


@dataclass
class Issues:
    limit: int = 10
    total: int = 0
    errors: list[InputIssue] = field(default_factory=list[InputIssue])

    def add(self, path: Path, line: int | None, code: str, message: str, action: str) -> None:
        self.total += 1
        if len(self.errors) < self.limit:
            self.errors.append(InputIssue(str(path), line, code, message, action))

    def payload(self) -> dict[str, object]:
        return {
            "total": self.total,
            "returned": len(self.errors),
            "limit": self.limit,
            "has_more": self.total > len(self.errors),
            "errors": [asdict(e) for e in self.errors],
        }

    def require_valid(self) -> None:
        if self.total:
            raise InvalidDataset(self)


class InvalidDataset(DatasetError):
    def __init__(self, issues: Issues) -> None:
        self.issues = issues
        super().__init__(f"{issues.total} input error(s)\n" + "\n".join(map(str, issues.errors)))


def _records[T: (DocumentRecord, Question)](
    path: Path, model: type[T], issues: Issues
) -> Iterator[tuple[int, T]]:
    kind = "document" if model is DocumentRecord else "question"
    try:
        with path.open("rb") as stream:
            for line, raw in enumerate(stream, 1):
                if not raw.strip():
                    continue
                try:
                    yield line, model.model_validate_json(raw)
                except ValidationError as exc:
                    for error in exc.errors(include_input=False, include_url=False):
                        key = ".".join(map(str, error["loc"])) or "JSON"
                        issues.add(
                            path,
                            line,
                            "invalid_record",
                            f"{key}: {error['msg']}",
                            f"Use retrieval-lab schema {kind}.",
                        )
    except OSError as exc:
        issues.add(path, None, "unreadable", str(exc), f"Provide a readable {kind} JSONL file.")


def _file_document(path: Path, directory: Path) -> Document:
    doc_id = path.relative_to(directory).with_suffix("").as_posix()
    sections = [section.strip() for section in _read_sections(path) if section.strip()]
    starts: list[int] = []
    offset = 0
    for section in sections[:-1]:
        offset += len(section) + 1
        starts.append(offset)
    if not sections:
        raise ValueError("no searchable text")
    return Document(id=doc_id, text="\n".join(sections), section_starts=starts)


def _documents(source: Path, issues: Issues) -> Iterator[tuple[Path, int | None, Document]]:
    if source.is_file() and source.suffix.lower() == ".jsonl":
        for line, record in _records(source, DocumentRecord, issues):
            yield source, line, Document(id=record.id, text=record.text)
    elif source.is_dir():
        try:
            for path in sorted(document_paths(source)):
                try:
                    yield path, None, _file_document(path, source)
                except (OSError, ValueError) as exc:
                    issues.add(
                        path,
                        None,
                        "invalid_document",
                        str(exc),
                        "Check encoding and markup or supply literal JSONL text.",
                    )
        except OSError as exc:
            issues.add(source, None, "unreadable", str(exc), "Check directory permissions.")
    else:
        issues.add(
            source,
            None,
            "missing_corpus",
            "Missing or unsupported document source",
            "Supply documents.jsonl or a directory of Markdown, HTML or PDF files.",
        )


def read_documents(source: Path, *, issues: Issues | None = None) -> list[Document]:
    problems = issues or Issues()
    before = problems.total
    documents: dict[str, Document] = {}
    for path, line, doc in _documents(source, problems):
        if doc.id in documents:
            problems.add(
                path,
                line,
                "duplicate_document",
                f"Duplicate document ID: {doc.id}",
                "Use a unique ID or relative filename without its extension.",
            )
        elif not WORD.search(doc.text):
            problems.add(
                path,
                line,
                "empty_document",
                "no searchable text",
                "Remove punctuation-only documents or use literal text in JSONL.",
            )
        else:
            documents[doc.id] = doc
    if not documents and problems.total == before:
        problems.add(
            source,
            None,
            "empty_corpus",
            "No documents found",
            "Add JSONL records or Markdown, HTML or PDF files.",
        )
    if issues is None:
        problems.require_valid()
    return list(documents.values())


def read_questions(
    path: Path, document_ids: set[str], *, issues: Issues | None = None
) -> list[Question]:
    problems = issues or Issues()
    before = problems.total
    questions: list[Question] = []
    seen: set[str] = set()
    for line, question in _records(path, Question, problems):
        prior = problems.total
        if question.id in seen:
            problems.add(
                path,
                line,
                "duplicate_question",
                f"duplicate question ID: {question.id}",
                "Give each question a unique ID.",
            )
        seen.add(question.id)
        unknown = question.relevance.keys() - document_ids
        if unknown and (document_ids or issues is None):
            problems.add(
                path,
                line,
                "unknown_document",
                f"unknown document IDs: {', '.join(sorted(unknown)[:10])}",
                "Match relevance keys to document IDs, including any subdirectory.",
            )
        if not WORD.search(question.query):
            problems.add(
                path,
                line,
                "empty_query",
                "no searchable query text",
                "Supply a query containing at least one word.",
            )
        if prior == problems.total:
            questions.append(question)
    if not questions and problems.total == before:
        problems.add(
            path,
            None,
            "empty_questions",
            "No questions found",
            "Supply one labeled query per line. See retrieval-lab schema question.",
        )
    if issues is None:
        problems.require_valid()
    return questions


@dataclass
class Inputs:
    documents: list[Document]
    questions: list[Question]
    issues: Issues


def read_inputs(
    questions: Path,
    corpus: Path | list[Document],
    *,
    limit: int = 10,
) -> Inputs:
    """Collect issues from both sources before any indexing or database writes."""
    issues = Issues(limit)
    if isinstance(corpus, Path):
        documents = read_documents(corpus, issues=issues)
    else:
        documents = corpus
        if not documents:
            issues.add(
                questions,
                None,
                "empty_workspace",
                "No documents",
                "Run 'retrieval-lab ingest DIRECTORY' first or use --documents.",
            )
    rows = read_questions(questions, {d.id for d in documents}, issues=issues)
    return Inputs(documents, rows, issues)


def default_documents(root: Path) -> str:
    return "documents.jsonl" if (root / "documents.jsonl").is_file() else "documents"
