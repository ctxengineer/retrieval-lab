"""Read Markdown and labeled JSONL, with deterministic IDs and token boundaries."""

from collections.abc import Iterator
from pathlib import Path

from markdown_it import MarkdownIt
from markdown_it.token import Token
from pydantic import ValidationError

from retrieval_lab.chunking import WORD
from retrieval_lab.models import Document, Question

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


def _document_paths(directory: Path) -> Iterator[Path]:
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


def read_documents(directory: Path) -> list[Document]:
    """Validate the entire collection before replacing a previous ingestion."""
    documents: dict[str, Document] = {}
    for path in sorted(_document_paths(directory)):
        doc_id = path.relative_to(directory).with_suffix("").as_posix()
        if doc_id in documents:
            raise ValueError(f"Duplicate document ID: {doc_id}")
        sections = [section.strip() for section in _read_sections(path) if section.strip()]
        starts: list[int] = []
        offset = 0
        for section in sections[:-1]:
            offset += len(section) + 1
            starts.append(offset)
        text = "\n".join(sections)
        if not tokenize(text):
            raise ValueError(f"{path}: no searchable text")
        documents[doc_id] = Document(id=doc_id, text=text, section_starts=starts)
    if not documents:
        raise ValueError(f"No Markdown, HTML or PDF documents found in {directory}")
    return list(documents.values())


def read_questions(path: Path, document_ids: set[str]) -> list[Question]:
    questions: dict[str, Question] = {}
    with path.open(encoding="utf-8") as dataset:
        for line_number, line in enumerate(dataset, start=1):
            if not line.strip():
                continue
            location = f"{path}:{line_number}"
            try:
                question = Question.model_validate_json(line)
            except ValidationError as exc:
                error = exc.errors()[0]
                field = ".".join(map(str, error["loc"])) or "JSON"
                raise ValueError(f"{location}: {field}: {error['msg']}") from exc
            if question.id in questions:
                raise ValueError(f"{location}: duplicate question ID: {question.id}")
            unknown = question.relevance.keys() - document_ids
            if unknown:
                raise ValueError(f"{location}: unknown document IDs: {', '.join(sorted(unknown))}")
            questions[question.id] = question
    if not questions:
        raise ValueError(f"No questions found in {path}")
    return list(questions.values())
