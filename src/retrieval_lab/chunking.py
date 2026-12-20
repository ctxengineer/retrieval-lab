"""Word windows with optional paragraph, sentence and section boundaries."""

import re
from bisect import bisect_right
from collections.abc import Iterator
from itertools import pairwise

from retrieval_lab.models import BenchmarkConfig, Chunk, Document

WORD = re.compile(r"\w+(?:[.-]\w+)*")
_BREAKS = (re.compile(r"\n+"), re.compile(r"(?<=[.!?])\s+"))


def _windows(text: str, config: BenchmarkConfig) -> Iterator[tuple[int, str]]:
    starts = [match.start() for match in WORD.finditer(text)]
    boundaries: list[list[int]] = []
    if config.chunking != "fixed":
        # Prefer whole paragraphs. Within oversized paragraphs prefer sentences,
        # then fall back to the word limit if no usable boundary fits.
        boundaries = [
            [bisect_right(starts, match.start()) for match in separator.finditer(text)]
            for separator in _BREAKS
        ]
    start = 0
    while start < len(starts):
        end = start + config.chunk_size
        if end < len(starts):
            for choices in boundaries:
                i = bisect_right(choices, end)
                if i and choices[i - 1] > start + config.overlap:
                    end = choices[i - 1]
                    break
        left = starts[start] if start else 0
        right = starts[end] if end < len(starts) else len(text)
        window = text[left:right]
        yield left + len(window) - len(window.lstrip()), window.strip()
        if end >= len(starts):
            break
        start = end - config.overlap


def chunk_document(document: Document, config: BenchmarkConfig) -> Iterator[Chunk]:
    starts = document.section_starts if config.chunking == "section" else []
    offsets = [0, *starts, len(document.text)]
    index = 0
    for left, right in pairwise(offsets):
        for start, text in _windows(document.text[left:right], config):
            yield Chunk(document.id, index, text, left + start)
            index += 1
