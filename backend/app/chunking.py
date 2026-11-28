"""Turn extracted page text into retrieval chunks.

A page is first split into citable units: sentences, plus headings kept as
units of their own. Units are then packed into chunks of roughly
`target_chars`. The units are stored with the chunk, because they are exactly
what Claude is allowed to cite and what the UI highlights.

Chunks never cross a page boundary, so every chunk maps to one page number.
Consecutive chunks share one sentence of overlap, except where a heading
starts a new section.
"""

import re
from dataclasses import dataclass

_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_WHITESPACE = re.compile(r"\s+")
_ENDS_SENTENCE = re.compile(r"[.!?:][\"')\]]*$")
_HEADING_MAX_CHARS = 70
_HEADING_MAX_WORDS = 10


@dataclass(frozen=True)
class Unit:
    text: str
    heading: bool = False


@dataclass(frozen=True)
class Chunk:
    index: int  # position of the chunk within the whole document
    page: int  # 1-based page number
    sentences: tuple[str, ...]  # the citable units, in reading order
    headings: tuple[int, ...] = ()  # positions in `sentences` that are headings

    @property
    def text(self) -> str:
        return " ".join(self.sentences)


def clean_text(text: str) -> str:
    """Undo PDF line wrapping: re-join hyphenated words and collapse whitespace."""
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    return _WHITESPACE.sub(" ", text).strip()


def split_sentences(text: str, max_chars: int = 600) -> list[str]:
    """Split text into sentences, hard-wrapping any that exceed max_chars."""
    sentences: list[str] = []
    for part in _SENTENCE_END.split(text):
        part = part.strip()
        while len(part) > max_chars:
            cut = part.rfind(" ", 0, max_chars)
            if cut <= 0:
                cut = max_chars
            sentences.append(part[:cut].strip())
            part = part[cut:].strip()
        if part:
            sentences.append(part)
    return sentences


def _looks_like_heading(line: str, previous: str, following: str) -> bool:
    """A short line with no closing punctuation that sits between sentences.

    PDF text has no markup, so this is a heuristic. A wrong guess only changes
    how finely a passage can be cited; no text is ever dropped.
    """
    return (
        len(line) <= _HEADING_MAX_CHARS
        and len(line.split()) <= _HEADING_MAX_WORDS
        and line[0].isupper()
        and line[-1] not in ".!?,;:"
        and (not previous or bool(_ENDS_SENTENCE.search(previous)))
        and (not following or following[0].isupper() or following[0].isdigit())
    )


def page_units(raw: str) -> list[Unit]:
    """Split the raw text of one page into headings and sentences."""
    units: list[Unit] = []
    paragraph: list[str] = []

    def flush() -> None:
        if paragraph:
            text = clean_text("\n".join(paragraph))
            units.extend(Unit(s) for s in split_sentences(text))
            paragraph.clear()

    lines = [line.strip() for line in raw.splitlines()]
    previous = ""  # the last non-empty line, or "" after a heading
    for i, line in enumerate(lines):
        if not line:
            continue
        following = next((nxt for nxt in lines[i + 1 :] if nxt), "")
        if _looks_like_heading(line, previous, following):
            flush()
            units.append(Unit(line, heading=True))
            previous = ""  # lets a heading directly follow another heading
        else:
            paragraph.append(line)
            previous = line
    flush()
    return units


def chunk_pages(pages: list[str], target_chars: int = 700) -> list[Chunk]:
    """Chunk a document given the raw text of each page (index 0 = page 1)."""
    chunks: list[Chunk] = []

    def emit(page: int, units: list[Unit]) -> None:
        chunks.append(
            Chunk(
                index=len(chunks),
                page=page,
                sentences=tuple(u.text for u in units),
                headings=tuple(i for i, u in enumerate(units) if u.heading),
            )
        )

    for page_number, raw in enumerate(pages, start=1):
        current: list[Unit] = []
        fresh = 0  # units in `current` that are not overlap from the last chunk
        for unit in page_units(raw):
            size = sum(len(u.text) + 1 for u in current)
            has_body = any(not u.heading for u in current)
            if fresh and has_body and size + len(unit.text) > target_chars:
                # Headings at the end of a chunk belong with the text below them.
                carried: list[Unit] = []
                while current[-1].heading:
                    carried.insert(0, current.pop())
                emit(page_number, current)
                starts_section = bool(carried) or unit.heading
                current = carried if starts_section else current[-1:]
                fresh = len(carried)
            current.append(unit)
            fresh += 1
        if fresh:
            emit(page_number, current)
    return chunks
