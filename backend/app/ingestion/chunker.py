"""Split a parsed document into chunks: the unit of retrieval and of citation.

Résumé: one chunk per bullet, with the section and role header kept in `section` (FTS indexes
`section || text`, and D4 embeds both), plus one chunk per non-bullet section (Summary, Skills…).
Notes: split at headings, then pack paragraphs up to TARGET_TOKENS with OVERLAP_TOKENS of the
previous chunk repeated at the start of the next. No chunk ever exceeds MAX_TOKENS.
"""

import re
from dataclasses import dataclass
from itertools import pairwise

from app.ingestion.parsers import Line, ParsedDocument
from app.ingestion.tokens import CHARS_PER_TOKEN, count_tokens
from app.schemas.documents import DocumentKind

TARGET_TOKENS = 500
OVERLAP_TOKENS = 50
MAX_TOKENS = 600
SECTION_MAX_CHARS = 255  # chunks.section is String(255)

_HEADING = re.compile(r"^(#{1,6})\s+(.+)$")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

# Résumé sections whose content is a list of roles/projects, each with bullets.
_ENTRY_SECTIONS = {
    "experience",
    "work experience",
    "professional experience",
    "employment",
    "employment history",
    "work history",
    "projects",
    "personal projects",
    "research experience",
    "leadership",
    "volunteering",
    "volunteer experience",
}
_RESUME_SECTIONS = _ENTRY_SECTIONS | {
    "summary",
    "professional summary",
    "profile",
    "about",
    "about me",
    "objective",
    "skills",
    "technical skills",
    "core skills",
    "core competencies",
    "education",
    "certifications",
    "certificates",
    "awards",
    "honors",
    "publications",
    "languages",
    "interests",
    "activities",
    "courses",
    "training",
    "references",
}
# Longer than this, or ending with a period, a plain line is a description, not a role header.
_ROLE_HEADER_MAX_CHARS = 100
_ROLE_HEADER_MAX_LINES = 3


@dataclass(frozen=True)
class ChunkDraft:
    section: str
    text: str
    page: int | None
    ordinal: int
    token_count: int


@dataclass
class _Piece:
    section: str
    text: str
    page: int | None


def chunk_document(
    document: ParsedDocument, kind: DocumentKind, fallback_section: str = "(untitled)"
) -> list[ChunkDraft]:
    """Chunks in document order, ordinals 0..n-1. Text before any heading gets
    `fallback_section` (callers pass the filename stem) so `section` is never empty."""
    pieces = _chunk_resume(document) if kind == "resume" else _chunk_notes(document)

    drafts: list[ChunkDraft] = []
    for piece in pieces:
        section = (piece.section or fallback_section)[:SECTION_MAX_CHARS]
        # Safety net: anything still over the hard limit (e.g. a giant bullet) is split.
        for text in _split_long(piece.text.strip(), MAX_TOKENS):
            if text:
                drafts.append(
                    ChunkDraft(section, text, piece.page, len(drafts), count_tokens(text))
                )
    return drafts


# --- Résumé ---------------------------------------------------------------------------------


def _chunk_resume(document: ParsedDocument) -> list[_Piece]:
    """A line-by-line state machine.

    In an entry section (Experience, Projects…), headings and short plain lines before the
    first bullet form the role header ("Senior Engineer · Acme · 2022-2025"); each bullet
    becomes a chunk; a plain line right after a bullet continues it. Any other section's lines
    are collected and become one chunk (packed by paragraph if it's long).
    """
    pieces: list[_Piece] = []
    section = ""
    in_entry = False
    role: list[str] = []
    role_has_items = False
    previous = "blank"  # kind of the previous line: blank | heading | header | item
    body: list[Line] = []

    def flush_body() -> None:
        paragraphs = _paragraphs(body)
        pieces.extend(_Piece(section, text, page) for text, page in _pack(paragraphs, overlap=0))
        body.clear()

    def entry_section() -> str:
        return f"{section} > {' · '.join(role)}" if role else section

    for line in document.lines:
        text = line.text
        if heading := _HEADING.match(text):
            title = heading[2].strip()
            key = title.lower().strip(" :")
            if key in _RESUME_SECTIONS or not in_entry:
                # A known section, or an unknown one outside an entry section (e.g. the name).
                flush_body()
                section = title.title() if title.isupper() else title
                in_entry = key in _ENTRY_SECTIONS
                role, role_has_items = [], False
            elif role and not role_has_items:
                role.append(title)  # second header line, e.g. company · dates
            else:
                role, role_has_items = [title], False
            previous = "heading"
        elif not in_entry:
            body.append(line)
            previous = "blank" if not text else "header"
        elif not text:
            previous = "blank"
        elif text.startswith("- "):
            pieces.append(_Piece(entry_section(), text[2:], line.page))
            role_has_items = True
            previous = "item"
        elif previous == "item":
            pieces[-1].text += f" {text}"  # wrapped continuation of the bullet
        elif len(text) <= _ROLE_HEADER_MAX_CHARS and not text.endswith("."):
            if role and not role_has_items and len(role) < _ROLE_HEADER_MAX_LINES:
                role.append(text)
            else:
                role, role_has_items = [text], False
            previous = "header"
        else:
            # A prose description under a role: cite it like a bullet.
            pieces.append(_Piece(entry_section(), text, line.page))
            role_has_items = True
            previous = "item"

    flush_body()
    return pieces


# --- Notes ----------------------------------------------------------------------------------


def _chunk_notes(document: ParsedDocument) -> list[_Piece]:
    pieces: list[_Piece] = []
    headings: list[tuple[int, str]] = []  # stack of (level, title): the current heading path
    body: list[Line] = []

    def flush_body() -> None:
        section = " > ".join(title for _, title in headings)
        pieces.extend(
            _Piece(section, text, page)
            for text, page in _pack(_paragraphs(body), overlap=OVERLAP_TOKENS)
        )
        body.clear()

    for line in document.lines:
        if heading := _HEADING.match(line.text):
            flush_body()  # never merge text across headings: they are topic boundaries
            level = len(heading[1])
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, heading[2].strip()))
        else:
            body.append(line)

    flush_body()
    return pieces


# --- Shared helpers -------------------------------------------------------------------------


def _paragraphs(lines: list[Line]) -> list[tuple[str, int | None]]:
    """Group lines into (paragraph text, first page). Blank lines separate paragraphs; wrapped
    lines are joined with a space, and list items stay on their own lines."""
    paragraphs: list[tuple[str, int | None]] = []
    current: list[str] = []
    page: int | None = None
    for line in [*lines, Line("")]:
        if not line.text:
            if current:
                paragraphs.append(("".join(current).strip(), page))
                current = []
            continue
        if not current:
            page = line.page
        separator = "\n" if current and line.text.startswith("- ") else " "
        current.append(f"{separator}{line.text}" if current else line.text)
    return paragraphs


def _pack(paragraphs: list[tuple[str, int | None]], overlap: int) -> list[tuple[str, int | None]]:
    """Greedily pack paragraphs into chunks of at most TARGET_TOKENS, then prefix each chunk
    after the first with the last `overlap` tokens of the previous one, so a sentence that
    straddles a boundary appears whole in at least one chunk."""
    units = [(piece, page) for text, page in paragraphs for piece in _split_long(text)]

    groups: list[list[tuple[str, int | None]]] = []
    for unit in units:
        if groups and count_tokens(_join([*groups[-1], unit])) <= TARGET_TOKENS:
            groups[-1].append(unit)
        else:
            groups.append([unit])

    chunks = [(_join(group), group[0][1]) for group in groups]
    if not overlap:
        return chunks
    # The tail comes from the previous chunk's own text, not its overlap-prefixed version.
    overlapped = chunks[:1]
    for (previous, _), (text, page) in pairwise(chunks):
        overlapped.append((f"{_tail(previous, overlap)}\n\n{text}", page))
    return overlapped


def _join(units: list[tuple[str, int | None]]) -> str:
    return "\n\n".join(text for text, _ in units)


def _tail(text: str, tokens: int) -> str:
    """The last ~`tokens` tokens of `text`, starting at a word boundary."""
    max_chars = tokens * CHARS_PER_TOKEN
    if len(text) <= max_chars:
        return text
    tail = text[-max_chars:]
    space = tail.find(" ")
    return tail[space + 1 :] if space != -1 else tail


def _split_long(text: str, limit: int = TARGET_TOKENS) -> list[str]:
    """Split text over `limit` tokens at sentence ends, falling back to words, then characters."""
    if count_tokens(text) <= limit:
        return [text]

    pieces: list[str] = []
    current = ""
    for sentence in _SENTENCE_END.split(text):
        parts = [sentence] if count_tokens(sentence) <= limit else _split_words(sentence, limit)
        for part in parts:
            candidate = f"{current} {part}" if current else part
            if count_tokens(candidate) <= limit:
                current = candidate
            else:
                pieces.append(current)
                current = part
    if current:
        pieces.append(current)
    return pieces


def _split_words(text: str, limit: int) -> list[str]:
    max_chars = limit * CHARS_PER_TOKEN
    pieces: list[str] = []
    current = ""
    for word in text.split():
        # A single "word" longer than the limit (a URL, base64…) is cut into fixed slices.
        for part in [word[i : i + max_chars] for i in range(0, len(word), max_chars)]:
            candidate = f"{current} {part}" if current else part
            if len(candidate) <= max_chars:
                current = candidate
            else:
                pieces.append(current)
                current = part
    if current:
        pieces.append(current)
    return pieces
