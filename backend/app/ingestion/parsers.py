"""Turn uploaded files into normalized lines in one Markdown-like format, whatever the input.

Conventions the chunker relies on: headings start with "#" (more = deeper), list items with
"- ", and an empty line separates paragraphs. PDF has no real structure, so its headings and
bullets are reconstructed heuristically (single-column layouts only; multi-column PDFs come out
in the wrong reading order).
"""

import io
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import docx
import pypdf
from docx.document import Document as DocxDocument
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.ingestion.normalize import normalize_text


class ParseError(Exception):
    """Base class: the message is safe to show to the user."""


class UnsupportedFileType(ParseError):
    pass


class UnreadableDocument(ParseError):
    pass


class EmptyDocument(ParseError):
    pass


@dataclass(frozen=True)
class Line:
    text: str
    page: int | None = None  # 1-based; None for formats without pages


@dataclass(frozen=True)
class ParsedDocument:
    lines: list[Line]

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)


def parse(filename: str, data: bytes) -> ParsedDocument:
    extension = Path(filename).suffix.lower()
    parser = _PARSERS.get(extension)
    if parser is None:
        supported = ", ".join(sorted(_PARSERS))
        raise UnsupportedFileType(
            f"Unsupported file type {extension or '(none)'}; use one of {supported}."
        )

    document = parser(data)
    if not document.text.strip():
        raise EmptyDocument(
            "No text found in the file. Scanned PDFs have no text layer; upload DOCX or Markdown."
        )
    return document


def parse_markdown(data: bytes) -> ParsedDocument:
    return ParsedDocument(_lines(data.decode("utf-8", errors="replace"), page=None))


def parse_docx(data: bytes) -> ParsedDocument:
    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:  # python-docx raises several unrelated types for corrupt files
        raise UnreadableDocument("Could not read the DOCX file.") from exc

    parts: list[str] = []
    for paragraph in _docx_paragraphs(document):
        line = _docx_line(paragraph)
        parts.append(line)
        if not line.startswith("- "):
            parts.append("")  # paragraph boundary; consecutive list items stay together
    return ParsedDocument(_lines("\n".join(parts), page=None))


def parse_pdf(data: bytes) -> ParsedDocument:
    try:
        reader = pypdf.PdfReader(io.BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
    except Exception as exc:  # pypdf raises several types for corrupt or encrypted files
        raise UnreadableDocument("Could not read the PDF file.") from exc

    lines: list[Line] = []
    for number, raw in enumerate(pages, start=1):
        if lines:
            lines.append(Line("", number))  # a page break also ends a paragraph
        structured = _pdf_structure(normalize_text(raw).split("\n"))
        lines.extend(Line(text, number) for text in structured)
    return ParsedDocument(lines)


_PARSERS: dict[str, Callable[[bytes], ParsedDocument]] = {
    ".md": parse_markdown,
    ".markdown": parse_markdown,
    ".txt": parse_markdown,
    ".docx": parse_docx,
    ".pdf": parse_pdf,
}


def _lines(text: str, page: int | None) -> list[Line]:
    return [Line(line, page) for line in normalize_text(text).split("\n")]


# --- DOCX ---------------------------------------------------------------------------------

_DOCX_HEADING = re.compile(r"Heading (\d)")


def _docx_paragraphs(document: DocxDocument) -> Iterator[Paragraph]:
    """Body paragraphs in reading order, including those inside (layout) tables."""
    for block in document.iter_inner_content():
        if isinstance(block, Table):
            seen: set[int] = set()
            for row in block.rows:
                for cell in row.cells:
                    # A merged cell is returned once per grid position it spans.
                    if id(cell._tc) not in seen:
                        seen.add(id(cell._tc))
                        yield from cell.paragraphs
        else:
            yield block


def _docx_line(paragraph: Paragraph) -> str:
    text = paragraph.text.strip()
    if not text:
        return ""
    style = paragraph.style.name if paragraph.style is not None else ""
    if style == "Title":
        return f"# {text}"
    if match := _DOCX_HEADING.fullmatch(style):
        # Title is level 1, so "Heading 1" is one level below it.
        return f"{'#' * (int(match[1]) + 1)} {text}"
    properties = paragraph._p.pPr
    if "List" in style or (properties is not None and properties.numPr is not None):
        return f"- {text}"
    return text


# --- PDF ----------------------------------------------------------------------------------

# Lowercase words allowed inside a Title Case heading ("Head of Data", "Skills and Tools").
_SMALL_WORDS = {"a", "an", "and", "at", "for", "in", "of", "on", "or", "the", "to", "with", "&"}


def _pdf_structure(lines: list[str]) -> list[str]:
    """Mark likely headings with "# " and re-join bullets that PDF line wrapping split up.

    Without this, a wrapped bullet's second line would look like a separate paragraph.
    """
    out: list[str] = []
    for line in lines:
        if line and not line.startswith("- ") and _looks_like_heading(line):
            out.append(f"# {line}")  # PDF carries no heading levels; all are level 1
        elif line and not line.startswith("- ") and out and out[-1].startswith("- "):
            out[-1] = f"{out[-1]} {line}"
        else:
            out.append(line)
    return out


def _looks_like_heading(line: str) -> bool:
    """Short line in ALL CAPS or Title Case, without sentence punctuation."""
    if len(line) > 60 or len(line.split()) > 8 or re.search(r"[.,;:!?@]", line):
        return False
    words = [word for word in line.split() if word[0].isalpha()]
    if not words:
        return False
    if line.isupper():
        return True
    return words[0][0].isupper() and all(
        word[0].isupper() or word.lower() in _SMALL_WORDS for word in words
    )
