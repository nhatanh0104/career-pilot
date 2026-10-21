import io
from pathlib import Path

import docx
import pytest

from app.ingestion.parsers import (
    EmptyDocument,
    UnreadableDocument,
    UnsupportedFileType,
    parse,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
RESUMES = ["resume.md", "resume.docx", "resume.pdf"]
WRAPPED_BULLET = (
    "- Led the migration of 12 Python services from EC2 to Kubernetes (EKS), "
    "cutting average deploy time from 40 minutes to 6 minutes."
)


def _parse_fixture(name: str):
    return parse(name, (FIXTURES / name).read_bytes())


@pytest.mark.parametrize("name", RESUMES)
def test_every_format_yields_the_same_bullets(name: str) -> None:
    lines = [line.text for line in _parse_fixture(name).lines]

    # In the PDF this bullet wraps onto a second line; the parser re-joins it.
    assert WRAPPED_BULLET in lines
    assert sum(line.startswith("- ") for line in lines) == 7


@pytest.mark.parametrize("name", RESUMES)
def test_headings_are_marked(name: str) -> None:
    headings = {
        line.text.lstrip("#").strip() for line in _parse_fixture(name).lines if line.text[:1] == "#"
    }

    assert {"Maya Lindqvist", "Summary", "Experience", "Skills", "Education"} <= headings


def test_docx_heading_levels_follow_title() -> None:
    lines = [line.text for line in _parse_fixture("resume.docx").lines]

    assert "# Maya Lindqvist" in lines  # Title
    assert "## Experience" in lines  # Heading 1
    assert "### Senior Backend Engineer" in lines  # Heading 2


def test_pdf_lines_carry_their_page_and_markdown_has_none() -> None:
    assert {line.page for line in _parse_fixture("resume.pdf").lines} == {1}
    assert {line.page for line in _parse_fixture("resume.md").lines} == {None}


def test_docx_includes_text_inside_tables() -> None:
    document = docx.Document()
    document.add_paragraph("Before the table")
    document.add_table(rows=1, cols=2).rows[0].cells[1].text = "Kubernetes in a layout table"
    buffer = io.BytesIO()
    document.save(buffer)

    text = parse("cv.docx", buffer.getvalue()).text

    assert "Before the table" in text
    assert "Kubernetes in a layout table" in text


def test_extension_is_case_insensitive() -> None:
    assert parse("NOTES.MD", b"# Title\n\nBody").text == "# Title\n\nBody"


@pytest.mark.parametrize("filename", ["cv.exe", "cv", "cv.doc"])
def test_unsupported_extension_raises(filename: str) -> None:
    with pytest.raises(UnsupportedFileType):
        parse(filename, b"anything")


@pytest.mark.parametrize("data", [b"", b"   \n\n\t  "])
def test_empty_text_raises(data: bytes) -> None:
    with pytest.raises(EmptyDocument):
        parse("notes.md", data)


@pytest.mark.parametrize("filename", ["cv.pdf", "cv.docx"])
def test_corrupt_file_raises_unreadable(filename: str) -> None:
    with pytest.raises(UnreadableDocument):
        parse(filename, b"definitely not a real file")
