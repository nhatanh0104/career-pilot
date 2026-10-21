from itertools import pairwise
from pathlib import Path

import pytest

from app.ingestion.chunker import MAX_TOKENS, ChunkDraft, chunk_document
from app.ingestion.parsers import ParsedDocument, parse
from app.ingestion.tokens import count_tokens

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _chunks(name: str, kind: str) -> list[ChunkDraft]:
    return chunk_document(parse(name, (FIXTURES / name).read_bytes()), kind, Path(name).stem)


def _from_markdown(text: str, kind: str) -> list[ChunkDraft]:
    return chunk_document(parse("doc.md", text.encode()), kind, "doc")


# --- Résumé -----------------------------------------------------------------------------------


def test_resume_has_one_chunk_per_bullet_with_role_header() -> None:
    bullets = [c for c in _chunks("resume.md", "resume") if c.section.startswith("Experience >")]

    assert len(bullets) == 7
    assert all(not c.text.startswith("- ") for c in bullets)
    harbor = [c for c in bullets if "Harbor Freight Analytics" in c.section]
    tulip = [c for c in bullets if "Tulip Commerce" in c.section]
    assert len(harbor) == 4
    assert len(tulip) == 3
    # The header joins the title line and the "company · dates" line.
    assert harbor[0].section.startswith(
        "Experience > Senior Backend Engineer · Harbor Freight Analytics · 2022"
    )


def test_resume_non_bullet_sections_are_one_chunk_each() -> None:
    by_section = {c.section: c.text for c in _chunks("resume.md", "resume")}

    assert "Kubernetes" in by_section["Skills"]
    assert by_section["Education"].startswith("BSc Computer Science")
    assert by_section["Summary"].startswith("Backend engineer with five years")


def test_resume_chunks_are_identical_across_formats() -> None:
    def pairs(name: str) -> list[tuple[str, str]]:
        return [(c.section, c.text) for c in _chunks(name, "resume")]

    assert pairs("resume.md") == pairs("resume.docx") == pairs("resume.pdf")


def test_resume_wrapped_bullet_and_plain_role_header() -> None:
    chunks = _from_markdown(
        "# EXPERIENCE\n\nData Engineer, Initech\n\n- Built pipelines\nin Airflow.\n- Cut costs",
        "resume",
    )

    assert [(c.section, c.text) for c in chunks] == [
        ("Experience > Data Engineer, Initech", "Built pipelines in Airflow."),
        ("Experience > Data Engineer, Initech", "Cut costs"),
    ]


def test_resume_text_before_any_heading_uses_fallback_section() -> None:
    chunks = _from_markdown("Jane Doe\njane@example.com\n\n# Skills\n\nPython", "resume")

    assert [c.section for c in chunks] == ["doc", "Skills"]


# --- Notes ------------------------------------------------------------------------------------


def test_notes_sections_use_the_heading_path() -> None:
    sections = [c.section for c in _chunks("notes.md", "notes")]

    assert sections[0] == "Shipment Search Project > Overview"
    assert sections[-1] == "Shipment Search Project > Lessons"
    assert all(sections)


def test_long_notes_section_splits_with_overlap() -> None:
    chunks = _chunks("notes.md", "notes")
    long = [c for c in chunks if c.section.endswith("Architecture and Rollout")]

    assert len(long) >= 2
    for previous, current in pairwise(long):
        overlap = current.text.split("\n\n", 1)[0]
        assert previous.text.endswith(overlap)
        assert 30 <= count_tokens(overlap) <= 50


def test_short_notes_section_stays_its_own_chunk() -> None:
    lessons = [c for c in _chunks("notes.md", "notes") if c.section.endswith("Lessons")]

    assert len(lessons) == 1
    assert lessons[0].text.startswith("Measure zero-result queries")


def test_heading_without_body_produces_no_chunk() -> None:
    chunks = _from_markdown("# Title\n\n## Empty\n\n## Filled\n\nSome text.", "notes")

    assert [c.section for c in chunks] == ["Title > Filled"]


def test_text_is_never_merged_across_headings() -> None:
    chunks = _from_markdown("# A\n\nFirst topic.\n\n# B\n\nSecond topic.", "notes")

    assert [(c.section, c.text) for c in chunks] == [("A", "First topic."), ("B", "Second topic.")]


@pytest.mark.parametrize(
    "body",
    [
        "This is a sentence that keeps going. " * 300,  # one huge paragraph: split by sentence
        "word " * 3000,  # no sentence ends: split by words
        "x" * 10_000,  # one giant "word": split by characters
    ],
)
def test_no_chunk_exceeds_max_tokens(body: str) -> None:
    chunks = _from_markdown(f"# Big\n\n{body}", "notes")

    assert len(chunks) > 1
    assert all(c.token_count <= MAX_TOKENS for c in chunks)


def test_giant_resume_bullet_is_split() -> None:
    chunks = _from_markdown("# Experience\n\n## Role\n\n- " + "Did things. " * 400, "resume")

    assert len(chunks) > 1
    assert all(c.token_count <= MAX_TOKENS for c in chunks)


# --- Both kinds -------------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "kind"), [("resume.md", "resume"), ("notes.md", "notes")])
def test_chunk_invariants(name: str, kind: str) -> None:
    chunks = _chunks(name, kind)

    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
    assert all(c.section and len(c.section) <= 255 for c in chunks)
    assert all(c.text and c.token_count == count_tokens(c.text) for c in chunks)
    assert all(c.token_count <= MAX_TOKENS for c in chunks)
    assert chunks == _chunks(name, kind)  # deterministic


def test_pdf_chunks_keep_their_page() -> None:
    assert {c.page for c in _chunks("resume.pdf", "resume")} == {1}


def test_empty_document_has_no_chunks() -> None:
    assert chunk_document(ParsedDocument([]), "notes") == []
