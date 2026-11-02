import re
from collections.abc import Sequence
from dataclasses import dataclass

EVIDENCE_TAG = "candidate_evidence"


def escape_data(text: str, tag: str) -> str:
    """Stop data from closing (or reopening) its own tag and smuggling in instructions."""
    return re.sub(rf"<(/?{re.escape(tag)})", r"&lt;\1", text, flags=re.IGNORECASE)


@dataclass(frozen=True)
class Evidence:
    chunk_id: int
    filename: str
    section: str
    text: str


def chunk_label(chunk_id: int) -> str:
    return f"C{chunk_id}"


def excerpt(e: Evidence) -> str:
    """`[C12] resume.md > Section` then the chunk text."""
    return (
        f"[{chunk_label(e.chunk_id)}] {e.filename}"
        + (f" > {e.section}" if e.section else "")
        + f"\n{e.text}"
    )


def evidence_block(evidence: Sequence[Evidence], tag: str = EVIDENCE_TAG) -> str:
    """Every excerpt inside escaped `<tag>` tags: the stable, cacheable prompt prefix."""
    excerpts = "\n\n".join(excerpt(e) for e in evidence)
    return f"<{tag}>\n{escape_data(excerpts, tag)}\n</{tag}>"
