"""Evidence and citation helpers shared by every pipeline whose LLM output cites `[C<id>]`
chunk labels."""

import re
from collections.abc import Iterable, Set

from app.llm.prompts.common import Evidence
from app.schemas.fit import MAX_CITATIONS
from app.schemas.search import SearchHit

# "C12"; surrounding brackets are tolerated because prompts show labels as "[C12]".
_CHUNK_LABEL = re.compile(r"^\[?C(\d+)\]?$")
_MAX_FLAGGED_LABEL = 20


def validate_citations(
    raw_labels: Iterable[str], shown_chunk_ids: Set[int], max_citations: int = MAX_CITATIONS
) -> tuple[list[int], list[str]]:
    """Valid chunk ids in the model's order (deduplicated) and the flags for what was dropped.

    A label is valid only if it names a chunk shown to the model; others are dropped and
    flagged `invalid_citation:<label>`. Valid ones beyond `max_citations` are cut (the model
    lists the most relevant first) and flagged `too_many_citations`.
    """
    flags: list[str] = []
    cited: list[int] = []
    for raw in raw_labels:
        m = _CHUNK_LABEL.match(raw.strip())
        chunk_id = int(m.group(1)) if m else None
        if chunk_id is None or chunk_id not in shown_chunk_ids:
            flags.append(f"invalid_citation:{raw.strip()[:_MAX_FLAGGED_LABEL]}")
        elif chunk_id not in cited:
            cited.append(chunk_id)
    if len(cited) > max_citations:
        cited = cited[:max_citations]
        flags.append("too_many_citations")
    return cited, flags


def collect_evidence(hits_per_query: Iterable[Iterable[SearchHit]]) -> dict[int, Evidence]:
    """Every retrieved chunk once, keyed by id, in first-seen order: the excerpts the prompt
    shows (and so the only chunks a citation may name)."""
    evidence: dict[int, Evidence] = {}
    for hits in hits_per_query:
        for hit in hits:
            evidence.setdefault(
                hit.chunk_id, Evidence(hit.chunk_id, hit.filename, hit.section, hit.text)
            )
    return evidence
