"""Fit analysis, a fixed pipeline: per-requirement hybrid retrieval → one batched match call →
citation validator → score formula → `FitAnalysis` rows (the caller commits).

The validator and the score are pure functions so they can be tested with crafted bad
outputs and without a database.
"""

import logging
import re
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from sqlalchemy import exists, select
from sqlalchemy.orm import Session

from app.embeddings.voyage import Embedder
from app.llm import LLM, Parsed
from app.llm.prompts import match_requirements as prompt
from app.models import Chunk, FitAnalysis, Job, Requirement, RequirementMatch
from app.retrieval.search import search_many
from app.schemas.fit import MAX_CITATIONS, FitMatchOutput, MatchLevel

logger = logging.getLogger(__name__)

ROUTE = "match_requirements"
# About 150 tokens per requirement, times 15, with slack.
MAX_OUTPUT_TOKENS = 3072

LEVEL_POINTS: dict[str, float] = {"strong": 1.0, "partial": 0.5, "none": 0.0}
PRIORITY_WEIGHTS: dict[str, int] = {"must": 2, "nice": 1}

# "C12"; surrounding brackets are tolerated because the prompt shows labels as "[C12]".
_CHUNK_LABEL = re.compile(r"^\[?C(\d+)\]?$")
_MAX_FLAGGED_LABEL = 20


class NoProfileError(Exception):
    """The user has no chunks, so there is nothing to match against."""


@dataclass
class ValidatedMatch:
    requirement_id: int
    level: MatchLevel
    rationale: str
    evidence_chunk_ids: list[int] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class FitRun:
    analysis: FitAnalysis
    # The raw model output and usage, before validation (the fit eval measures both).
    parsed: Parsed[FitMatchOutput]
    shown_chunk_ids: frozenset[int]
    # Requirement id → chunk ids retrieved for it, best first.
    candidates: dict[int, list[int]]


def requirement_label(index: int) -> str:
    return f"R{index + 1}"


def validate_matches(
    output: FitMatchOutput,
    requirement_ids: Sequence[int],
    shown_chunk_ids: set[int] | frozenset[int],
) -> list[ValidatedMatch]:
    """Enforce the citation rules on the model output; one match per requirement, in order.

    - A citation is valid only if it names a chunk shown to the model; others are dropped and
      flagged `invalid_citation:<label>`. Valid ones beyond MAX_CITATIONS are cut (the model
      lists the most relevant first) and flagged `too_many_citations`.
    - A `strong` or `partial` level with no valid citation is downgraded to `none` and flagged
      `uncited_<level>`: a match nobody can check isn't presented as one.
    - A requirement the model skipped becomes `none` + `not_assessed`; a repeated one keeps
      the first entry + `duplicate`; entries for unknown labels are dropped.
    """
    by_label = {requirement_label(i): req_id for i, req_id in enumerate(requirement_ids)}
    validated: dict[int, ValidatedMatch] = {}

    for entry in output.matches:
        req_id = by_label.get(entry.requirement)
        if req_id is None:
            logger.warning("%s: dropped a match for unknown label %r", ROUTE, entry.requirement)
            continue
        if req_id in validated:
            if "duplicate" not in validated[req_id].flags:
                validated[req_id].flags.append("duplicate")
            continue

        flags: list[str] = []
        cited: list[int] = []
        for raw in entry.evidence_chunk_ids:
            m = _CHUNK_LABEL.match(raw.strip())
            chunk_id = int(m.group(1)) if m else None
            if chunk_id is None or chunk_id not in shown_chunk_ids:
                flags.append(f"invalid_citation:{raw.strip()[:_MAX_FLAGGED_LABEL]}")
            elif chunk_id not in cited:
                cited.append(chunk_id)
        if len(cited) > MAX_CITATIONS:
            cited = cited[:MAX_CITATIONS]
            flags.append("too_many_citations")

        level: MatchLevel = entry.level
        rationale = entry.rationale
        if level != "none" and not cited:
            flags.append(f"uncited_{level}")
            rationale = (
                f"Rated {level} by the model without valid evidence, so it counts as a gap. "
                f"{rationale}"
            )
            level = "none"
        validated[req_id] = ValidatedMatch(req_id, level, rationale, cited, flags)

    return [
        validated.get(req_id)
        or ValidatedMatch(req_id, "none", "Not assessed by the model.", flags=["not_assessed"])
        for req_id in requirement_ids
    ]


def score(matches: Sequence[ValidatedMatch], priorities: Mapping[int, str]) -> int:
    """Overall fit, 0-100: points strong 1, partial 0.5, none 0; weights must 2, nice 1."""
    total = sum(PRIORITY_WEIGHTS[priorities[m.requirement_id]] for m in matches)
    if total == 0:
        return 0
    earned = sum(
        PRIORITY_WEIGHTS[priorities[m.requirement_id]] * LEVEL_POINTS[m.level] for m in matches
    )
    return round(100 * earned / total)


def analyze_job(
    session: Session,
    llm: LLM,
    embedder: Embedder | None,
    user_id: uuid.UUID,
    job: Job,
    model: str | None = None,
) -> FitRun:
    """Run the pipeline for `job` and add the analysis to the session (not committed).

    Nothing is added if the LLM call fails. Raises `NoProfileError` before any LLM call when
    the user has no chunks, and `LLMError` from the match call.
    """
    requirements: list[Requirement] = list(job.requirements)
    if not session.scalar(select(exists().where(Chunk.user_id == user_id))):
        raise NoProfileError("Upload a résumé or notes before running a fit analysis.")

    hits_per_req, degraded = search_many(session, embedder, user_id, [r.text for r in requirements])
    candidates = {
        r.id: [hit.chunk_id for hit in hits]
        for r, hits in zip(requirements, hits_per_req, strict=True)
    }
    evidence: dict[int, prompt.Evidence] = {}
    for hits in hits_per_req:
        for hit in hits:
            evidence.setdefault(
                hit.chunk_id, prompt.Evidence(hit.chunk_id, hit.filename, hit.section, hit.text)
            )
    built = prompt.build(
        [
            prompt.RequirementInput(requirement_label(i), r.priority, r.text, candidates[r.id])
            for i, r in enumerate(requirements)
        ],
        list(evidence.values()),
    )

    parsed = llm.parse(
        FitMatchOutput,
        route=ROUTE,
        prompt=built,
        user_id=user_id,
        model=model,
        max_tokens=MAX_OUTPUT_TOKENS,
    )

    shown = frozenset(evidence)
    matches = validate_matches(parsed.value, [r.id for r in requirements], shown)
    flag_counts = Counter(f.split(":", 1)[0] for m in matches for f in m.flags)
    if flag_counts:
        logger.info("%s: job %s validator flags %s", ROUTE, job.id, dict(flag_counts))

    analysis = FitAnalysis(
        job_id=job.id,
        user_id=user_id,
        overall_score=score(matches, {r.id: r.priority for r in requirements}),
        model=parsed.model,
        prompt_version=built.version,
        degraded=degraded,
        cost_usd=parsed.cost_usd,
        matches=[
            RequirementMatch(
                requirement_id=m.requirement_id,
                level=m.level,
                rationale=m.rationale,
                evidence_chunk_ids=m.evidence_chunk_ids,
                flags=m.flags,
            )
            for m in matches
        ],
    )
    session.add(analysis)
    return FitRun(analysis, parsed, shown, candidates)
