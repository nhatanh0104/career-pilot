"""Fit analysis, a fixed pipeline: per-requirement hybrid retrieval → one batched match call →
citation validator → score formula → `FitAnalysis` rows (the caller commits).

The validator and the score are pure functions so they can be tested with crafted bad
outputs and without a database.
"""

import logging
import uuid
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from sqlalchemy import exists, select
from sqlalchemy.orm import Session

from app.embeddings.voyage import Embedder
from app.llm import LLM, LLMError, Parsed
from app.llm.client import Prompt
from app.llm.pricing import Usage
from app.llm.prompts import match_requirements as prompt
from app.models import Chunk, FitAnalysis, Job, Requirement, RequirementMatch
from app.pipelines.citations import collect_evidence, validate_citations
from app.retrieval.search import search_many
from app.schemas.fit import FitMatchOutput, MatchLevel
from app.schemas.search import SearchHit

logger = logging.getLogger(__name__)

ROUTE = "match_requirements"
# About 150 tokens per requirement, times 15, with slack.
MAX_OUTPUT_TOKENS = 3072

LEVEL_POINTS: dict[str, float] = {"strong": 1.0, "partial": 0.5, "none": 0.0}
PRIORITY_WEIGHTS: dict[str, int] = {"must": 2, "nice": 1}

# (session, embedder, user_id, requirement texts) → (hits per requirement, degraded).
Retriever = Callable[
    [Session, Embedder | None, uuid.UUID, list[str]], tuple[list[list[SearchHit]], bool]
]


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
    labels: Sequence[str] | None = None,
) -> list[ValidatedMatch]:
    """Enforce the citation rules on the model output; one match per requirement, in order.

    - A citation is valid only if it names a chunk shown to the model; others are dropped and
      flagged `invalid_citation:<label>`. Valid ones beyond MAX_CITATIONS are cut (the model
      lists the most relevant first) and flagged `too_many_citations`.
    - A `strong` or `partial` level with no valid citation is downgraded to `none` and flagged
      `uncited_<level>`: a match nobody can check isn't presented as one.
    - A requirement the model skipped becomes `none` + `not_assessed`; a repeated one keeps
      the first entry + `duplicate`; entries for unknown labels are dropped.

    `labels` are the requirements' prompt labels (default R1..Rn; a retry of skipped
    requirements keeps their labels from the full list).
    """
    labels = labels or [requirement_label(i) for i in range(len(requirement_ids))]
    by_label = dict(zip(labels, requirement_ids, strict=True))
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

        cited, flags = validate_citations(entry.evidence_chunk_ids, shown_chunk_ids)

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


def combine_parsed(
    first: Parsed[FitMatchOutput], retry: Parsed[FitMatchOutput]
) -> Parsed[FitMatchOutput]:
    """One record of both match calls: matches concatenated, usage and cost added up."""
    a, b = first.usage, retry.usage
    return Parsed(
        # Not re-validated: the two lists can together exceed the per-call maximum.
        value=FitMatchOutput.model_construct(matches=[*first.value.matches, *retry.value.matches]),
        model=first.model,
        usage=Usage(
            input_tokens=a.input_tokens + b.input_tokens,
            output_tokens=a.output_tokens + b.output_tokens,
            cache_read_tokens=a.cache_read_tokens + b.cache_read_tokens,
            cache_write_tokens=a.cache_write_tokens + b.cache_write_tokens,
        ),
        cost_usd=first.cost_usd + retry.cost_usd,
        latency_ms=first.latency_ms + retry.latency_ms,
        attempts=first.attempts + retry.attempts,
    )


def analyze_job(
    session: Session,
    llm: LLM,
    embedder: Embedder | None,
    user_id: uuid.UUID,
    job: Job,
    model: str | None = None,
    retrieve: Retriever | None = None,
    hints: bool = True,
) -> FitRun:
    """Run the pipeline for `job` and add the analysis to the session (not committed).

    Nothing is added if the LLM call fails. Raises `NoProfileError` before any LLM call when
    the user has no chunks, and `LLMError` from the match call. `retrieve` and `hints` exist
    for the eval's ablations (other retrieval modes, the full-context baseline); the app
    always uses hybrid `search_many` with the per-requirement hint lists.
    """
    requirements: list[Requirement] = list(job.requirements)
    if not session.scalar(select(exists().where(Chunk.user_id == user_id))):
        raise NoProfileError("Upload a résumé or notes before running a fit analysis.")

    hits_per_req, degraded = (retrieve or search_many)(
        session, embedder, user_id, [r.text for r in requirements]
    )
    candidates = {
        r.id: [hit.chunk_id for hit in hits]
        for r, hits in zip(requirements, hits_per_req, strict=True)
    }
    evidence = collect_evidence(hits_per_req)
    inputs = [
        prompt.RequirementInput(requirement_label(i), r.priority, r.text, candidates[r.id])
        for i, r in enumerate(requirements)
    ]
    built = prompt.build(inputs, list(evidence.values()), hints=hints)

    def match(prompt_: Prompt) -> Parsed[FitMatchOutput]:
        return llm.parse(
            FitMatchOutput,
            route=ROUTE,
            prompt=prompt_,
            user_id=user_id,
            model=model,
            max_tokens=MAX_OUTPUT_TOKENS,
        )

    parsed = match(built)
    shown = frozenset(evidence)
    matches = validate_matches(parsed.value, [r.id for r in requirements], shown)

    # A run that skips requirements would score them as gaps (D17: jd10 67 → 33). Ask once
    # more for just those, under their original labels; the evidence prefix is unchanged, so
    # it's a cache hit where the model caches. If that fails too, they stay `not_assessed`.
    skipped = [i for i, m in enumerate(matches) if "not_assessed" in m.flags]
    if skipped:
        logger.info("%s: job %s retrying %d skipped requirements", ROUTE, job.id, len(skipped))
        try:
            retry = match(
                prompt.build([inputs[i] for i in skipped], list(evidence.values()), hints=hints)
            )
        except LLMError as exc:
            logger.warning("%s: retry of skipped requirements failed: %s", ROUTE, exc)
        else:
            redone = validate_matches(
                retry.value,
                [requirements[i].id for i in skipped],
                shown,
                labels=[inputs[i].label for i in skipped],
            )
            for i, m in zip(skipped, redone, strict=True):
                matches[i] = m
            parsed = combine_parsed(parsed, retry)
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
