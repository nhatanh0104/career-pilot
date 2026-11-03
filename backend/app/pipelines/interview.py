"""Interview questions, a fixed pipeline: code picks the requirements to practise (must-have
gaps first) → per-requirement hybrid retrieval → one question-writing call → validator →
an `InterviewSession` with one `InterviewTurn` per question (the caller commits).

Answers are stored on the turns later; evaluating them is a separate step. The selection
and the validator are pure functions so they can be tested without a database.
"""

import logging
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from sqlalchemy import exists, select
from sqlalchemy.orm import Session

from app.embeddings.voyage import Embedder
from app.llm import LLM, Parsed
from app.llm.prompts import generate_interview_questions as prompt
from app.models import (
    Chunk,
    FitAnalysis,
    InterviewSession,
    InterviewTurn,
    Job,
    Requirement,
    RequirementMatch,
)
from app.pipelines.citations import collect_evidence, validate_citations
from app.pipelines.fit_analysis import NoProfileError, requirement_label
from app.retrieval.search import search_many
from app.schemas.interviews import InterviewKind, InterviewQuestionSet

logger = logging.getLogger(__name__)

__all__ = [
    "InterviewRun",
    "NoProfileError",
    "NoQuestionsError",
    "NoRequirementsError",
    "ValidatedQuestion",
    "assign_kinds",
    "latest_levels",
    "select_requirements",
    "start_interview",
    "validate_questions",
]

ROUTE = "generate_interview_questions"
# ~200 tokens per question with hints, times 8, with slack.
MAX_OUTPUT_TOKENS = 2048
GAP_LEVELS = frozenset({"none", "partial"})
# Requirement categories a past-situation story fits, best first; others follow in asking order.
BEHAVIORAL_CATEGORIES = ("soft", "practice", "experience_years", "domain", "education")


class NoRequirementsError(Exception):
    """The job has no requirements, so there is nothing to ask about."""


class NoQuestionsError(Exception):
    """The model returned no usable question (all for unknown or repeated requirements)."""


@dataclass
class ValidatedQuestion:
    requirement_id: int
    kind: InterviewKind
    question: str
    rubric_hints: list[str]
    evidence_chunk_ids: list[int] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class InterviewRun:
    session: InterviewSession
    # The raw model output and usage, before validation (the eval measures both).
    parsed: Parsed[InterviewQuestionSet]
    picked: list[Requirement]
    shown_chunk_ids: frozenset[int]
    questions: list[ValidatedQuestion]


def select_requirements(
    requirements: Sequence[Requirement], levels: Mapping[int, str], count: int
) -> list[Requirement]:
    """The `count` requirements most worth practising, in asking order: must-haves before
    nice-to-haves, and within each, the ones the latest fit analysis rated `none`/`partial`
    (gaps) first; ties keep the job's order. `levels` is empty when there is no analysis."""

    def rank(r: Requirement) -> tuple[int, int, int]:
        return (r.priority != "must", levels.get(r.id) not in GAP_LEVELS, r.ordinal)

    return sorted(requirements, key=rank)[:count]


def behavioral_target(count: int) -> int:
    """Behavioral questions wanted in a session of `count`: 2 from 4 questions, else 1."""
    return 2 if count >= 4 else 1


def assign_kinds(
    picked: Sequence[Requirement], levels: Mapping[int, str]
) -> dict[int, InterviewKind]:
    """The kind each picked requirement gets (prompt v5; the model ignored a session-level
    "mix the kinds" rule). A gap (`none`) is always technical: an approach question, never
    "tell me about a time". Of the rest, `behavioral_target` become behavioral, preferring
    BEHAVIORAL_CATEGORIES, then the asking order; the others are technical."""
    shown = [r for r in picked if levels.get(r.id) != "none"]

    def fit(item: tuple[int, Requirement]) -> tuple[int, int]:
        i, r = item
        cat = r.category
        return (BEHAVIORAL_CATEGORIES.index(cat) if cat in BEHAVIORAL_CATEGORIES else 99, i)

    ranked = [r for _, r in sorted(enumerate(shown), key=fit)]
    behavioral = {r.id for r in ranked[: behavioral_target(len(picked))]}
    return {r.id: "behavioral" if r.id in behavioral else "technical" for r in picked}


def validate_questions(
    output: InterviewQuestionSet,
    labels: Mapping[str, int],
    shown_chunk_ids: set[int] | frozenset[int],
    kinds: Mapping[int, InterviewKind] | None = None,
) -> list[ValidatedQuestion]:
    """Keep one question per picked requirement, in the picked order (`labels`: `R<n>` →
    requirement id, in asking order).

    - A question for a label that wasn't asked for is dropped; a requirement asked twice keeps
      its first question. Both are only logged: the turn simply doesn't exist.
    - Citations follow the shared rules: an id that wasn't shown is dropped and flagged
      `invalid_citation:<label>`, more than MAX_CITATIONS are cut + `too_many_citations`.
    - A question of another kind than `kinds` asked for keeps the model's kind (it describes
      the text) and is flagged `kind_mismatch`.
    - Raises `NoQuestionsError` when nothing usable is left.
    """
    by_req: dict[int, ValidatedQuestion] = {}
    dropped: Counter[str] = Counter()
    for entry in output.questions:
        req_id = labels.get(entry.requirement)
        if req_id is None:
            dropped["unknown_requirement"] += 1
            continue
        if req_id in by_req:
            dropped["duplicate"] += 1
            continue
        cited, flags = validate_citations(entry.evidence_chunk_ids, shown_chunk_ids)
        if kinds and kinds.get(req_id, entry.kind) != entry.kind:
            flags.append("kind_mismatch")
        by_req[req_id] = ValidatedQuestion(
            req_id, entry.kind, entry.question, list(entry.rubric_hints), cited, flags
        )
    if dropped:
        logger.warning("%s: dropped questions %s", ROUTE, dict(dropped))
    questions = [by_req[req_id] for req_id in labels.values() if req_id in by_req]
    if not questions:
        raise NoQuestionsError("The AI model returned no usable interview question. Try again.")
    if len(questions) < len(labels):
        logger.info("%s: %d of %d requirements got a question", ROUTE, len(questions), len(labels))
    return questions


def latest_levels(session: Session, user_id: uuid.UUID, job_id: int) -> dict[int, str]:
    """Requirement id → level from the job's newest fit analysis; empty if there is none."""
    analysis_id = session.scalar(
        select(FitAnalysis.id)
        .where(FitAnalysis.job_id == job_id, FitAnalysis.user_id == user_id)
        .order_by(FitAnalysis.created_at.desc(), FitAnalysis.id.desc())
        .limit(1)
    )
    if analysis_id is None:
        return {}
    rows = session.execute(
        select(RequirementMatch.requirement_id, RequirementMatch.level).where(
            RequirementMatch.analysis_id == analysis_id
        )
    )
    return {req_id: level for req_id, level in rows}


def start_interview(
    session: Session,
    llm: LLM,
    embedder: Embedder | None,
    user_id: uuid.UUID,
    job: Job,
    question_count: int,
    model: str | None = None,
) -> InterviewRun:
    """Write the questions for a new session on `job` and add it to the session (not
    committed). Nothing is added if the LLM call fails.

    Raises `NoRequirementsError` / `NoProfileError` before any LLM call, `LLMError` from the
    call and `NoQuestionsError` when no question survives validation.
    """
    requirements: list[Requirement] = list(job.requirements)
    if not requirements:
        raise NoRequirementsError("This job has no requirements to ask about.")
    if not session.scalar(select(exists().where(Chunk.user_id == user_id))):
        raise NoProfileError("Upload a résumé or notes before starting an interview.")

    levels = latest_levels(session, user_id, job.id)
    picked = select_requirements(requirements, levels, question_count)
    # Labels index the full requirement list, so "R3" means the same requirement on every route.
    label_of = {r.id: requirement_label(i) for i, r in enumerate(requirements)}
    kinds = assign_kinds(picked, levels)
    hits_per_req, degraded = search_many(session, embedder, user_id, [r.text for r in picked])
    evidence = collect_evidence(hits_per_req)
    built = prompt.build(
        job.title,
        job.company,
        job.jd_text,
        [
            prompt.RequirementInput(
                label_of[r.id], r.priority, r.text, kinds[r.id], gap=levels.get(r.id) == "none"
            )
            for r in picked
        ],
        list(evidence.values()),
    )
    parsed = llm.parse(
        InterviewQuestionSet,
        route=ROUTE,
        prompt=built,
        user_id=user_id,
        model=model or llm.interview_model,
        max_tokens=MAX_OUTPUT_TOKENS,
    )

    shown = frozenset(evidence)
    questions = validate_questions(
        parsed.value, {label_of[r.id]: r.id for r in picked}, shown, kinds
    )
    kinds = Counter(q.kind for q in questions)
    cited = sum(bool(q.evidence_chunk_ids) for q in questions)
    logger.info(
        "%s: job %s %d questions %s, %d citing evidence",
        ROUTE,
        job.id,
        len(questions),
        dict(kinds),
        cited,
    )

    interview = InterviewSession(
        job_id=job.id,
        user_id=user_id,
        model=parsed.model,
        prompt_version=built.version,
        degraded=degraded,
        cost_usd=parsed.cost_usd,
        turns=[
            InterviewTurn(
                user_id=user_id,
                requirement_id=q.requirement_id,
                ordinal=i,
                kind=q.kind,
                question=q.question,
                rubric_hints=q.rubric_hints,
                evidence_chunk_ids=q.evidence_chunk_ids,
                flags=q.flags,
            )
            for i, q in enumerate(questions)
        ],
    )
    session.add(interview)
    return InterviewRun(interview, parsed, picked, shown, questions)
