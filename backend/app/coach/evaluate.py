"""Answer evaluation: the interview coach's bounded tool loop → validator → the evaluation
written onto the turn (the caller commits).

Unlike fit analysis this is not a fixed pipeline: deciding what to look up (which claims to
check, whether the requirement's fit assessment or the weakness history matters) is the task,
so the model drives the tools (PLAN §2). The guardrails are in `LLM.run_tools` (iteration cap,
forced final result, tool errors as results) and here (citations ⊆ chunks the coach saw,
tags from the fixed taxonomy, overall score computed in code).
"""

import logging
import uuid
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from sqlalchemy import func, text
from sqlalchemy.orm import Session

from app.coach.taxonomy import WeaknessTag, ordered
from app.coach.tools import COACH_TOOLS, CoachContext, load_excerpts
from app.embeddings.voyage import Embedder
from app.llm import LLM, ToolRun, ToolStep
from app.llm.client import Prompt
from app.llm.prompts import evaluate_answer as prompt
from app.llm.prompts.common import Evidence
from app.models import InterviewTurn
from app.pipelines.citations import validate_citations
from app.pipelines.fit_analysis import requirement_label
from app.pipelines.interview import latest_levels
from app.schemas.interviews import AnswerEvaluation, AnswerScores

logger = logging.getLogger(__name__)

__all__ = [
    "MAX_ITERATIONS",
    "ROUTE",
    "EvaluationRun",
    "NotAnsweredError",
    "ValidatedEvaluation",
    "build_prompt",
    "coach_steps",
    "evaluate_turn",
    "overall_score",
    "validate_evaluation",
]

ROUTE = "evaluate_answer"
# PLAN: ≤ 6 iterations; the last one forces the result.
MAX_ITERATIONS = 6
# Feedback + outline are ~400 tokens; slack for models that write text before tool calls.
MAX_OUTPUT_TOKENS = 2048
# Every tool is a DB read; the search's Voyage call has its own timeout.
STATEMENT_TIMEOUT = "5s"


class NotAnsweredError(Exception):
    """The turn has no answer to evaluate."""


@dataclass(frozen=True)
class ValidatedEvaluation:
    scores: AnswerScores
    overall: Decimal
    weakness_tags: list[WeaknessTag]
    feedback: str
    improved_answer_outline: list[str]
    evidence_chunk_ids: list[int]
    flags: list[str]


@dataclass(frozen=True)
class EvaluationRun:
    turn: InterviewTurn
    # The raw loop result before validation (the eval measures both).
    run: ToolRun[AnswerEvaluation]
    evaluation: ValidatedEvaluation
    seen_chunk_ids: frozenset[int]
    degraded: bool


def overall_score(scores: AnswerScores) -> Decimal:
    """Mean of the four 1-5 scores, one decimal (half up)."""
    total = scores.structure + scores.relevance + scores.specificity + scores.evidence
    return (Decimal(total) / 4).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)


def validate_evaluation(
    output: AnswerEvaluation, seen_chunk_ids: set[int] | frozenset[int]
) -> ValidatedEvaluation:
    """Citations follow the shared rules (only chunks the coach saw; extras cut, both
    flagged); tags are deduplicated and put in taxonomy order. The schema already limits
    tags to the taxonomy and scores to 1-5."""
    cited, flags = validate_citations(output.evidence_chunk_ids, seen_chunk_ids)
    return ValidatedEvaluation(
        scores=output.scores,
        overall=overall_score(output.scores),
        weakness_tags=ordered(list(output.weakness_tags)),
        feedback=output.feedback,
        improved_answer_outline=list(output.improved_answer_outline),
        evidence_chunk_ids=cited,
        flags=flags,
    )


def coach_steps(steps: list[ToolStep]) -> list[dict[str, Any]]:
    """The tool calls as stored on the turn: arguments and returned chunk ids, never the
    excerpt text."""
    return [
        {
            "iteration": s.iteration,
            "tool": s.tool,
            "args": s.args,
            "ok": s.ok,
            "error": s.error,
            "chunk_ids": (s.data or {}).get("chunk_ids", []) if isinstance(s.data, dict) else [],
        }
        for s in steps
    ]


def build_prompt(
    session: Session, user_id: uuid.UUID, turn: InterviewTurn
) -> tuple[Prompt, list[Evidence]]:
    """The coach's prompt for an answered turn, and the excerpts the question cited (shown in
    it, so the result may cite them)."""
    assert turn.answer is not None
    job = turn.session.job
    requirements = list(job.requirements)
    index = next(i for i, r in enumerate(requirements) if r.id == turn.requirement_id)
    levels = latest_levels(session, user_id, job.id)
    cited = load_excerpts(session, user_id, turn.evidence_chunk_ids)
    built = prompt.build(
        prompt.TurnInput(
            job_title=job.title,
            job_company=job.company,
            label=requirement_label(index),
            priority=turn.requirement.priority,
            requirement=turn.requirement.text,
            gap=levels.get(turn.requirement_id) == "none",
            kind=turn.kind,
            question=turn.question,
            rubric_hints=list(turn.rubric_hints),
            answer=turn.answer,
        ),
        cited,
    )
    return built, cited


def evaluate_turn(
    session: Session,
    llm: LLM,
    embedder: Embedder | None,
    user_id: uuid.UUID,
    turn: InterviewTurn,
    model: str | None = None,
) -> EvaluationRun:
    """Evaluate the turn's answer and write the result onto it (not committed). Nothing is
    written if the loop fails. `turn.session.job.requirements` must be loadable.

    Raises `NotAnsweredError` before any LLM call, and `LLMError` from the loop
    (`LLMLoopExhausted` when no valid result came within MAX_ITERATIONS turns).
    """
    if turn.answer is None:
        raise NotAnsweredError("Answer the question before asking for feedback.")
    built, cited = build_prompt(session, user_id, turn)
    ctx = CoachContext(
        session,
        embedder,
        user_id,
        turn.session.job,
        turn.id,
        seen_chunk_ids={e.chunk_id for e in cited},
    )
    # Lasts until the request's transaction ends (commit or rollback).
    session.execute(text(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'"))
    run = llm.run_tools(
        AnswerEvaluation,
        tools=COACH_TOOLS,
        execute=ctx.execute,
        route=ROUTE,
        prompt=built,
        user_id=user_id,
        model=model or llm.coach_model,
        max_iterations=MAX_ITERATIONS,
        max_tokens=MAX_OUTPUT_TOKENS,
    )
    evaluation = validate_evaluation(run.value, ctx.seen_chunk_ids)
    logger.info(
        "%s: turn %s overall %s tags %s in %d turns (%d tool calls%s)",
        ROUTE,
        turn.id,
        evaluation.overall,
        evaluation.weakness_tags,
        run.iterations,
        sum(s.tool != "submit_result" for s in run.steps),
        ", forced" if run.forced else "",
    )

    turn.scores = evaluation.scores.model_dump()
    turn.overall_score = evaluation.overall
    turn.weakness_tags = list(evaluation.weakness_tags)
    turn.feedback = evaluation.feedback
    turn.improved_answer_outline = evaluation.improved_answer_outline
    turn.evaluation_chunk_ids = evaluation.evidence_chunk_ids
    turn.evaluation_flags = evaluation.flags
    turn.coach_steps = coach_steps(run.steps)
    turn.evaluation_model = run.model
    turn.evaluation_prompt_version = built.version
    turn.evaluation_cost_usd = run.cost_usd
    turn.evaluated_at = func.now()
    return EvaluationRun(
        turn, run, evaluation, frozenset(ctx.seen_chunk_ids), degraded=ctx.degraded
    )
