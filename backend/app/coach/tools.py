"""The coach's read-only tools. Each runs in a SAVEPOINT, so a failing query (e.g. the
statement timeout) rolls back alone and comes back to the model as an error result, without
breaking the request's transaction. Every query is scoped to the user; `get_requirement` only
sees the session's job.
"""

import uuid
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.embeddings.voyage import Embedder
from app.llm import Tool, ToolError, ToolOutput
from app.llm.prompts.common import Evidence, escape_data, evidence_block
from app.models import (
    Chunk,
    Document,
    FitAnalysis,
    InterviewSession,
    InterviewTurn,
    Job,
    Requirement,
    RequirementMatch,
)
from app.pipelines.fit_analysis import requirement_label
from app.retrieval.search import search
from app.schemas.interviews import (
    GetRequirementArgs,
    GetWeaknessHistoryArgs,
    SearchExperienceArgs,
)

SEARCH_K = 5
REQUIREMENT_TAG = "requirement"

COACH_TOOLS = (
    Tool(
        "search_experience",
        "Search the candidate's résumé and notes (hybrid keyword + semantic search). Returns "
        f"up to {SEARCH_K} excerpts labeled [C<id>].",
        SearchExperienceArgs,
    ),
    Tool(
        "get_requirement",
        "Get one of the job's requirements by label (e.g. R2): its text, priority, category, "
        "and the latest fit analysis with the excerpts it cited.",
        GetRequirementArgs,
    ),
    Tool(
        "get_weakness_history",
        "Get the weakness tags and overall scores of the candidate's most recent earlier "
        "evaluated answers (all jobs), newest first, with tag counts.",
        GetWeaknessHistoryArgs,
    ),
)


def load_excerpts(session: Session, user_id: uuid.UUID, chunk_ids: Iterable[int]) -> list[Evidence]:
    """The user's chunks among `chunk_ids`, in the given order; deleted ones are skipped."""
    ids = list(dict.fromkeys(chunk_ids))
    if not ids:
        return []
    rows = session.execute(
        select(Chunk, Document.filename)
        .join(Document)
        .where(Chunk.id.in_(ids), Chunk.user_id == user_id)
    ).all()
    by_id = {c.id: Evidence(c.id, filename, c.section, c.text) for c, filename in rows}
    return [by_id[i] for i in ids if i in by_id]


@dataclass
class CoachContext:
    session: Session
    embedder: Embedder | None
    user_id: uuid.UUID
    job: Job
    # The turn being evaluated: left out of the weakness history.
    turn_id: int
    # Chunks the coach has seen (the question's citations, then every tool result): the only
    # ones its result may cite.
    seen_chunk_ids: set[int] = field(default_factory=set)
    degraded: bool = False

    def __post_init__(self) -> None:
        self._by_label = {requirement_label(i): r for i, r in enumerate(self.job.requirements)}
        self._handlers: dict[str, Callable[[Any], ToolOutput]] = {
            "search_experience": self._search_experience,
            "get_requirement": self._get_requirement,
            "get_weakness_history": self._get_weakness_history,
        }

    def execute(self, name: str, args: BaseModel) -> ToolOutput:
        handler = self._handlers[name]
        with self.session.begin_nested():
            return handler(args)

    def _search_experience(self, args: SearchExperienceArgs) -> ToolOutput:
        response = search(self.session, self.embedder, self.user_id, args.query, "hybrid", SEARCH_K)
        self.degraded |= response.degraded
        evidence = [Evidence(h.chunk_id, h.filename, h.section, h.text) for h in response.hits]
        self.seen_chunk_ids.update(e.chunk_id for e in evidence)
        text = evidence_block(evidence) if evidence else "No excerpt matches this query."
        return ToolOutput(
            text, {"chunk_ids": [e.chunk_id for e in evidence], "degraded": response.degraded}
        )

    def _get_requirement(self, args: GetRequirementArgs) -> ToolOutput:
        label = args.requirement.strip("[] ").upper()
        req = self._by_label.get(label)
        if req is None:
            known = f"R1-R{len(self._by_label)}"
            raise ToolError(f"Unknown requirement {args.requirement[:10]!r}: this job has {known}.")
        # The requirement text comes from the JD and the rationale from an LLM: both are data.
        lines = [f"{label} [{req.priority}] ({req.category}) {req.text}"]
        match = self._latest_match(req)
        cited: list[Evidence] = []
        if match is None:
            lines.append("No fit analysis has assessed this requirement yet.")
        else:
            lines.append(f"Latest fit analysis: {match.level}. {match.rationale}")
            cited = load_excerpts(self.session, self.user_id, match.evidence_chunk_ids)
            self.seen_chunk_ids.update(e.chunk_id for e in cited)
        body = escape_data("\n".join(lines), REQUIREMENT_TAG)
        text = f"<{REQUIREMENT_TAG}>\n{body}\n</{REQUIREMENT_TAG}>"
        if match is not None:
            text += "\n" + (evidence_block(cited) if cited else "It cited no excerpt.")
        return ToolOutput(text, {"chunk_ids": [e.chunk_id for e in cited]})

    def _latest_match(self, req: Requirement) -> RequirementMatch | None:
        analysis_id = (
            select(FitAnalysis.id)
            .where(FitAnalysis.job_id == self.job.id, FitAnalysis.user_id == self.user_id)
            .order_by(FitAnalysis.created_at.desc(), FitAnalysis.id.desc())
            .limit(1)
            .scalar_subquery()
        )
        return self.session.scalar(
            select(RequirementMatch).where(
                RequirementMatch.analysis_id == analysis_id,
                RequirementMatch.requirement_id == req.id,
            )
        )

    def _get_weakness_history(self, args: GetWeaknessHistoryArgs) -> ToolOutput:
        rows = self.session.execute(
            select(
                InterviewTurn.weakness_tags,
                InterviewTurn.overall_score,
                InterviewTurn.evaluated_at,
                InterviewTurn.kind,
                Job.title,
            )
            .join(InterviewSession, InterviewTurn.session_id == InterviewSession.id)
            .join(Job, Job.id == InterviewSession.job_id)
            .where(
                InterviewTurn.user_id == self.user_id,
                InterviewTurn.evaluated_at.is_not(None),
                InterviewTurn.id != self.turn_id,
            )
            .order_by(InterviewTurn.evaluated_at.desc(), InterviewTurn.id.desc())
            .limit(args.limit)
        ).all()
        if not rows:
            return ToolOutput("No earlier evaluated answers.", {"turns": 0, "counts": {}})
        counts: Counter[str] = Counter(tag for r in rows for tag in r.weakness_tags or [])
        lines = [f"The {len(rows)} most recent earlier evaluated answers, newest first:"]
        for r in rows:
            tags = ", ".join(r.weakness_tags or []) or "no weakness tagged"
            lines.append(
                f"- {r.evaluated_at:%Y-%m-%d}, {r.kind} question for {r.title}: "
                f"overall {r.overall_score}/5; {tags}"
            )
        summary = ", ".join(f"{tag}: {n}" for tag, n in counts.most_common()) or "none"
        lines.append(f"Tag counts: {summary}")
        return ToolOutput("\n".join(lines), {"turns": len(rows), "counts": dict(counts)})
