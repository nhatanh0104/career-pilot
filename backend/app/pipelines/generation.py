"""Grounded generation (cover letter, résumé suggestions), a fixed pipeline: per-requirement
hybrid retrieval → one generation call returning claims with citations → citation validator →
one verifier call judging each claim against only its own cited excerpts → verdict validator →
a `GeneratedDoc` row (the caller commits).

Unsupported claims are kept and flagged, not removed: the UI shows them marked so the user
decides, and the eval can measure how many the verifier catches. The validators are pure
functions so they can be tested with crafted bad outputs and without a database.
"""

import logging
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from types import ModuleType

from sqlalchemy import exists, select
from sqlalchemy.orm import Session

from app.embeddings.voyage import Embedder
from app.llm import LLM, Parsed
from app.llm.prompts import generate_cover_letter, suggest_resume_bullets, verify_claims
from app.llm.prompts.generate_cover_letter import RequirementInput
from app.models import Chunk, GeneratedDoc, Job, Requirement
from app.pipelines.citations import collect_evidence, validate_citations
from app.pipelines.fit_analysis import NoProfileError, requirement_label
from app.retrieval.search import search_many
from app.schemas.generation import ClaimSetOutput, ClaimVerdict, ClaimVerdicts, GeneratedKind

logger = logging.getLogger(__name__)

__all__ = [
    "GenerationRun",
    "NoProfileError",
    "ValidatedClaim",
    "apply_verdicts",
    "claim_label",
    "generate_document",
    "validate_claims",
]

ROUTES: dict[str, str] = {
    "cover_letter": "generate_cover_letter",
    "resume_suggestions": "suggest_resume_bullets",
}
PROMPTS: dict[str, ModuleType] = {
    "cover_letter": generate_cover_letter,
    "resume_suggestions": suggest_resume_bullets,
}
VERIFY_ROUTE = "verify_claims"
# A 350-word letter as ~20 claims with citations is ~1.5k tokens; verdicts are smaller.
MAX_OUTPUT_TOKENS = 3072


@dataclass
class ValidatedClaim:
    text: str
    paragraph: int
    requirement_id: int | None
    evidence_chunk_ids: list[int] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    # Set by `apply_verdicts`; "unsupported" until the verifier says otherwise.
    verdict: ClaimVerdict = "unsupported"
    reason: str = ""


@dataclass(frozen=True)
class GenerationRun:
    doc: GeneratedDoc
    # The raw outputs and usage, before validation (the eval measures both).
    generated: Parsed[ClaimSetOutput]
    verified: Parsed[ClaimVerdicts]
    shown_chunk_ids: frozenset[int]
    claims: list[ValidatedClaim]


def claim_label(index: int) -> str:
    return f"K{index + 1}"


def validate_claims(
    output: ClaimSetOutput,
    requirement_ids: Sequence[int],
    shown_chunk_ids: set[int] | frozenset[int],
) -> list[ValidatedClaim]:
    """Citation rules on the generated claims, in order (same rules as fit analysis):
    a citation must name a shown chunk (else dropped + `invalid_citation:<label>`), at most
    MAX_CITATIONS are kept (+ `too_many_citations`). A requirement label that doesn't exist
    becomes `requirement_id=None` + `unknown_requirement`."""
    by_label = {requirement_label(i): req_id for i, req_id in enumerate(requirement_ids)}
    claims = []
    for entry in output.claims:
        cited, flags = validate_citations(entry.evidence_chunk_ids, shown_chunk_ids)
        req_id = None
        if entry.requirement:
            req_id = by_label.get(entry.requirement.strip())
            if req_id is None:
                flags.append("unknown_requirement")
        claims.append(ValidatedClaim(entry.text, entry.paragraph, req_id, cited, flags))
    return claims


def apply_verdicts(claims: list[ValidatedClaim], output: ClaimVerdicts) -> list[ValidatedClaim]:
    """Attach the verifier's verdicts (by `K<n>` label) to the claims, in place.

    - A claim the verifier skipped stays `unsupported` + `not_verified`; a repeated label
      keeps the first verdict; unknown labels are dropped.
    - A claim with no valid citation can't be `supported`/`partial`, whatever the verifier
      said: it becomes `unsupported` + `uncited`. It can still be `no_claim`.
    - An uncited `no_claim` the writer tied to a requirement keeps its verdict but is flagged
      `uncited_no_claim`: the writer meant it as evidence for the requirement, so the UI shows
      it as unchecked. (Turning these into `unsupported` would catch c11 but also flag c07, an
      honest opener, on the 30 gold claims; docs/DECISIONS.md, D18.)
    """
    by_label = {claim_label(i): claim for i, claim in enumerate(claims)}
    seen: set[str] = set()
    for entry in output.verdicts:
        claim = by_label.get(entry.claim)
        if claim is None:
            logger.warning("%s: dropped a verdict for unknown label %r", VERIFY_ROUTE, entry.claim)
            continue
        if entry.claim in seen:
            continue
        seen.add(entry.claim)
        claim.verdict, claim.reason = entry.verdict, entry.reason
        if entry.verdict in ("supported", "partial") and not claim.evidence_chunk_ids:
            claim.flags.append("uncited")
            claim.verdict = "unsupported"
            claim.reason = f"No valid evidence was cited, so this can't be checked. {entry.reason}"
        elif (
            entry.verdict == "no_claim"
            and not claim.evidence_chunk_ids
            and claim.requirement_id is not None
        ):
            claim.flags.append("uncited_no_claim")

    for label, claim in by_label.items():
        if label not in seen:
            claim.flags.append("not_verified")
            claim.reason = "The verifier didn't check this claim; treat it as unsupported."
    return claims


def generate_document(
    session: Session,
    llm: LLM,
    embedder: Embedder | None,
    user_id: uuid.UUID,
    job: Job,
    kind: GeneratedKind,
    model: str | None = None,
    verifier_model: str | None = None,
) -> GenerationRun:
    """Generate and verify a `kind` document for `job` and add it to the session (not
    committed). `model` defaults to MODEL_MAIN, `verifier_model` to MODEL_JUDGE.

    Nothing is added if either LLM call fails. Raises `NoProfileError` before any LLM call
    when the user has no chunks, and `LLMError` from either call.
    """
    requirements: list[Requirement] = list(job.requirements)
    if not session.scalar(select(exists().where(Chunk.user_id == user_id))):
        raise NoProfileError("Upload a résumé or notes before generating documents.")

    hits_per_req, degraded = search_many(session, embedder, user_id, [r.text for r in requirements])
    evidence = collect_evidence(hits_per_req)
    built = PROMPTS[kind].build(
        job.title,
        job.company,
        job.jd_text,
        [
            RequirementInput(requirement_label(i), r.priority, r.text)
            for i, r in enumerate(requirements)
        ],
        list(evidence.values()),
    )
    generated = llm.parse(
        ClaimSetOutput,
        route=ROUTES[kind],
        prompt=built,
        user_id=user_id,
        model=model,
        max_tokens=MAX_OUTPUT_TOKENS,
    )

    shown = frozenset(evidence)
    claims = validate_claims(generated.value, [r.id for r in requirements], shown)
    verify_prompt = verify_claims.build(
        [
            verify_claims.ClaimInput(
                claim_label(i), c.text, [evidence[cid] for cid in c.evidence_chunk_ids]
            )
            for i, c in enumerate(claims)
        ]
    )
    verified = llm.parse(
        ClaimVerdicts,
        route=VERIFY_ROUTE,
        prompt=verify_prompt,
        user_id=user_id,
        model=verifier_model or llm.judge_model,
        max_tokens=MAX_OUTPUT_TOKENS,
    )
    apply_verdicts(claims, verified.value)

    verdicts = Counter(c.verdict for c in claims)
    flags = Counter(f.split(":", 1)[0] for c in claims for f in c.flags)
    logger.info(
        "%s: job %s verdicts %s flags %s", ROUTES[kind], job.id, dict(verdicts), dict(flags)
    )

    doc = GeneratedDoc(
        job_id=job.id,
        user_id=user_id,
        kind=kind,
        content={"claims": [asdict(c) for c in claims]},
        model=generated.model,
        prompt_version=built.version,
        verifier_model=verified.model,
        verifier_prompt_version=verify_prompt.version,
        degraded=degraded,
        cost_usd=generated.cost_usd + verified.cost_usd,
    )
    session.add(doc)
    return GenerationRun(doc, generated, verified, shown, claims)
