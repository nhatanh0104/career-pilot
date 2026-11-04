"""Reset the demo account: wipe its data, then load the made-up persona and two jobs.

    make seed-demo u=<demo user uuid>            # shows the target, changes nothing
    make seed-demo u=<demo user uuid> a=--yes    # does it

Runs against whatever DATABASE_URL / VOYAGE_API_KEY / MODEL_MAIN / AWS credentials are in the
environment (or backend/.env). The demo user itself is created in the Supabase dashboard.
Idempotent, so it doubles as the demo reset. Costs five Nova Lite calls (< $0.003) and six
coach evaluations on MODEL_COACH (Kimi K2.5, ~$0.02, about a minute).
"""

import argparse
import re
import uuid
from collections import Counter
from datetime import UTC, datetime, timedelta

from evals.coach import Answer, load_answers
from evals.common import DATA, find_profiles, load_jds, load_requirements
from sqlalchemy import delete
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from app.coach.evaluate import evaluate_turn
from app.config import get_settings
from app.db import get_sessionmaker
from app.embeddings.voyage import Embedder, EmbeddingError, EmbeddingNotConfigured, build_embedder
from app.ingestion.embed import embed_pending
from app.ingestion.service import ingest_document
from app.llm import LLM, LLMNotConfigured, build_llm
from app.models import Document, InterviewSession, InterviewTurn, Job, Requirement
from app.pipelines.extraction import new_job
from app.pipelines.fit_analysis import analyze_job
from app.pipelines.generation import GenerationRun, generate_document

PROFILE = "persona_sam"
# Synthetic postings with their tracker status; the first one gets an analysis and a cover
# letter.
JOBS = (("jd01", "saved"), ("jd02", "applied"))
# Mock interviews on jd01 from the coach eval's hand-written answers (evals/coach.py): a weak
# session two days ago, then a strong one, so the weakness dashboard shows a trend.
INTERVIEWS = ((("w1", "w2", "w4"), timedelta(days=2)), (("s1", "s2", "s4"), timedelta(0)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("user_id", type=uuid.UUID, help="the demo user's Supabase id")
    parser.add_argument("--yes", action="store_true", help="actually wipe and reseed")
    args = parser.parse_args()

    settings = get_settings()
    target = make_url(settings.database_url)
    print(f"Database: {target.host}:{target.port}/{target.database}  (ENV={settings.env})")
    print(f"User:     {args.user_id}")
    if not args.yes:
        print("Dry run: nothing changed. Pass --yes to wipe and reseed this user.")
        return

    try:
        embedder = build_embedder(settings)
        llm = build_llm(settings)
    except (EmbeddingNotConfigured, LLMNotConfigured) as exc:
        raise SystemExit(f"{exc} The seed needs Voyage and Bedrock.") from exc

    user_id = args.user_id
    jds = load_jds()
    try:
        with get_sessionmaker()() as session:
            # FKs cascade: chunks, requirements, fit analyses and their matches go too.
            session.execute(delete(Job).where(Job.user_id == user_id))
            session.execute(delete(Document).where(Document.user_id == user_id))
            session.commit()
            print("Wiped the user's jobs and documents.")

            # Store all files first, then embed every chunk in one batch: a free Voyage key
            # allows only ~3 requests a minute.
            (profile,) = find_profiles([PROFILE])
            for kind, path in profile.files():
                result = ingest_document(session, user_id, kind, path.name, path.read_bytes())
                chunks = result.document.chunk_count
                print(f"Uploaded {path.name} ({kind}): {chunks} chunks")
            try:
                embedded = embed_pending(session, embedder, user_id=user_id)
            except EmbeddingError as exc:
                raise SystemExit(f"{exc} Rerun the seed in a minute.") from exc
            print(f"Embedded {embedded} chunks.")

            for i, (jd_id, status) in enumerate(JOBS):
                jd = jds[jd_id]
                job = new_job(
                    llm,
                    user_id,
                    company=jd.company,
                    title=jd.title,
                    jd_text=(DATA / "jds" / jd.file).read_text(),
                )
                job.status = status
                session.add(job)
                session.commit()
                reqs = len(job.requirements)
                print(f"Job {job.id}: {jd.title} at {jd.company}, {reqs} reqs, {status}")
                if i == 0:
                    run = analyze_job(session, llm, embedder, user_id, job)
                    session.commit()
                    print(f"  analysis {run.analysis.id}: score {run.analysis.overall_score}")
                    letter = generate_document(session, llm, embedder, user_id, job, "cover_letter")
                    session.commit()
                    print(f"  cover letter {letter.doc.id}: {dict(_verdicts(letter))}")
                    _seed_interviews(session, llm, embedder, user_id, job, jd_id, jds)
    finally:
        embedder.close()
    print("Done.")


def _verdicts(run: GenerationRun) -> Counter[str]:
    return Counter(c.verdict for c in run.claims)


def _seed_interviews(
    session: Session,
    llm: LLM,
    embedder: Embedder,
    user_id: uuid.UUID,
    job: Job,
    jd_id: str,
    jds: dict,
) -> None:
    """Sessions with fixed questions (not generated, so the canned answers fit them), each
    answer evaluated by the real coach loop."""
    answers = {a.id: a for a in load_answers()}
    gold = {r.req_id: r.text for (j, _), r in load_requirements(jds).items() if j == jd_id}
    now = datetime.now(UTC)
    for ids, age in INTERVIEWS:
        interview = InterviewSession(
            job_id=job.id,
            user_id=user_id,
            model="demo-seed",
            prompt_version="fixed",
            created_at=now - age,
        )
        for ordinal, answer_id in enumerate(ids):
            a: Answer = answers[answer_id]
            assert a.jd_id == jd_id, f"{answer_id} is for {a.jd_id}"
            interview.turns.append(
                InterviewTurn(
                    user_id=user_id,
                    # Extracted requirements aren't the gold ones: link the closest by words.
                    requirement_id=_closest(job, gold[a.req_id]).id,
                    ordinal=ordinal,
                    kind=a.kind,
                    question=a.question,
                    rubric_hints=a.rubric_hints,
                    answer=a.answer,
                    answered_at=now - age,
                )
            )
        session.add(interview)
        session.commit()
        for turn in interview.turns:
            run = evaluate_turn(session, llm, embedder, user_id, turn)
            session.commit()
            ev = run.evaluation
            print(
                f"  interview {interview.id} turn {turn.ordinal}: {ev.overall}/5 {ev.weakness_tags}"
            )


def _closest(job: Job, text: str) -> Requirement:
    def words(s: str) -> set[str]:
        return set(re.findall(r"[a-z0-9+#]+", s.lower()))

    target = words(text)
    return max(
        job.requirements,
        key=lambda r: len(target & words(r.text)) / (len(target | words(r.text)) or 1),
    )


if __name__ == "__main__":
    main()
