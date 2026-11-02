"""Reset the demo account: wipe its data, then load the made-up persona and two jobs.

    make seed-demo u=<demo user uuid>            # shows the target, changes nothing
    make seed-demo u=<demo user uuid> a=--yes    # does it

Runs against whatever DATABASE_URL / VOYAGE_API_KEY / MODEL_MAIN / AWS credentials are in the
environment (or backend/.env). The demo user itself is created in the Supabase dashboard.
Idempotent, so it doubles as the demo reset. Costs five Nova Lite calls (< $0.003).
"""

import argparse
import uuid
from collections import Counter

from evals.common import DATA, find_profiles, load_jds
from sqlalchemy import delete
from sqlalchemy.engine import make_url

from app.config import get_settings
from app.db import get_sessionmaker
from app.embeddings.voyage import EmbeddingError, EmbeddingNotConfigured, build_embedder
from app.ingestion.embed import embed_pending
from app.ingestion.service import ingest_document
from app.llm import LLMNotConfigured, build_llm
from app.models import Document, Job
from app.pipelines.extraction import new_job
from app.pipelines.fit_analysis import analyze_job
from app.pipelines.generation import GenerationRun, generate_document

PROFILE = "persona_sam"
# Synthetic postings with their tracker status; the first one gets an analysis and a cover
# letter.
JOBS = (("jd01", "saved"), ("jd02", "applied"))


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
    finally:
        embedder.close()
    print("Done.")


def _verdicts(run: GenerationRun) -> Counter[str]:
    return Counter(c.verdict for c in run.claims)


if __name__ == "__main__":
    main()
