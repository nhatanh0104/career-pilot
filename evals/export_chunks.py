"""Write every profile's chunks, with their stable keys, as JSONL to label gold evidence from.

    cd backend && PYTHONPATH=.. uv run python -m evals.export_chunks

Keyword-only ingest (no embeddings needed). The private profile's export goes under
`data/private/chunks/`, so its text never lands in a committed file.
"""

import argparse
import json

from sqlalchemy.orm import Session

from evals.common import DATA, PRIVATE, eval_database, find_profiles, ingest_profile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profiles", nargs="*", help="profile names (default: all present)")
    args = parser.parse_args()

    profiles = find_profiles(args.profiles)
    with eval_database() as engine, Session(engine) as session:
        for profile in profiles:
            ingested = ingest_profile(session, profile, embedder=None)
            out_dir = (PRIVATE if profile.private else DATA) / "chunks"
            out_dir.mkdir(parents=True, exist_ok=True)
            out = out_dir / f"{profile.name}.jsonl"
            with out.open("w", encoding="utf-8") as f:
                for row in ingested.chunks:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{profile.name}: {len(ingested.chunks)} chunks → {out}")


if __name__ == "__main__":
    main()
