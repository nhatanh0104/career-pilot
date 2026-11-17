"""Labeling helpers: sheets to label from, and blank rows to fill in. No database, no network.

    cd backend && PYTHONPATH=.. uv run python -m evals.labeling fit [--jds jd06 jd07 ...]
    cd backend && PYTHONPATH=.. uv run python -m evals.labeling claims \\
        --from ../evals/results/data_v1/generation_v1.json [--n 30] [--seed 16]

`fit` writes `data/labeling/fit_sheet.md` (every chunk of the committed profiles with its key,
then each JD's requirements) and appends an empty row to `gold/retrieval.csv` for every
(profile, requirement) without a label. Fill in `level`, `gold_chunk_keys` and `notes` from
the **whole** chunk list, not from search results.

`claims` samples cover-letter claims from a generation results file, `--n / 3` per JD bucket
spread round-robin over that bucket's letters, without looking at the verifier's verdicts. It
writes `gold/claims.csv` (with `label` and `in_profile` empty) and
`data/labeling/claims_sheet.md` (each claim with the full text of its cited excerpts, no
verdict). Label blind: don't open the results file until you are done.

`data/labeling/` is gitignored; regenerate the sheets any time.
"""

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from evals.common import (
    BUCKETS,
    CLAIMS_FILE,
    DATA,
    GOLD_FILES,
    EvalDataError,
    find_profiles,
    load_jds,
    load_requirements,
    profile_chunk_keys,
)

SHEETS = DATA / "labeling"
RETRIEVAL_FIELDS = ["profile", "jd_id", "req_id", "level", "gold_chunk_keys", "notes"]
CLAIM_FIELDS = [
    "claim_id",
    "profile",
    "jd_id",
    "bucket",
    "doc",
    "paragraph",
    "text",
    "requirement",
    "evidence_keys",
    "writer_model",
    "writer_prompt_version",
    "label",
    "in_profile",
    "notes",
]
CLAIM_KIND = "cover_letter"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("fit", help="fit-label sheet + blank gold rows")
    fit.add_argument("--jds", nargs="*", help="JD ids (default: every labeled JD)")
    claims = sub.add_parser("claims", help="sample claims to label from a generation run")
    claims.add_argument("--from", dest="source", type=Path, required=True)
    claims.add_argument("--n", type=int, default=30, help="claims in total (split per bucket)")
    claims.add_argument("--seed", type=int, default=16)
    claims.add_argument("--force", action="store_true", help="overwrite an existing claims.csv")
    args = parser.parse_args()
    try:
        if args.command == "fit":
            fit_sheet(args.jds)
        else:
            claims_sheet(args.source, args.n, args.seed, args.force)
    except EvalDataError as exc:
        raise SystemExit(f"eval data error: {exc}") from exc


# ---------------------------------------------------------------------------- fit


def fit_sheet(jd_ids: list[str] | None) -> None:
    jds = load_jds()
    requirements = load_requirements(jds)
    jd_ids = jd_ids or [j for j, jd in jds.items() if jd.labeled]
    profiles = [p for p in find_profiles() if not p.private]
    gold_file = GOLD_FILES[0]

    with gold_file.open(newline="", encoding="utf-8") as f:
        existing = list(csv.DictReader(f))
    labeled = {(r["profile"], r["jd_id"], r["req_id"]) for r in existing}
    missing = [
        {"profile": p.name, "jd_id": j, "req_id": r, **dict.fromkeys(RETRIEVAL_FIELDS[3:], "")}
        for p in profiles
        for (j, r) in sorted(requirements)
        if j in jd_ids and (p.name, j, r) not in labeled
    ]
    if missing:
        with gold_file.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, RETRIEVAL_FIELDS, lineterminator="\n").writerows(missing)
    print(f"{gold_file.name}: appended {len(missing)} blank rows")

    lines = ["# Fit labeling sheet", "", _FIT_PROTOCOL, ""]
    for profile in profiles:
        lines += [f"## Chunks: {profile.name}", ""]
        for row in profile_chunk_keys(profile):
            lines += [f"- `{row['key']}` **{row['filename']} > {row['section']}**", ""]
            lines += [f"  {row['text']}", ""]
    for jd_id in jd_ids:
        jd = jds[jd_id]
        lines += [f"## {jd_id} · {jd.title} · {jd.company} ({jd.bucket})", ""]
        lines += ["| req | priority | category | requirement |", "|---|---|---|---|"]
        for (j, r), req in sorted(requirements.items()):
            if j == jd_id:
                lines.append(f"| {r} | {req.priority} | {req.category} | {req.text} |")
        lines.append("")
    out = SHEETS / "fit_sheet.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    print(f"wrote {out}")


_FIT_PROTOCOL = """\
Fill `level`, `gold_chunk_keys` (`;`-separated) and `notes` in `evals/data/gold/retrieval.csv`.
`strong` = the evidence meets the requirement as stated (years, tools, scope); `partial` =
related or weaker evidence (fewer years, a similar tool, a personal project instead of
production work; say why in `notes`); `none` = no evidence, and then no keys. A chunk is gold
if it is evidence for the requirement, fully or partly (skills-list and summary chunks count)."""


# ---------------------------------------------------------------------------- claims


def claims_sheet(source: Path, n: int, seed: int, force: bool) -> None:
    if CLAIMS_FILE.exists() and not force:
        raise EvalDataError(f"{CLAIMS_FILE} exists (labels?); pass --force to resample")
    if n % len(BUCKETS):
        raise EvalDataError(f"--n must split evenly over {len(BUCKETS)} buckets")
    report = json.loads(source.read_text())
    jds = load_jds()
    if len(report["config"]["models"]) != 1:
        raise EvalDataError("sample from a single-model generation run")
    writer = report["config"]["models"][0]
    prompt = report["prompt_versions"][CLAIM_KIND]

    # (bucket) → letters → candidate claims; run 0 only, so each letter is one document.
    letters: dict[str, dict[str, list[dict]]] = defaultdict(dict)
    for call in report["per_call"]:
        if call["kind"] != CLAIM_KIND or call["status"] != "ok" or call["run"] != 0:
            continue
        if "cited" not in call["claims"][0]:
            raise EvalDataError(f"{source}: claims carry no chunk keys; re-run the generation eval")
        doc = f"{CLAIM_KIND}/{call['jd_id']}/r{call['run']}"
        letters[jds[call["jd_id"]].bucket][doc] = [
            {**claim, "profile": call["profile"], "jd_id": call["jd_id"], "doc": doc}
            for claim in call["claims"]
        ]

    rng = random.Random(seed)
    per_bucket = n // len(BUCKETS)
    picked: list[dict] = []
    for bucket in BUCKETS:
        pools = {doc: rng.sample(claims, len(claims)) for doc, claims in letters[bucket].items()}
        order = sorted(pools)
        rng.shuffle(order)
        taken: list[dict] = []
        while len(taken) < per_bucket and any(pools.values()):
            for doc in order:
                if pools[doc] and len(taken) < per_bucket:
                    taken.append(pools[doc].pop())
        if len(taken) < per_bucket:
            raise EvalDataError(f"bucket {bucket}: only {len(taken)} claims to sample from")
        picked += sorted(taken, key=lambda c: (c["jd_id"], c["paragraph"]))

    rows = [
        {
            "claim_id": f"c{i + 1:02d}",
            "profile": c["profile"],
            "jd_id": c["jd_id"],
            "bucket": jds[c["jd_id"]].bucket,
            "doc": c["doc"],
            "paragraph": c["paragraph"],
            "text": c["text"],
            "requirement": c["requirement"] or "",
            "evidence_keys": ";".join(c["cited"]),
            "writer_model": writer,
            "writer_prompt_version": prompt,
            "label": "",
            "in_profile": "",
            "notes": "",
        }
        for i, c in enumerate(picked)
    ]
    with CLAIMS_FILE.open("w", newline="", encoding="utf-8") as f:
        writer_ = csv.DictWriter(f, CLAIM_FIELDS, lineterminator="\n")
        writer_.writeheader()
        writer_.writerows(rows)
    print(f"wrote {CLAIMS_FILE} ({len(rows)} claims, seed {seed})")

    chunks = {
        row["key"]: row
        for profile in find_profiles(sorted({r["profile"] for r in rows}))
        for row in profile_chunk_keys(profile)
    }
    lines = ["# Claim labeling sheet", "", _CLAIM_PROTOCOL, ""]
    for row in rows:
        jd = jds[row["jd_id"]]
        lines += [f"## {row['claim_id']} · {row['jd_id']} · {jd.title} ({row['bucket']})", ""]
        lines += [f"> {row['text']}", ""]
        keys = [k for k in row["evidence_keys"].split(";") if k]
        if not keys:
            lines += ["(no evidence cited)", ""]
        for key in keys:
            chunk = chunks.get(key)
            where = f"{chunk['filename']} > {chunk['section']}" if chunk else "(unknown chunk)"
            lines += [f"- `{key}` **{where}**", "", f"  {chunk['text'] if chunk else ''}", ""]
    out = SHEETS / "claims_sheet.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    print(f"wrote {out}")


_CLAIM_PROTOCOL = """\
Fill `label` and `in_profile` in `evals/data/gold/claims.csv`. Don't open the generation
results until you're done: they hold the verifier's verdicts.

`label`, judged against **only the excerpts listed under the claim** (the verifier's task):
- `no_claim`: says nothing checkable about the candidate (greeting, interest in the role or
  company, thanks, closing, a plan to learn something). Anything about past experience,
  skills, tools or results is a claim, even if vague.
- `supported`: every fact it states about the candidate is stated in its excerpts.
  Rewording is fine.
- `partial`: the main point is in the excerpts, but some detail isn't (a number, a tool, the
  scope, a result, a stronger word like "led" for "contributed to").
- `unsupported`: a claim its excerpts don't state, contradict, or none were cited.

`in_profile`, judged against **the whole profile** (all chunks in the fit sheet): `yes` /
`partly` / `no` (made up), or `na` for a `no_claim`. Say why in `notes` when it differs from
`label`."""


if __name__ == "__main__":
    main()
