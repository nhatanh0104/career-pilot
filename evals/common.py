"""Shared eval plumbing: data loading and validation, chunk keys, the throwaway eval DB.

Run eval scripts from `backend/` with the repo root on the path (see the Makefile), so
both `app` and `evals` import: `cd backend && PYTHONPATH=.. uv run python -m evals.<script>`.
"""

import csv
import hashlib
import json
import logging
import math
import os
import re
import subprocess
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from app.config import get_settings
from app.embeddings.voyage import Embedder
from app.ingestion.service import ingest_document
from app.models import Chunk, Document
from app.schemas.documents import DocumentKind
from app.schemas.fit import MatchLevel
from app.schemas.jobs import Category, Priority

logger = logging.getLogger(__name__)

EVALS = Path(__file__).resolve().parent
DATA = EVALS / "data"
PRIVATE = DATA / "private"  # gitignored: the real résumé/notes and anything derived from them
RESULTS = EVALS / "results"
ALEMBIC_INI = EVALS.parent / "backend" / "alembic.ini"

PROFILE_DIRS = (DATA / "profiles", PRIVATE / "profiles")
GOLD_FILES = (DATA / "gold" / "retrieval.csv", PRIVATE / "gold" / "retrieval.csv")
REQUIREMENTS_FILE = DATA / "gold" / "requirements.csv"
CLAIMS_FILE = DATA / "gold" / "claims.csv"
ANSWERS_FILE = DATA / "interview_answers.json"
JDS_FILE = DATA / "jds.json"

# The frozen eval set. Any edit to a committed data file changes `committed_data_hash()` and
# fails `evals/tests/test_data.py` until both constants are bumped and the change is noted in
# the README results log (results on different data aren't comparable).
DATA_VERSION = "v1"
FROZEN_DATA_HASH = "ba18eb8ccc781ca3"  # data v1, frozen 2026-11-17

RESUME_SUFFIXES = (".md", ".docx", ".pdf")
# One source of truth: the API/LLM schemas.
PRIORITIES = get_args(Priority)
CATEGORIES = get_args(Category)
LEVELS = get_args(MatchLevel)
Bucket = Literal["well", "stretch", "mismatch"]
BUCKETS = ("well", "stretch", "mismatch")
# Human claim labels: `label` uses the verifier's verdicts (judged against the claim's own
# cited excerpts, the verifier's task); `in_profile` is judged against the whole profile.
CLAIM_LABELS = ("supported", "partial", "unsupported", "no_claim")
IN_PROFILE = ("yes", "partly", "no", "na")
_CHUNK_KEY = re.compile(r"^[0-9a-f]{12}$")
# Fixed namespace so each profile maps to the same user id on every run.
USER_NAMESPACE = uuid.UUID("5b0f5d0e-6c1a-4d43-9a4e-2f5f1c1e7d10")


class EvalDataError(Exception):
    """The eval data is inconsistent; fix the files (or relabel) before trusting any numbers."""


# ---------------------------------------------------------------------------- data


@dataclass(frozen=True)
class JD:
    id: str
    file: str
    company: str
    title: str
    bucket: Bucket
    labeled: bool
    source: str


@dataclass(frozen=True)
class Requirement:
    jd_id: str
    req_id: str
    text: str
    priority: str
    category: str


@dataclass(frozen=True)
class GoldRow:
    profile: str
    jd_id: str
    req_id: str
    # Gold fit level (strong/partial/none) for the fit eval.
    level: str
    gold_keys: tuple[str, ...]
    notes: str


@dataclass(frozen=True)
class GoldClaim:
    claim_id: str
    profile: str
    jd_id: str
    bucket: str
    # Source document, e.g. "cover_letter/jd07/r0": claims from one letter are verified in
    # one call, as in production.
    doc: str
    paragraph: int
    text: str
    requirement: str | None  # gold req_id, or None
    evidence_keys: tuple[str, ...]
    writer_model: str
    writer_prompt_version: str
    label: str
    in_profile: str
    notes: str


@dataclass(frozen=True)
class Profile:
    name: str
    path: Path
    private: bool

    def files(self) -> list[tuple[DocumentKind, Path]]:
        resumes = [p for p in sorted(self.path.glob("resume.*")) if p.suffix in RESUME_SUFFIXES]
        if len(resumes) != 1:
            raise EvalDataError(f"{self.path}: expected exactly one resume.(md|docx|pdf)")
        notes = sorted((self.path / "notes").glob("*.md"))
        return [("resume", resumes[0]), *(("notes", p) for p in notes)]


def load_jds() -> dict[str, JD]:
    jds: dict[str, JD] = {}
    for raw in json.loads(JDS_FILE.read_text()):
        jd = JD(**raw)
        if jd.id in jds:
            raise EvalDataError(f"duplicate JD id {jd.id}")
        if jd.bucket not in BUCKETS:
            raise EvalDataError(f"{jd.id}: bucket must be one of {BUCKETS}")
        if not (DATA / "jds" / jd.file).is_file():
            raise EvalDataError(f"{jd.id}: missing file jds/{jd.file}")
        jds[jd.id] = jd
    return jds


def load_requirements(jds: dict[str, JD]) -> dict[tuple[str, str], Requirement]:
    requirements: dict[tuple[str, str], Requirement] = {}
    for line, row in _read_csv(REQUIREMENTS_FILE):
        req = Requirement(**{k: row[k].strip() for k in Requirement.__dataclass_fields__})
        where = f"{REQUIREMENTS_FILE.name}:{line}"
        if req.jd_id not in jds:
            raise EvalDataError(f"{where}: unknown jd_id {req.jd_id}")
        if not jds[req.jd_id].labeled:
            raise EvalDataError(f"{where}: {req.jd_id} isn't marked labeled in jds.json")
        if req.priority not in PRIORITIES:
            raise EvalDataError(f"{where}: priority must be one of {PRIORITIES}")
        if req.category not in CATEGORIES:
            raise EvalDataError(f"{where}: category must be one of {CATEGORIES}")
        if not req.text:
            raise EvalDataError(f"{where}: empty requirement text")
        if (req.jd_id, req.req_id) in requirements:
            raise EvalDataError(f"{where}: duplicate requirement {req.jd_id}/{req.req_id}")
        requirements[(req.jd_id, req.req_id)] = req
    return requirements


def load_gold(requirements: dict[tuple[str, str], Requirement]) -> list[GoldRow]:
    rows: list[GoldRow] = []
    seen: set[tuple[str, str, str]] = set()
    for path in GOLD_FILES:
        if not path.is_file():
            continue
        for line, raw in _read_csv(path):
            keys = tuple(k.strip() for k in raw["gold_chunk_keys"].split(";") if k.strip())
            row = GoldRow(
                profile=raw["profile"].strip(),
                jd_id=raw["jd_id"].strip(),
                req_id=raw["req_id"].strip(),
                level=(raw.get("level") or "").strip(),
                gold_keys=keys,
                notes=(raw.get("notes") or "").strip(),
            )
            where = f"{path.name}:{line}"
            if (row.jd_id, row.req_id) not in requirements:
                raise EvalDataError(f"{where}: unknown requirement {row.jd_id}/{row.req_id}")
            if row.level not in LEVELS:
                raise EvalDataError(f"{where}: level must be one of {LEVELS}")
            if (row.level == "none") != (not row.gold_keys):
                raise EvalDataError(f"{where}: level none if and only if there are no gold keys")
            if (row.profile, row.jd_id, row.req_id) in seen:
                raise EvalDataError(f"{where}: duplicate label for {row.profile}/{row.req_id}")
            seen.add((row.profile, row.jd_id, row.req_id))
            rows.append(row)
    return rows


def load_claims(
    jds: dict[str, JD],
    requirements: dict[tuple[str, str], Requirement],
    *,
    require_labels: bool = True,
) -> list[GoldClaim]:
    """The frozen, hand-labeled claim sample (judge calibration). Empty if the file is
    missing. `require_labels=False` accepts the unlabeled sheet the sampler writes."""
    if not CLAIMS_FILE.is_file():
        return []
    claims: list[GoldClaim] = []
    seen: set[str] = set()
    for line, raw in _read_csv(CLAIMS_FILE):
        where = f"{CLAIMS_FILE.name}:{line}"

        def get(key: str, raw: dict[str, str] = raw) -> str:
            return (raw.get(key) or "").strip()

        try:
            paragraph = int(get("paragraph") or 0)
        except ValueError as exc:
            raise EvalDataError(f"{where}: paragraph must be an integer") from exc
        claim = GoldClaim(
            claim_id=get("claim_id"),
            profile=get("profile"),
            jd_id=get("jd_id"),
            bucket=get("bucket"),
            doc=get("doc"),
            paragraph=paragraph,
            text=get("text"),
            requirement=get("requirement") or None,
            evidence_keys=tuple(k.strip() for k in get("evidence_keys").split(";") if k.strip()),
            writer_model=get("writer_model"),
            writer_prompt_version=get("writer_prompt_version"),
            label=get("label"),
            in_profile=get("in_profile"),
            notes=get("notes"),
        )
        if not claim.claim_id or claim.claim_id in seen:
            raise EvalDataError(f"{where}: missing or duplicate claim_id {claim.claim_id!r}")
        seen.add(claim.claim_id)
        if claim.jd_id not in jds:
            raise EvalDataError(f"{where}: unknown jd_id {claim.jd_id}")
        if claim.bucket != jds[claim.jd_id].bucket:
            raise EvalDataError(f"{where}: bucket {claim.bucket!r} != jds.json's")
        if claim.requirement and (claim.jd_id, claim.requirement) not in requirements:
            raise EvalDataError(f"{where}: unknown requirement {claim.jd_id}/{claim.requirement}")
        if bad := [k for k in claim.evidence_keys if not _CHUNK_KEY.match(k)]:
            raise EvalDataError(f"{where}: malformed chunk keys {bad}")
        if not claim.text or not claim.doc:
            raise EvalDataError(f"{where}: text and doc are required")
        for field_, allowed in (("label", CLAIM_LABELS), ("in_profile", IN_PROFILE)):
            value = getattr(claim, field_)
            if value and value not in allowed:
                raise EvalDataError(f"{where}: {field_} must be one of {allowed}")
            if require_labels and not value:
                raise EvalDataError(f"{where}: {field_} isn't labeled yet")
        if (
            claim.label
            and claim.in_profile
            and (claim.label == "no_claim") != (claim.in_profile == "na")
        ):
            raise EvalDataError(f"{where}: in_profile is 'na' if and only if label is 'no_claim'")
        claims.append(claim)
    return claims


def find_profiles(names: Sequence[str] | None = None) -> list[Profile]:
    """Profiles present on disk. The private (real) profile is absent in a fresh clone."""
    found: dict[str, Profile] = {}
    for base in PROFILE_DIRS:
        if not base.is_dir():
            continue
        for path in sorted(p for p in base.iterdir() if p.is_dir()):
            if path.name in found:
                raise EvalDataError(f"profile {path.name} exists twice")
            found[path.name] = Profile(path.name, path, private=base.is_relative_to(PRIVATE))
    if names:
        missing = set(names) - found.keys()
        if missing:
            raise EvalDataError(f"profiles not found: {sorted(missing)}")
        return [found[name] for name in names]
    return list(found.values())


def committed_data_files() -> list[Path]:
    """Every committed file the evals read: JDs, labels, coach answers, persona profiles.
    (`data/chunks/` is derived from the profiles, so it's checked by the data test instead.)"""
    files = [
        JDS_FILE,
        *sorted((DATA / "jds").glob("*.md")),
        *sorted((DATA / "gold").glob("*.csv")),
        ANSWERS_FILE,
        *sorted(p for p in (DATA / "profiles").rglob("*") if p.is_file()),
    ]
    return [p for p in files if p.is_file()]


def _hash_files(paths: Sequence[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(DATA).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def committed_data_hash() -> str:
    """Fingerprint of the committed eval data (what `FROZEN_DATA_HASH` freezes)."""
    return _hash_files(committed_data_files())


def data_hash() -> str:
    """Fingerprint of everything the evals read, private labels included when present, so
    results can be traced to the data they came from."""
    private = [p for p in GOLD_FILES[1:] if p.is_file()]
    return _hash_files([*committed_data_files(), *private])


def results_path(name: str) -> Path:
    """Default output path: results on different data versions never overwrite each other
    (the top-level `results/*.json` files are the v0 record)."""
    return RESULTS / f"data_{DATA_VERSION}" / name


def git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=EVALS,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def _read_csv(path: Path) -> Iterator[tuple[int, dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as f:
        # Line 1 is the header.
        for line, row in enumerate(csv.DictReader(f), start=2):
            if any((value or "").strip() for value in row.values()):
                yield line, row


# ---------------------------------------------------------------------------- chunks


def chunk_key(filename: str, section: str, text_: str) -> str:
    """Stable id for a chunk across databases and re-ingests (DB ids are neither)."""
    return hashlib.sha256(f"{filename}\n{section}\n{text_}".encode()).hexdigest()[:12]


def profile_chunk_keys(profile: Profile) -> list[dict]:
    """The profile's chunks as the app's parser and chunker produce them, without a database:
    the same keys `ingest_profile` computes (export rows minus `ordinal`'s DB meaning)."""
    from app.ingestion.chunker import chunk_document
    from app.ingestion.parsers import parse

    rows: list[dict] = []
    for kind, path in profile.files():
        parsed = parse(path.name, path.read_bytes())
        for draft in chunk_document(parsed, kind, fallback_section=path.stem):
            rows.append(
                {
                    "key": chunk_key(path.name, draft.section, draft.text),
                    "filename": path.name,
                    "kind": kind,
                    "section": draft.section,
                    "ordinal": draft.ordinal,
                    "text": draft.text,
                }
            )
    return rows


@dataclass(frozen=True)
class IngestedProfile:
    profile: Profile
    user_id: uuid.UUID
    key_to_id: dict[str, int]
    id_to_key: dict[int, str]
    chunks: list[dict]  # export rows: key, filename, kind, section, ordinal, text
    all_embedded: bool


def profile_user_id(name: str) -> uuid.UUID:
    return uuid.uuid5(USER_NAMESPACE, name)


def ingest_profile(
    session: Session, profile: Profile, embedder: Embedder | None
) -> IngestedProfile:
    """Ingest through the app's own path (parse → chunk → store → embed)."""
    user_id = profile_user_id(profile.name)
    all_embedded = True
    for kind, path in profile.files():
        result = ingest_document(session, user_id, kind, path.name, path.read_bytes(), embedder)
        all_embedded &= result.embedded

    rows = session.execute(
        select(Chunk, Document.filename, Document.kind)
        .join(Document)
        .where(Chunk.user_id == user_id)
        .order_by(Document.id, Chunk.ordinal)
    ).all()
    key_to_id: dict[str, int] = {}
    chunks: list[dict] = []
    for chunk, filename, kind in rows:
        key = chunk_key(filename, chunk.section, chunk.text)
        if key in key_to_id:
            raise EvalDataError(f"{profile.name}: two chunks share key {key} ({filename})")
        key_to_id[key] = chunk.id
        chunks.append(
            {
                "key": key,
                "filename": filename,
                "kind": kind,
                "section": chunk.section,
                "ordinal": chunk.ordinal,
                "text": chunk.text,
            }
        )
    return IngestedProfile(
        profile=profile,
        user_id=user_id,
        key_to_id=key_to_id,
        id_to_key={v: k for k, v in key_to_id.items()},
        chunks=chunks,
        all_embedded=all_embedded,
    )


# ---------------------------------------------------------------------------- eval DB


@contextmanager
def eval_database() -> Iterator[Engine]:
    """A fresh, migrated `<db>_eval_<pid>` database next to DATABASE_URL; dropped afterwards.

    Same approach as the integration tests' `<db>_test`, so dev data is never touched. The pid
    keeps evals running side by side apart: with one shared name, a second eval's
    `DROP ... WITH (FORCE)` killed the first one's connections mid-run.
    """
    base = make_url(get_settings().database_url)
    url = base.set(database=f"{base.database}_eval_{os.getpid()}")
    admin = create_engine(base.set(database="postgres"), isolation_level="AUTOCOMMIT")
    drop = text(f'DROP DATABASE IF EXISTS "{url.database}" WITH (FORCE)')
    try:
        with admin.connect() as conn:
            conn.execute(drop)
            conn.execute(text(f'CREATE DATABASE "{url.database}"'))

        config = Config(str(ALEMBIC_INI))
        # configparser interpolation: escape `%` in passwords.
        config.set_main_option(
            "sqlalchemy.url", url.render_as_string(hide_password=False).replace("%", "%%")
        )
        command.upgrade(config, "head")

        engine = create_engine(url)
        try:
            yield engine
        finally:
            engine.dispose()
    finally:
        with admin.connect() as conn:
            conn.execute(drop)
        admin.dispose()


class CachingEmbedder:
    """Embeds each distinct query once (vector and hybrid mode share the vector), and can
    batch all queries up front and space out requests to stay under a low Voyage rate limit.
    """

    def __init__(self, inner: Embedder, min_interval_s: float = 0.0) -> None:
        self._inner = inner
        self._min_interval_s = min_interval_s
        self._last_call = -math.inf
        self._queries: dict[str, list[float]] = {}

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self._throttle()
        return self._inner.embed_documents(texts)

    def embed_query(self, text_: str) -> list[float]:
        if text_ not in self._queries:
            self._throttle()
            self._queries[text_] = self._inner.embed_query(text_)
        return self._queries[text_]

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        self.prefetch_queries(texts)
        return [self.embed_query(text_) for text_ in texts]

    def prefetch_queries(self, texts: Sequence[str]) -> None:
        todo = sorted(set(texts) - self._queries.keys())
        embed_queries = getattr(self._inner, "embed_queries", None)
        if not todo or embed_queries is None:
            return  # embed_query fills the cache lazily instead
        self._throttle()
        self._queries.update(zip(todo, embed_queries(todo), strict=True))

    def _throttle(self) -> None:
        wait = self._last_call + self._min_interval_s - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()


# ---------------------------------------------------------------------------- LLM


class RecordingClient:
    """Saves every raw Converse response (minus HTTP metadata) as `<model>__<case>__r<run>.json`,
    a list in attempt order, for replay in the tests."""

    def __init__(self, inner: Any, out_dir: Path, model: str) -> None:
        self._inner = inner
        self._out_dir = out_dir
        self._slug = re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")
        self._path: Path | None = None
        self._responses: list[dict] = []

    def start(self, case: str, run_index: int) -> None:
        self._path = self._out_dir / f"{self._slug}__{case}__r{run_index}.json"
        self._responses = []

    def converse(self, **request: Any) -> dict[str, Any]:
        response = self._inner.converse(**request)
        assert self._path is not None, "call start() first"
        self._responses.append({k: v for k, v in response.items() if k != "ResponseMetadata"})
        self._out_dir.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self._responses, indent=2, ensure_ascii=False) + "\n")
        return response


def eval_settings():
    """The app's settings without the per-user daily cost cap: an eval runs every call as one
    profile's user, and a model comparison spends far more than a real user's $0.25 a day.
    The global DAILY_COST_CAP_USD still applies."""
    return get_settings().model_copy(update={"user_daily_cost_cap_usd": None})
