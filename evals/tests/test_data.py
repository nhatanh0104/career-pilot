"""The frozen eval data is consistent and unchanged. Pure: no database, no network.

A failure here means a label file is broken, a requirement has no label (the fit eval would
silently leave it out of the job), a gold chunk key no longer exists (the profile or the
chunker changed), or committed data changed without bumping DATA_VERSION/FROZEN_DATA_HASH.
"""

import json
from collections import Counter

import pytest

from evals.coach import load_answers
from evals.common import (
    BUCKETS,
    DATA,
    DATA_VERSION,
    FROZEN_DATA_HASH,
    committed_data_hash,
    find_profiles,
    load_claims,
    load_gold,
    load_jds,
    load_requirements,
    profile_chunk_keys,
)

N_JDS = 15
BUCKET_COUNTS = {"well": 8, "stretch": 4, "mismatch": 3}
N_CLAIMS = 30


@pytest.fixture(scope="module")
def data():
    jds = load_jds()
    requirements = load_requirements(jds)
    gold = load_gold(requirements)
    claims = load_claims(jds, requirements)
    profiles = [p for p in find_profiles() if not p.private]
    chunks = {p.name: profile_chunk_keys(p) for p in profiles}
    return jds, requirements, gold, claims, profiles, chunks


def test_jd_set_has_the_planned_buckets(data):
    jds = data[0]
    assert len(jds) == N_JDS
    assert all(jd.labeled for jd in jds.values()), "every v1 JD is labeled"
    assert Counter(jd.bucket for jd in jds.values()) == BUCKET_COUNTS


def test_every_requirement_has_exactly_one_label_per_profile(data):
    _, requirements, gold, _, profiles, _ = data
    for profile in profiles:
        labeled = Counter((r.jd_id, r.req_id) for r in gold if r.profile == profile.name)
        assert not [k for k, n in labeled.items() if n > 1]
        missing = sorted(set(requirements) - set(labeled))
        assert not missing, f"{profile.name}: requirements without a gold row: {missing}"


def test_every_labeled_jd_has_requirements(data):
    jds, requirements = data[0], data[1]
    without = [
        j for j, jd in jds.items() if jd.labeled and not any(k[0] == j for k in requirements)
    ]
    assert not without


def test_chunk_export_matches_the_chunker(data):
    """`data/chunks/<profile>.jsonl` is what labels were read from; it must still be what the
    app's parser and chunker produce, or the gold keys point at chunks that no longer exist."""
    for profile in data[4]:
        path = DATA / "chunks" / f"{profile.name}.jsonl"
        exported = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        assert exported == data[5][profile.name], "re-run `make eval-chunks` and relabel"


def test_gold_and_claim_keys_exist(data):
    _, _, gold, claims, _, chunks = data
    keys = {name: {row["key"] for row in rows} for name, rows in chunks.items()}
    missing = [
        f"{r.profile}/{r.jd_id}/{r.req_id}: {k}"
        for r in gold
        if r.profile in keys
        for k in r.gold_keys
        if k not in keys[r.profile]
    ]
    missing += [
        f"{c.claim_id}: {k}"
        for c in claims
        if c.profile in keys
        for k in c.evidence_keys
        if k not in keys[c.profile]
    ]
    assert not missing


def test_coach_answers_point_at_real_requirements(data):
    requirements = data[1]
    bad = [a.id for a in load_answers() if (a.jd_id, a.req_id) not in requirements]
    assert not bad


def test_claim_sample_is_complete_and_stratified(data):
    claims = data[3]
    assert len(claims) == N_CLAIMS
    per_bucket = N_CLAIMS // len(BUCKETS)
    assert Counter(c.bucket for c in claims) == dict.fromkeys(BUCKETS, per_bucket)


def test_frozen_data_is_unchanged():
    assert committed_data_hash() == FROZEN_DATA_HASH, (
        f"committed eval data changed (now {committed_data_hash()}). If on purpose: bump "
        f"DATA_VERSION (now {DATA_VERSION}) and FROZEN_DATA_HASH in evals/common.py, and note "
        "the change in the evals/README.md results log."
    )
