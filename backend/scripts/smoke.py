"""Post-deploy smoke test: drives the deployed API the way the frontend does.

    SMOKE_API_URL=https://<svc>.onrender.com SMOKE_ORIGIN=https://<app>.vercel.app \\
    SUPABASE_URL=https://<ref>.supabase.co SUPABASE_PUBLISHABLE_KEY=... \\
    SMOKE_EMAIL=demo@... SMOKE_PASSWORD=... make smoke

Signs in as the (seeded) demo user, uploads a fixture, creates a job from a synthetic JD,
analyzes it, then deletes what it created. Makes real Voyage + Bedrock calls (< $0.001), so
it never runs in CI. Exits 1 on the first failed check.
"""

import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

import httpx2

ROOT = Path(__file__).resolve().parents[2]
UPLOAD = ROOT / "backend" / "tests" / "fixtures" / "notes.md"
JD = ROOT / "evals" / "data" / "jds" / "jd03.md"
COLD_START_S = 120  # Render's free plan sleeps when idle; waking takes up to about a minute


class SmokeFailure(Exception):
    pass


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SmokeFailure(message)


def step(name: str, run: Callable[[], str | None]) -> None:
    started = time.monotonic()
    detail = run()
    elapsed = time.monotonic() - started
    print(f"  ok  {name} ({elapsed:.1f}s){f': {detail}' if detail else ''}")


def env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(f"Set {name} (see the docstring of backend/scripts/smoke.py).")
    return value


def main() -> None:
    api_url = env("SMOKE_API_URL").rstrip("/")
    origin = env("SMOKE_ORIGIN").rstrip("/")
    supabase_url = env("SUPABASE_URL").rstrip("/")
    publishable_key = env("SUPABASE_PUBLISHABLE_KEY")
    email, password = env("SMOKE_EMAIL"), env("SMOKE_PASSWORD")

    api = httpx2.Client(base_url=api_url, timeout=90)
    created: dict[str, int] = {}
    print(f"Smoke test against {api_url}")

    def health() -> str:
        deadline = time.monotonic() + COLD_START_S
        while True:
            try:
                response = api.get("/health")
                if response.status_code == 200:
                    return f"env={response.json()['env']}"
            except httpx2.TransportError:
                pass
            check(time.monotonic() < deadline, f"/health not up after {COLD_START_S}s")
            time.sleep(3)

    def cors() -> None:
        preflight = {"Access-Control-Request-Method": "POST"}
        allowed = api.options("/jobs", headers={"Origin": origin, **preflight})
        check(
            allowed.headers.get("access-control-allow-origin") == origin,
            f"preflight from {origin} not allowed ({allowed.status_code}); check ALLOWED_ORIGINS",
        )
        foreign = api.options("/jobs", headers={"Origin": "https://evil.example", **preflight})
        check("access-control-allow-origin" not in foreign.headers, "a foreign origin is allowed")

    def needs_token() -> None:
        response = api.get("/jobs")
        check(response.status_code == 401, f"GET /jobs without a token: {response.status_code}")

    def sign_in() -> None:
        response = httpx2.post(
            f"{supabase_url}/auth/v1/token",
            params={"grant_type": "password"},
            headers={"apikey": publishable_key},
            json={"email": email, "password": password},
            timeout=30,
        )
        check(response.status_code == 200, f"Supabase sign-in failed: {response.text[:200]}")
        api.headers["Authorization"] = f"Bearer {response.json()['access_token']}"

    def documents() -> str:
        response = api.get("/documents")
        check(response.status_code == 200, f"GET /documents: {response.status_code}")
        docs = response.json()
        check(len(docs) > 0, "the demo user has no documents; run make seed-demo")
        unembedded = [d["filename"] for d in docs if d["embedded_count"] < d["chunk_count"]]
        check(not unembedded, f"documents missing embeddings: {unembedded}")
        return f"{len(docs)} documents"

    def upload() -> str:
        response = api.post(
            "/documents",
            data={"kind": "notes"},
            files={"file": ("smoke-notes.md", UPLOAD.read_bytes())},
        )
        check(response.status_code in (200, 201), f"upload: {response.status_code} {response.text}")
        body = response.json()
        if body["created"]:
            created["document"] = body["document"]["id"]
        check(body["embedded"], "the upload wasn't embedded (Voyage key / quota?)")
        return f"{body['document']['chunk_count']} chunks"

    def create_job() -> str:
        response = api.post(
            "/jobs",
            json={"company": "Smoke Test", "title": "MLOps Engineer", "jd_text": JD.read_text()},
        )
        check(response.status_code == 201, f"POST /jobs: {response.status_code} {response.text}")
        job = response.json()
        created["job"] = job["id"]
        check(len(job["requirements"]) > 0, "no requirements extracted")
        return f"job {job['id']}, {len(job['requirements'])} requirements"

    def analyze() -> str:
        response = api.post(f"/jobs/{created['job']}/analyze")
        check(response.status_code == 201, f"analyze: {response.status_code} {response.text}")
        analysis = response.json()
        check(0 <= analysis["overall_score"] <= 100, f"score {analysis['overall_score']}")
        check(not analysis["degraded"], "retrieval degraded to keyword-only (Voyage?)")
        cited = sum(1 for m in analysis["matches"] if m["evidence"])
        check(cited > 0, "no match cites any evidence")
        return f"score {analysis['overall_score']}, {cited}/{len(analysis['matches'])} cited"

    failed = False
    try:
        step("health (waits for a cold start)", health)
        step("CORS preflight", cors)
        step("401 without a token", needs_token)
        step("sign in as the demo user", sign_in)
        step("list documents", documents)
        step("upload a document", upload)
        step("create a job (extraction)", create_job)
        step("analyze the job", analyze)
    except SmokeFailure as exc:
        print(f"FAIL  {exc}")
        failed = True
    finally:
        if "job" in created:
            api.delete(f"/jobs/{created['job']}")
        if "document" in created:
            api.delete(f"/documents/{created['document']}")
        api.close()
    if failed:
        sys.exit(1)
    print("Smoke test passed.")


if __name__ == "__main__":
    main()
