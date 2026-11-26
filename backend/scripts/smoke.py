"""Post-deploy smoke test: drives the deployed API the way the frontend does.

    SMOKE_API_URL=https://<svc>.onrender.com SMOKE_ORIGIN=https://<app>.vercel.app \\
    SUPABASE_URL=https://<ref>.supabase.co SUPABASE_PUBLISHABLE_KEY=... \\
    SMOKE_EMAIL=demo@... SMOKE_PASSWORD=... make smoke

With CAPTCHA protection on in Supabase, password sign-in needs a CAPTCHA token: set
SUPABASE_SECRET_KEY (sb_secret_...) instead of SMOKE_PASSWORD to sign in by magic link.

Signs in as the (seeded) demo user, uploads a fixture, creates a job from a synthetic JD,
analyzes it, writes a cover letter, starts a mock interview, answers and evaluates one
question, reads the weakness dashboard, then deletes what it created (deleting the job takes
its analysis, letter and interview with it). Makes real Voyage + Bedrock calls (~$0.01: Nova
Lite, plus Kimi K2.5 for the interview and the coach), so it never runs in CI. Exits 1 on the
first failed check. Step times are printed; the slow ones are synchronous LLM requests.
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
# Deliberately thin, so the coach has something to tag.
ANSWER = (
    "At my last job I worked on a data pipeline with Airflow and we improved it a lot. "
    "I usually test things and make sure they work before releasing."
)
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
    email = env("SMOKE_EMAIL")
    # Optional: set → sign in by magic link, which works with CAPTCHA protection on.
    secret_key = os.environ.get("SUPABASE_SECRET_KEY", "").strip()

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

    def sign_in() -> str:
        # With CAPTCHA protection on, password sign-in needs a Turnstile token, which a script
        # can't get. The admin API (secret key) can mint a magic link instead, and verifying
        # its token hash isn't CAPTCHA-protected.
        if secret_key:
            session = _magic_link_session()
            how = "magic link (secret key)"
        else:
            session = _password_session()
            how = "password"
        api.headers["Authorization"] = f"Bearer {session['access_token']}"
        return how

    def _password_session() -> dict:
        password = env("SMOKE_PASSWORD")
        response = httpx2.post(
            f"{supabase_url}/auth/v1/token",
            params={"grant_type": "password"},
            headers={"apikey": publishable_key},
            json={"email": email, "password": password},
            timeout=30,
        )
        check(
            response.status_code == 200,
            f"Supabase sign-in failed: {response.text[:200]} "
            "(CAPTCHA on? set SUPABASE_SECRET_KEY to sign in by magic link)",
        )
        return response.json()

    def _magic_link_session() -> dict:
        admin = {"apikey": secret_key, "Authorization": f"Bearer {secret_key}"}
        link = httpx2.post(
            f"{supabase_url}/auth/v1/admin/generate_link",
            headers=admin,
            json={"type": "magiclink", "email": email},
            timeout=30,
        )
        check(link.status_code == 200, f"generate_link: {link.status_code} {link.text[:200]}")
        body = link.json()
        # Newer Auth versions return the fields at the top level, older ones under `properties`.
        token_hash = body.get("hashed_token") or body.get("properties", {}).get("hashed_token")
        check(bool(token_hash), "generate_link returned no hashed_token")
        errors = []
        for otp_type in ("magiclink", "email"):
            response = httpx2.post(
                f"{supabase_url}/auth/v1/verify",
                headers={"apikey": publishable_key},
                json={"type": otp_type, "token_hash": token_hash},
                timeout=30,
            )
            if response.status_code == 200 and "access_token" in response.json():
                return response.json()
            errors.append(f"{otp_type}: {response.status_code} {response.text[:150]}")
        raise SmokeFailure(f"verifying the magic link failed: {'; '.join(errors)}")

    def account() -> str:
        response = api.get("/me")
        check(response.status_code == 200, f"GET /me: {response.status_code}")
        body = response.json()
        # A smoke run near the cap would fail later steps for the wrong reason.
        check(
            body["tier"] == "trusted",
            f"the demo user is {body['tier']}, not trusted: add it to TRUSTED_USER_IDS",
        )
        return f"{body['tier']}, ${body['spent_today_usd']:.4f} today"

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

    def cover_letter() -> str:
        response = api.post(f"/jobs/{created['job']}/generated", json={"kind": "cover_letter"})
        check(response.status_code == 201, f"generate: {response.status_code} {response.text}")
        doc = response.json()
        check(len(doc["claims"]) > 0, "the cover letter has no claims")
        check(all(c["verdict"] for c in doc["claims"]), "a claim has no verdict")
        return ", ".join(f"{k} {v}" for k, v in doc["counts"].items() if v)

    def start_interview() -> str:
        response = api.post(f"/jobs/{created['job']}/interviews", json={"question_count": 3})
        check(response.status_code == 201, f"interview: {response.status_code} {response.text}")
        interview = response.json()
        check(len(interview["turns"]) > 0, "no questions")
        created["interview"] = interview["id"]
        created["turn"] = interview["turns"][0]["id"]
        return f"{len(interview['turns'])} questions ({interview['model']})"

    def answer() -> None:
        url = f"/interviews/{created['interview']}/turns/{created['turn']}"
        response = api.patch(url, json={"answer": ANSWER})
        check(response.status_code == 200, f"answer: {response.status_code} {response.text}")

    def evaluate() -> str:
        url = f"/interviews/{created['interview']}/turns/{created['turn']}/evaluate"
        response = api.post(url)
        check(response.status_code == 200, f"evaluate: {response.status_code} {response.text}")
        evaluation = response.json()["evaluation"]
        check(evaluation is not None, "no evaluation on the turn")
        check(1 <= evaluation["overall"] <= 5, f"overall {evaluation['overall']}")
        tags = ", ".join(evaluation["weakness_tags"]) or "no tags"
        return f"{evaluation['overall']}/5, {tags}, {len(evaluation['steps'])} lookups"

    def weaknesses() -> str:
        response = api.get("/weaknesses")
        check(response.status_code == 200, f"GET /weaknesses: {response.status_code}")
        body = response.json()
        check(body["evaluated_answers"] >= 1, "the evaluated answer isn't counted")
        check(
            any(t["session_id"] == created["interview"] for t in body["trend"]),
            "the new session isn't in the trend",
        )
        return f"{body['evaluated_answers']} answers in {body['session_count']} sessions"

    failed = False
    try:
        step("health (waits for a cold start)", health)
        step("CORS preflight", cors)
        step("401 without a token", needs_token)
        step("sign in as the demo user", sign_in)
        step("account (GET /me)", account)
        step("list documents", documents)
        step("upload a document", upload)
        step("create a job (extraction)", create_job)
        step("analyze the job", analyze)
        step("write a cover letter (writer + verifier)", cover_letter)
        step("start a mock interview", start_interview)
        step("answer the first question", answer)
        step("evaluate the answer (coach loop)", evaluate)
        step("weakness dashboard", weaknesses)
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
