"""Probe which Bedrock models are invocable and which structured-output mode works for each.

    cd backend && uv run python -m scripts.probe_models [--models ID ...] [--out PATH]

The IAM user can't call `bedrock:ListFoundationModels`, so probing is the only check. Each
model gets one small `verify_claims` call (the judge's real prompt and schema, 3 made-up
claims) per output mode (`app/llm/models.py`): `forced`, `auto`, `json_text`. A mode passes
when the answer validates as `ClaimVerdicts` with one verdict per claim. Prices aren't
needed. The default model list includes IDs that may not exist in the region; those show up
as `ValidationException`. Writes `evals/results/data_v1/model_probe.json`.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any

from botocore.exceptions import ClientError
from pydantic import ValidationError

from app.config import get_settings
from app.llm.backend import StructuredRequest
from app.llm.bedrock_converse import (
    build_converse_request,
    converse_client,
    parse_converse_response,
)
from app.llm.models import OutputMode
from app.llm.prompts import verify_claims
from app.llm.prompts.common import Evidence
from app.llm.schema import tool_schema
from app.schemas.generation import ClaimVerdicts

MODES: tuple[OutputMode, ...] = ("forced", "auto", "json_text")

# Candidate judges invocable through Converse in us-east-1 (probed 2026-11-25). Chinese vendors
# first, references last. DeepSeek V3.1 and Qwen3 235B-A22B-2507 are priced but only on the
# OpenAI-compatible "mantle" endpoint: their Converse IDs are rejected as invalid.
DEFAULT_MODELS = [
    "us.deepseek.r1-v1:0",
    "deepseek.v3.2",
    "qwen.qwen3-vl-235b-a22b",
    "qwen.qwen3-next-80b-a3b",
    "qwen.qwen3-32b-v1:0",
    "qwen.qwen3-coder-next",
    "minimax.minimax-m2",
    "minimax.minimax-m2.1",
    "minimax.minimax-m2.5",
    "moonshot.kimi-k2-thinking",
    "moonshotai.kimi-k2.5",
    "zai.glm-4.7",
    "zai.glm-4.7-flash",
    "zai.glm-5",
    "openai.gpt-oss-120b-1:0",
    "mistral.mistral-large-3-675b-instruct",
    "mistral.magistral-small-2509",
    "us.amazon.nova-pro-v1:0",
    "global.amazon.nova-2-lite-v1:0",
    "us.amazon.nova-lite-v1:0",
    "global.anthropic.claude-haiku-4-5-20251001-v1:0",
]

_EVIDENCE = Evidence(
    1, "resume.md", "Data Analyst, Acme (2021-2024)", "Built weekly sales dashboards in Tableau."
)
_CLAIMS = [
    verify_claims.ClaimInput("K1", "I built weekly sales dashboards in Tableau.", [_EVIDENCE]),
    verify_claims.ClaimInput(
        "K2", "I led a team of five analysts building Tableau dashboards.", [_EVIDENCE]
    ),
    verify_claims.ClaimInput("K3", "I'm excited to apply for this role.", []),
]


def _request(model: str) -> StructuredRequest:
    prompt = verify_claims.build(_CLAIMS)
    return StructuredRequest(
        model=model,
        system=prompt.system,
        user=prompt.user,
        tool_name="submit_result",
        tool_description="Submit the result as a ClaimVerdicts object.",
        json_schema=tool_schema(ClaimVerdicts),
        max_tokens=2048,
    )


def probe(client: Any, model: str, mode: OutputMode) -> dict[str, Any]:
    request = _request(model)
    started = time.monotonic()
    try:
        response = client.converse(**build_converse_request(request, mode))
    except ClientError as exc:
        error = exc.response.get("Error", {})
        return {
            "ok": False,
            "error": f"{error.get('Code')}: {str(error.get('Message', ''))[:160]}",
        }
    latency_ms = round((time.monotonic() - started) * 1000)
    raw = parse_converse_response(response, request.tool_name, mode)
    result: dict[str, Any] = {
        "latency_ms": latency_ms,
        "stop": raw.raw_stop_reason,
        "input_tokens": raw.usage.input_tokens,
        "output_tokens": raw.usage.output_tokens,
    }
    try:
        value = ClaimVerdicts.model_validate(raw.tool_input)
    except ValidationError as exc:
        return {**result, "ok": False, "error": f"schema: {exc.error_count()} errors"}
    labels = [v.claim for v in value.verdicts]
    if sorted(labels) != ["K1", "K2", "K3"]:
        return {**result, "ok": False, "error": f"labels {labels}"}
    return {
        **result,
        "ok": True,
        "verdicts": {v.claim: v.verdict for v in value.verdicts},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "evals/results/data_v1/model_probe.json",
    )
    args = parser.parse_args()
    settings = get_settings()
    client = converse_client(settings.aws_region, 90.0)

    report: dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "region": settings.aws_region,
        "models": {},
    }
    print(f"{'model':52} " + " ".join(f"{m:>10}" for m in args.modes))
    for model in args.models:
        results: dict[str, Any] = {}
        for mode in args.modes:
            results[mode] = probe(client, model, mode)
            # A missing model fails the same way in every mode.
            error = results[mode].get("error", "").lower()
            if mode == args.modes[0] and "model identifier is invalid" in error:
                break
        report["models"][model] = results
        cells = []
        for mode in args.modes:
            r = results.get(mode)
            cells.append(
                "-" if r is None else (f"ok {r['latency_ms'] / 1000:.1f}s" if r["ok"] else "fail")
            )
        print(f"{model:52} " + " ".join(f"{c:>10}" for c in cells))
        for mode, r in results.items():
            if not r["ok"]:
                print(f"    {mode}: {r['error']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
