"""Per-model quirks of structured output on Converse.

Most models honour a forced named `toolChoice` (`forced`, the default). Some third-party models
on Bedrock ignore or reject it, so they run in a fallback mode, chosen from
`scripts/probe_models.py`:

- `auto`: the schema tool is offered with `toolChoice: auto` and the system prompt says to
  answer only by calling it.
- `json_text`: no tools at all; the schema goes into the system prompt and the answer is one
  JSON object in text.

Either way, a reply without usable output takes `LLM.parse`'s schema retry, as in `forced`.
"""

from typing import Literal

OutputMode = Literal["forced", "auto", "json_text"]

# From the probe (evals/results/data_v1/model_probe.json, 2026-11-25). Unlisted → `forced`.
OUTPUT_MODES: dict[str, OutputMode] = {
    # "This model doesn't support tool use."
    "us.deepseek.r1-v1:0": "json_text",
    # Accepts tools but puts the answer in text or a malformed call.
    "mistral.magistral-small-2509": "json_text",
}


def output_mode(model: str) -> OutputMode:
    return OUTPUT_MODES.get(model, "forced")
