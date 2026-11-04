"""The fixed weakness taxonomy. Tags are stored on `interview_turns.weakness_tags` (a CHECK
constraint allows only these) and counted across sessions, so changing the list needs a
migration and a look at the history. The frontend mirrors the labels (`lib/weakness.ts`).
"""

from dataclasses import dataclass
from typing import Literal, get_args

WeaknessTag = Literal[
    "no_metrics",
    "vague_role",
    "no_star_result",
    "missing_context",
    "too_generic",
    "off_topic",
    "missing_tradeoffs",
    "shallow_technical",
    "unsupported_claim",
    "rambling",
]


@dataclass(frozen=True)
class TagInfo:
    label: str
    # Shown to the model, so it must say exactly when the tag applies.
    definition: str


TAXONOMY: dict[WeaknessTag, TagInfo] = {
    "no_metrics": TagInfo(
        "No metrics", "No number, scale or measurable outcome where one was expected."
    ),
    "vague_role": TagInfo(
        "Vague role",
        'Unclear what the candidate personally did versus the team ("we did…").',
    ),
    "no_star_result": TagInfo(
        "No result", "Describes the work but never says how it ended or what changed."
    ),
    "missing_context": TagInfo(
        "Missing context", "No situation, problem or reason: the listener can't tell why."
    ),
    "too_generic": TagInfo(
        "Too generic",
        "General statements or textbook descriptions instead of one concrete example.",
    ),
    "off_topic": TagInfo(
        "Off topic", "Doesn't answer the question asked or misses the requirement it targets."
    ),
    "missing_tradeoffs": TagInfo(
        "No trade-offs",
        "A technical choice without the why: no alternatives, constraints or trade-offs.",
    ),
    "shallow_technical": TagInfo(
        "Shallow technical depth", "Names tools or concepts without explaining how they work."
    ),
    "unsupported_claim": TagInfo(
        "Unsupported claim",
        "Claims experience or results the résumé and notes don't show (checked with "
        "search_experience).",
    ),
    "rambling": TagInfo("Rambling", "Long, repetitive or unfocused: the main point gets lost."),
}

WEAKNESS_TAGS: tuple[WeaknessTag, ...] = get_args(WeaknessTag)
assert tuple(TAXONOMY) == WEAKNESS_TAGS, "TAXONOMY must list every tag, in order"


def ordered(tags: list[str]) -> list[WeaknessTag]:
    """Known tags once each, in taxonomy order."""
    present = set(tags)
    return [t for t in WEAKNESS_TAGS if t in present]
