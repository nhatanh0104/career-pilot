import type { WeaknessTag } from "@/lib/api/queries";

// Mirrors backend app/coach/taxonomy.py (the fixed taxonomy). Typed by the API's enum, so a
// tag added there fails the typecheck here until it gets a label.
export const WEAKNESS: Record<WeaknessTag, { label: string; definition: string }> = {
  no_metrics: {
    label: "No metrics",
    definition: "No number, scale or measurable outcome where one was expected.",
  },
  vague_role: {
    label: "Vague role",
    definition: "Unclear what you personally did versus the team (“we did…”).",
  },
  no_star_result: {
    label: "No result",
    definition: "Describes the work but never says how it ended or what changed.",
  },
  missing_context: {
    label: "Missing context",
    definition: "No situation, problem or reason: the listener can't tell why.",
  },
  too_generic: {
    label: "Too generic",
    definition: "General statements or textbook descriptions instead of one concrete example.",
  },
  off_topic: {
    label: "Off topic",
    definition: "Doesn't answer the question asked or misses the requirement it targets.",
  },
  missing_tradeoffs: {
    label: "No trade-offs",
    definition: "A technical choice without the why: no alternatives, constraints or trade-offs.",
  },
  shallow_technical: {
    label: "Shallow technical depth",
    definition: "Names tools or concepts without explaining how they work.",
  },
  unsupported_claim: {
    label: "Unsupported claim",
    definition: "Claims experience or results your résumé and notes don't show.",
  },
  rambling: {
    label: "Rambling",
    definition: "Long, repetitive or unfocused: the main point gets lost.",
  },
};

export const SCORE_DIMENSIONS = [
  { key: "structure", label: "Structure" },
  { key: "relevance", label: "Relevance" },
  { key: "specificity", label: "Specificity" },
  { key: "evidence", label: "Backed by your documents" },
] as const;

/** The dashboard's trend window (`?sessions=`). The API accepts 1–20. */
export const RECENT_SESSION_OPTIONS = [3, 5, 10] as const;
export const DEFAULT_RECENT_SESSIONS = 5;

/** `?sessions=10` → 10; anything not offered in the picker → the default. */
export function parseRecentSessions(param: string | null): number {
  const n = Number(param);
  return (RECENT_SESSION_OPTIONS as readonly number[]).includes(n) ? n : DEFAULT_RECENT_SESSIONS;
}
