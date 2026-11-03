"use client";

import { LightbulbIcon } from "lucide-react";
import { useState } from "react";

import { PriorityBadge } from "@/components/job-badges";
import { EvidenceItem } from "@/components/fit/match-table";
import { Badge } from "@/components/ui/badge";
import type { InterviewTurn } from "@/lib/api/queries";

export const KIND_LABEL: Record<InterviewTurn["kind"], string> = {
  behavioral: "Behavioral",
  technical: "Technical",
};

/** The question, what it targets, the experience it refers to, and (on request) what a
 * strong answer covers. Hints start hidden so the user answers first. */
export function QuestionCard({
  turn,
  index,
  total,
}: {
  turn: InterviewTurn;
  index: number;
  total: number;
}) {
  const [showHints, setShowHints] = useState(false);
  const removed = turn.flags.includes("source_removed");

  return (
    <div className="flex flex-col gap-4 rounded-lg border p-5">
      <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
        <span>
          Question {index + 1} of {total}
        </span>
        <Badge variant="outline">{KIND_LABEL[turn.kind]}</Badge>
        <PriorityBadge priority={turn.requirement.priority} />
        <span className="min-w-0 truncate" title={turn.requirement.text}>
          {turn.requirement.text}
        </span>
      </div>
      <p className="text-lg leading-relaxed font-medium">{turn.question}</p>

      {(turn.evidence.length > 0 || removed) && (
        <details className="text-sm">
          <summary className="cursor-pointer text-muted-foreground hover:text-foreground">
            Based on your experience
          </summary>
          {removed && (
            <p className="mt-2 text-xs text-muted-foreground">
              Some of the excerpts this question refers to were removed with their document.
            </p>
          )}
          <ul className="mt-2 flex flex-col gap-2">
            {turn.evidence.map((e) => (
              <EvidenceItem key={e.chunk_id} evidence={e} />
            ))}
          </ul>
        </details>
      )}

      <div className="text-sm">
        <button
          type="button"
          onClick={() => setShowHints((v) => !v)}
          aria-expanded={showHints}
          className="inline-flex items-center gap-1.5 text-muted-foreground hover:text-foreground"
        >
          <LightbulbIcon className="size-4" />
          {showHints ? "Hide" : "Show"} what a strong answer covers
        </button>
        {showHints && (
          <ul className="mt-2 list-disc space-y-1 pl-6 text-muted-foreground">
            {turn.rubric_hints.map((hint) => (
              <li key={hint}>{hint}</li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
