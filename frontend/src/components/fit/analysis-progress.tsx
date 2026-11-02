"use client";

import { Loader2Icon } from "lucide-react";
import { useEffect, useState } from "react";

export type Stage = { from: number; label: string };

// The analysis is one synchronous request, so the server reports no progress. These stages
// follow the pipeline's order with rough timings (the match call is ~3–5 s in the fit eval);
// they tell the user what is happening, not exactly when each step finishes.
const ANALYSIS_STAGES: Stage[] = [
  { from: 0, label: "Retrieving evidence for each requirement…" },
  { from: 2, label: "Matching requirements against your evidence…" },
  { from: 12, label: "Validating citations and scoring…" },
  { from: 25, label: "Still working. A long job description can take up to a minute…" },
];

export function AnalysisProgress({
  startedAt,
  requirementCount,
}: {
  startedAt: number;
  requirementCount: number;
}) {
  return (
    <StagedProgress
      startedAt={startedAt}
      stages={ANALYSIS_STAGES}
      detail={`${requirementCount} requirements`}
    />
  );
}

/** Elapsed-time stages for a synchronous request that reports no progress of its own. */
export function StagedProgress({
  startedAt,
  stages,
  detail,
}: {
  startedAt: number;
  stages: Stage[];
  detail?: string;
}) {
  const [now, setNow] = useState(startedAt);

  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 500);
    return () => clearInterval(timer);
  }, []);

  const seconds = Math.max(0, Math.floor((now - startedAt) / 1000));
  const stage = stages.findLast((s) => seconds >= s.from) ?? stages[0];

  return (
    <div
      role="status"
      className="flex items-center gap-3 rounded-lg border bg-muted/40 px-4 py-3 text-sm"
    >
      <Loader2Icon className="size-4 shrink-0 animate-spin text-muted-foreground" />
      <span className="flex-1">
        {stage.label}
        {detail && <span className="text-muted-foreground"> ({detail})</span>}
      </span>
      <span className="tabular-nums text-muted-foreground">{seconds}s</span>
    </div>
  );
}
