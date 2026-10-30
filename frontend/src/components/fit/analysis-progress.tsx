"use client";

import { Loader2Icon } from "lucide-react";
import { useEffect, useState } from "react";

// The analysis is one synchronous request, so the server reports no progress. These stages
// follow the pipeline's order with rough timings (the match call is ~3–5 s in the fit eval);
// they tell the user what is happening, not exactly when each step finishes.
const STAGES: { from: number; label: string }[] = [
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
  const [now, setNow] = useState(startedAt);

  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 500);
    return () => clearInterval(timer);
  }, []);

  const seconds = Math.max(0, Math.floor((now - startedAt) / 1000));
  const stage = STAGES.findLast((s) => seconds >= s.from) ?? STAGES[0];

  return (
    <div
      role="status"
      className="flex items-center gap-3 rounded-lg border bg-muted/40 px-4 py-3 text-sm"
    >
      <Loader2Icon className="size-4 shrink-0 animate-spin text-muted-foreground" />
      <span className="flex-1">
        {stage.label}
        <span className="text-muted-foreground"> ({requirementCount} requirements)</span>
      </span>
      <span className="tabular-nums text-muted-foreground">{seconds}s</span>
    </div>
  );
}
