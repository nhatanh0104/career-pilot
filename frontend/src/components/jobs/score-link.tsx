import { TriangleAlertIcon } from "lucide-react";
import Link from "next/link";

import type { JobSummary } from "@/lib/jobs";
import { formatDateTime } from "@/lib/format";
import { cn } from "@/lib/utils";

/** The job's latest fit score, linked to the job page (which opens the newest run). */
export function ScoreLink({ job, className }: { job: JobSummary; className?: string }) {
  const latest = job.latest_analysis;
  if (!latest) {
    return (
      <Link
        href={`/jobs/${job.id}`}
        className={cn("text-sm text-muted-foreground hover:text-foreground", className)}
      >
        Not analyzed
      </Link>
    );
  }
  const runs = job.analysis_count === 1 ? "1 run" : `${job.analysis_count} runs`;
  const title = `Latest fit analysis, ${formatDateTime(latest.created_at)} (${runs})${
    latest.degraded ? ". Keyword-only retrieval." : ""
  }`;
  return (
    <Link
      href={`/jobs/${job.id}`}
      title={title}
      aria-label={`Fit score ${latest.overall_score} out of 100. ${title}`}
      className={cn(
        "inline-flex items-center gap-1 rounded-md text-sm font-medium tabular-nums hover:underline",
        className,
      )}
    >
      {latest.overall_score}
      <span className="text-xs font-normal text-muted-foreground">/100</span>
      {latest.degraded && <TriangleAlertIcon className="size-3.5 text-amber-600" />}
    </Link>
  );
}
