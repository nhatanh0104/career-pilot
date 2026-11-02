"use client";

import { KanbanIcon, TableIcon } from "lucide-react";
import Link from "next/link";
import { usePathname, useRouter, useSearchParams } from "next/navigation";

import { JobBoard } from "@/components/jobs/job-board";
import { JobsTable } from "@/components/jobs-table";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button, buttonVariants } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { errorText } from "@/lib/api/client";
import { useJobs } from "@/lib/api/queries";
import {
  JOB_STATUSES,
  STATUS_LABELS,
  countByStatus,
  filterJobs,
  parseStatuses,
  type JobStatus,
} from "@/lib/jobs";
import { cn } from "@/lib/utils";

type View = "table" | "board";

/**
 * The tracker: the user's jobs as a table or a board, filtered by status. The view and the
 * filter live in the URL (`?view=board&status=applied,interviewing`), so they survive reloads
 * and Back/Forward and can be linked to. Filtering is client-side over the one cached list.
 */
export function JobsTracker() {
  const { data, error, isPending } = useJobs();
  const searchParams = useSearchParams();
  const router = useRouter();
  const pathname = usePathname();

  const view: View = searchParams.get("view") === "board" ? "board" : "table";
  const selected = parseStatuses(searchParams.get("status"));

  function setParams(next: { view?: View; statuses?: JobStatus[] }) {
    const params = new URLSearchParams(searchParams);
    const nextView = next.view ?? view;
    const nextStatuses = next.statuses ?? selected;
    if (nextView === "board") params.set("view", "board");
    else params.delete("view");
    if (nextStatuses.length > 0) params.set("status", nextStatuses.join(","));
    else params.delete("status");
    const query = params.toString();
    router.replace(query ? `${pathname}?${query}` : pathname, { scroll: false });
  }

  function toggleStatus(status: JobStatus) {
    const next = selected.includes(status)
      ? selected.filter((s) => s !== status)
      : JOB_STATUSES.filter((s) => s === status || selected.includes(s));
    setParams({ statuses: next });
  }

  if (isPending) return <Skeleton className="h-32 w-full" />;
  if (error) {
    return (
      <Alert variant="destructive">
        <AlertDescription>{errorText(error)}</AlertDescription>
      </Alert>
    );
  }
  if (data.length === 0) {
    return (
      <div className="flex flex-col items-center gap-3 rounded-lg border border-dashed p-8 text-center">
        <p className="text-sm text-muted-foreground">
          No jobs yet. Paste a job description to extract its requirements.
        </p>
        <Link href="/jobs/new" className={buttonVariants()}>
          New job
        </Link>
      </div>
    );
  }

  const counts = countByStatus(data);
  const jobs = filterJobs(data, selected);

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div role="group" aria-label="Filter by status" className="flex flex-wrap gap-1.5">
          <FilterChip
            label="All"
            count={data.length}
            pressed={selected.length === 0}
            onClick={() => setParams({ statuses: [] })}
          />
          {JOB_STATUSES.map((status) => (
            <FilterChip
              key={status}
              label={STATUS_LABELS[status]}
              count={counts[status]}
              pressed={selected.includes(status)}
              onClick={() => toggleStatus(status)}
            />
          ))}
        </div>
        <div role="group" aria-label="View" className="flex gap-1">
          <Button
            variant={view === "table" ? "secondary" : "ghost"}
            size="sm"
            aria-pressed={view === "table"}
            onClick={() => setParams({ view: "table" })}
          >
            <TableIcon />
            Table
          </Button>
          <Button
            variant={view === "board" ? "secondary" : "ghost"}
            size="sm"
            aria-pressed={view === "board"}
            onClick={() => setParams({ view: "board" })}
          >
            <KanbanIcon />
            Board
          </Button>
        </div>
      </div>

      {view === "board" ? (
        <JobBoard jobs={jobs} statuses={selected.length > 0 ? selected : JOB_STATUSES} />
      ) : jobs.length === 0 ? (
        <div className="flex flex-col items-center gap-2 rounded-lg border border-dashed p-8 text-center">
          <p className="text-sm text-muted-foreground">No jobs with this status.</p>
          <Button variant="outline" size="sm" onClick={() => setParams({ statuses: [] })}>
            Clear filter
          </Button>
        </div>
      ) : (
        <JobsTable jobs={jobs} />
      )}
    </div>
  );
}

function FilterChip({
  label,
  count,
  pressed,
  onClick,
}: {
  label: string;
  count: number;
  pressed: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      aria-pressed={pressed}
      onClick={onClick}
      className={cn(
        "inline-flex h-7 items-center gap-1.5 rounded-full border px-3 text-xs font-medium transition-colors focus-visible:ring-3 focus-visible:ring-ring/50 focus-visible:outline-none",
        pressed
          ? "border-primary bg-primary text-primary-foreground"
          : "text-muted-foreground hover:bg-muted hover:text-foreground",
      )}
    >
      {label}
      <span className={cn("tabular-nums", pressed ? "opacity-80" : "opacity-70")}>{count}</span>
    </button>
  );
}
