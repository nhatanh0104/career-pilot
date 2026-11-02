import type { Schemas } from "@/lib/api/client";

export type JobStatus = Schemas["JobSummary"]["status"];
export type JobSummary = Schemas["JobSummary"];

/** Tracker order: the board's columns, the filter chips and the status dropdown. */
export const JOB_STATUSES: JobStatus[] = ["saved", "applied", "interviewing", "offer", "rejected"];

export const STATUS_LABELS: Record<JobStatus, string> = {
  saved: "Saved",
  applied: "Applied",
  interviewing: "Interviewing",
  offer: "Offer",
  rejected: "Rejected",
};

export function isJobStatus(value: unknown): value is JobStatus {
  return typeof value === "string" && (JOB_STATUSES as string[]).includes(value);
}

/** `?status=applied,interviewing` → known statuses in tracker order; unknown values are dropped. */
export function parseStatuses(param: string | null): JobStatus[] {
  const wanted = new Set((param ?? "").split(","));
  return JOB_STATUSES.filter((status) => wanted.has(status));
}

/** No statuses selected means no filter. */
export function filterJobs(jobs: JobSummary[], statuses: JobStatus[]): JobSummary[] {
  if (statuses.length === 0) return jobs;
  const wanted = new Set(statuses);
  return jobs.filter((job) => wanted.has(job.status));
}

export function countByStatus(jobs: JobSummary[]): Record<JobStatus, number> {
  const counts = Object.fromEntries(JOB_STATUSES.map((s) => [s, 0])) as Record<JobStatus, number>;
  for (const job of jobs) counts[job.status] += 1;
  return counts;
}

/** Board columns: every status, most recently changed first. */
export function groupByStatus(jobs: JobSummary[]): Record<JobStatus, JobSummary[]> {
  const groups = Object.fromEntries(JOB_STATUSES.map((s) => [s, []])) as unknown as Record<
    JobStatus,
    JobSummary[]
  >;
  for (const job of jobs) groups[job.status].push(job);
  for (const status of JOB_STATUSES) {
    groups[status].sort((a, b) => Date.parse(b.updated_at) - Date.parse(a.updated_at) || b.id - a.id);
  }
  return groups;
}
