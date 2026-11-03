"use client";

import { ExternalLinkIcon, Trash2Icon } from "lucide-react";
import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { toast } from "sonner";

import { ApplicationSection } from "@/components/application/application-section";
import { ConfirmDelete } from "@/components/confirm-delete";
import { FitAnalysisSection } from "@/components/fit/fit-analysis";
import { InterviewSection } from "@/components/interview/interview-section";
import { StatusSelect } from "@/components/jobs/status-select";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { ApiError, errorText } from "@/lib/api/client";
import { DELETE_JOB_DESCRIPTION } from "@/components/jobs-table";
import { useDeleteJob, useJob } from "@/lib/api/queries";
import { formatDate } from "@/lib/format";

export function JobDetail() {
  const params = useParams<{ id: string }>();
  const id = Number(params.id);
  const router = useRouter();
  const { data: job, error, isPending } = useJob(id);
  const deleteJob = useDeleteJob();

  if (!Number.isInteger(id) || id <= 0 || (error instanceof ApiError && error.status === 404)) {
    return <NotFound />;
  }
  if (error) {
    return (
      <Alert variant="destructive">
        <AlertDescription>{errorText(error)}</AlertDescription>
      </Alert>
    );
  }
  if (isPending) return <JobDetailSkeleton />;

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-col gap-2">
        <Link href="/jobs" className="text-sm text-muted-foreground hover:text-foreground">
          ← Jobs
        </Link>
        <div className="flex flex-wrap items-center gap-3">
          <h1 className="text-2xl font-semibold tracking-tight">{job.title}</h1>
          <StatusSelect id={job.id} status={job.status} label={`${job.title} at ${job.company}`} />
          <ConfirmDelete
            trigger={
              <Button variant="outline" size="sm" className="ml-auto">
                <Trash2Icon />
                Delete job
              </Button>
            }
            title={`Delete ${job.title} at ${job.company}?`}
            description={DELETE_JOB_DESCRIPTION}
            onConfirm={async () => {
              await deleteJob.mutateAsync(job.id);
              toast.success(`Deleted ${job.title} at ${job.company}.`);
              router.push("/jobs");
            }}
          />
        </div>
        <p className="flex items-center gap-2 text-sm text-muted-foreground">
          {job.company} · added {formatDate(job.created_at)}
          {job.url && (
            <a
              href={job.url}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 hover:text-foreground"
            >
              posting <ExternalLinkIcon className="size-3.5" />
            </a>
          )}
        </p>
      </div>

      <FitAnalysisSection key={job.id} job={job} />

      <ApplicationSection key={`application-${job.id}`} job={job} />

      <InterviewSection key={`interview-${job.id}`} job={job} />

      <details className="rounded-lg border p-4">
        <summary className="cursor-pointer text-sm font-medium">Job description</summary>
        <pre className="mt-3 whitespace-pre-wrap font-sans text-sm text-muted-foreground">
          {job.jd_text}
        </pre>
      </details>
    </div>
  );
}

function NotFound() {
  return (
    <div className="flex flex-col items-start gap-2">
      <h1 className="text-2xl font-semibold tracking-tight">Job not found</h1>
      <Link href="/jobs" className="text-sm text-muted-foreground hover:text-foreground">
        ← Back to jobs
      </Link>
    </div>
  );
}

export function JobDetailSkeleton() {
  return (
    <div className="flex flex-col gap-6">
      <Skeleton className="h-10 w-2/3" />
      <Skeleton className="h-64 w-full" />
    </div>
  );
}
