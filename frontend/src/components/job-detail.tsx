"use client";

import { ExternalLinkIcon, Trash2Icon } from "lucide-react";
import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { toast } from "sonner";

import { ConfirmDelete } from "@/components/confirm-delete";

import { PriorityBadge, StatusBadge } from "@/components/job-badges";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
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
          <StatusBadge status={job.status} />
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

      <Card>
        <CardHeader>
          <CardTitle>Requirements</CardTitle>
          <CardDescription>
            {job.requirements.length} extracted from the job description, in posting order.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <ol className="flex flex-col divide-y">
            {job.requirements.map((req) => (
              <li key={req.id} className="flex items-start gap-3 py-2.5">
                <PriorityBadge priority={req.priority} />
                <span className="flex-1 text-sm">{req.text}</span>
                <Badge variant="outline" className="text-muted-foreground">
                  {req.category.replace("_", " ")}
                </Badge>
              </li>
            ))}
          </ol>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Fit analysis</CardTitle>
          <CardDescription>
            Matching these requirements against your documents is coming next (D9).
          </CardDescription>
        </CardHeader>
      </Card>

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
