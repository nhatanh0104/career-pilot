"use client";

import { ExternalLinkIcon, Trash2Icon } from "lucide-react";
import Link from "next/link";
import { toast } from "sonner";

import { ConfirmDelete } from "@/components/confirm-delete";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button, buttonVariants } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { errorText } from "@/lib/api/client";
import {
  JOB_STATUSES,
  useDeleteJob,
  useJobs,
  useUpdateJobStatus,
  type JobStatus,
} from "@/lib/api/queries";
import { formatDate } from "@/lib/format";

export const DELETE_JOB_DESCRIPTION =
  "Its requirements and all its fit analyses are deleted too. Your documents are not affected. This can't be undone.";

export function JobsTable() {
  const { data, error, isPending } = useJobs();
  const deleteJob = useDeleteJob();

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

  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead>Company</TableHead>
          <TableHead>Title</TableHead>
          <TableHead>Status</TableHead>
          <TableHead className="text-right">Requirements</TableHead>
          <TableHead>Added</TableHead>
          <TableHead className="w-0">
            <span className="sr-only">Actions</span>
          </TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {data.map((job) => (
          <TableRow key={job.id}>
            <TableCell className="font-medium">{job.company}</TableCell>
            <TableCell>
              <div className="flex items-center gap-2">
                <Link href={`/jobs/${job.id}`} className="hover:underline">
                  {job.title}
                </Link>
                {job.url && (
                  <a
                    href={job.url}
                    target="_blank"
                    rel="noreferrer"
                    className="text-muted-foreground hover:text-foreground"
                    aria-label="Open the job posting"
                  >
                    <ExternalLinkIcon className="size-3.5" />
                  </a>
                )}
              </div>
            </TableCell>
            <TableCell>
              <StatusSelect id={job.id} status={job.status} label={`${job.title} at ${job.company}`} />
            </TableCell>
            <TableCell className="text-right tabular-nums">{job.requirement_count}</TableCell>
            <TableCell className="text-muted-foreground">{formatDate(job.created_at)}</TableCell>
            <TableCell>
              <ConfirmDelete
                trigger={
                  <Button
                    variant="ghost"
                    size="icon-sm"
                    aria-label={`Delete ${job.title} at ${job.company}`}
                  >
                    <Trash2Icon />
                  </Button>
                }
                title={`Delete ${job.title} at ${job.company}?`}
                description={DELETE_JOB_DESCRIPTION}
                onConfirm={async () => {
                  await deleteJob.mutateAsync(job.id);
                  toast.success(`Deleted ${job.title} at ${job.company}.`);
                }}
              />
            </TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}

const STATUS_ITEMS = JOB_STATUSES.map((value) => ({
  value,
  label: value.charAt(0).toUpperCase() + value.slice(1),
}));

/** Tracker status, saved as soon as it's picked (optimistically; rolled back on failure). */
function StatusSelect({ id, status, label }: { id: number; status: JobStatus; label: string }) {
  const update = useUpdateJobStatus();
  return (
    <Select
      items={STATUS_ITEMS}
      value={status}
      disabled={update.isPending}
      onValueChange={(value) => {
        if (!value || value === status) return;
        update.mutate(
          { id, status: value as JobStatus },
          { onError: (error) => toast.error(`Couldn't update the status: ${errorText(error)}`) },
        );
      }}
    >
      <SelectTrigger size="sm" className="w-32" aria-label={`Status of ${label}`}>
        <SelectValue />
      </SelectTrigger>
      <SelectContent alignItemWithTrigger={false}>
        {STATUS_ITEMS.map(({ value, label }) => (
          <SelectItem key={value} value={value}>
            {label}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}
