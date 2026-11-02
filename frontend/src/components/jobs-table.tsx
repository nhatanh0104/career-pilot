"use client";

import { ExternalLinkIcon, Trash2Icon } from "lucide-react";
import Link from "next/link";
import { toast } from "sonner";

import { ConfirmDelete } from "@/components/confirm-delete";
import { ScoreLink } from "@/components/jobs/score-link";
import { StatusSelect } from "@/components/jobs/status-select";
import { Button } from "@/components/ui/button";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { useDeleteJob } from "@/lib/api/queries";
import { formatDate } from "@/lib/format";
import type { JobSummary } from "@/lib/jobs";

export const DELETE_JOB_DESCRIPTION =
  "Its requirements and all its fit analyses are deleted too. Your documents are not affected. This can't be undone.";

export function JobsTable({ jobs }: { jobs: JobSummary[] }) {
  const deleteJob = useDeleteJob();

  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead>Company</TableHead>
          <TableHead>Title</TableHead>
          <TableHead>Status</TableHead>
          <TableHead>Fit</TableHead>
          <TableHead className="text-right">Requirements</TableHead>
          <TableHead>Updated</TableHead>
          <TableHead>Added</TableHead>
          <TableHead className="w-0">
            <span className="sr-only">Actions</span>
          </TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {jobs.map((job) => (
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
            <TableCell>
              <ScoreLink job={job} />
            </TableCell>
            <TableCell className="text-right tabular-nums">{job.requirement_count}</TableCell>
            <TableCell className="text-muted-foreground">{formatDate(job.updated_at)}</TableCell>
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
