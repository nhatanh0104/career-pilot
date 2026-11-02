"use client";

import { toast } from "sonner";

import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { errorText } from "@/lib/api/client";
import { useUpdateJobStatus } from "@/lib/api/queries";
import { JOB_STATUSES, STATUS_LABELS, isJobStatus, type JobStatus } from "@/lib/jobs";
import { cn } from "@/lib/utils";

const STATUS_ITEMS = JOB_STATUSES.map((value) => ({ value, label: STATUS_LABELS[value] }));

export const statusErrorToast = (error: Error) =>
  toast.error(`Couldn't update the status: ${errorText(error)}`);

/** Tracker status, saved as soon as it's picked (optimistically; rolled back on failure). */
export function StatusSelect({
  id,
  status,
  label,
  className,
}: {
  id: number;
  status: JobStatus;
  /** Names the job for screen readers, e.g. "Data Engineer at Acme". */
  label: string;
  className?: string;
}) {
  const update = useUpdateJobStatus();
  return (
    <Select
      items={STATUS_ITEMS}
      value={status}
      disabled={update.isPending}
      onValueChange={(value) => {
        if (!isJobStatus(value) || value === status) return;
        update.mutate({ id, status: value }, { onError: statusErrorToast });
      }}
    >
      <SelectTrigger size="sm" className={cn("w-32", className)} aria-label={`Status of ${label}`}>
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
