import { Badge } from "@/components/ui/badge";
import type { Schemas } from "@/lib/api/client";

type JobStatus = Schemas["JobSummary"]["status"];
type Priority = Schemas["RequirementOut"]["priority"];

const STATUS_VARIANT: Record<JobStatus, "default" | "secondary" | "outline" | "destructive"> = {
  saved: "secondary",
  applied: "outline",
  interviewing: "default",
  offer: "default",
  rejected: "destructive",
};

export function StatusBadge({ status }: { status: JobStatus }) {
  return (
    <Badge variant={STATUS_VARIANT[status]} className="capitalize">
      {status}
    </Badge>
  );
}

export function PriorityBadge({ priority }: { priority: Priority }) {
  return (
    <Badge variant={priority === "must" ? "default" : "secondary"}>
      {priority === "must" ? "Must" : "Nice"}
    </Badge>
  );
}
