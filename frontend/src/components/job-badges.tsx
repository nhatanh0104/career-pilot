import { Badge } from "@/components/ui/badge";
import type { Schemas } from "@/lib/api/client";
import { cn } from "@/lib/utils";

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

type MatchLevel = Schemas["RequirementMatchOut"]["level"];

const LEVEL_STYLE: Record<MatchLevel, string> = {
  strong: "border-transparent bg-emerald-500/15 text-emerald-700 dark:text-emerald-400",
  partial: "border-transparent bg-amber-500/15 text-amber-700 dark:text-amber-400",
  none: "border-border text-muted-foreground",
};

export function LevelBadge({ level }: { level: MatchLevel }) {
  return (
    <Badge variant="outline" className={cn("capitalize", LEVEL_STYLE[level])}>
      {level === "none" ? "No match" : level}
    </Badge>
  );
}
