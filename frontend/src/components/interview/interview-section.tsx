"use client";

import { useQueryClient } from "@tanstack/react-query";
import { MessageSquareIcon, Trash2Icon } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useLayoutEffect, useState } from "react";
import { toast } from "sonner";

import { ErrorAlert } from "@/components/error-alert";
import { ConfirmDelete } from "@/components/confirm-delete";
import { StagedProgress, type Stage } from "@/components/fit/analysis-progress";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button, buttonVariants } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { ApiError, errorText, type Schemas } from "@/lib/api/client";
import {
  startInterviewMutationKey,
  useDeleteInterview,
  useInterviews,
  useStartInterview,
  type InterviewSummary,
} from "@/lib/api/queries";
import { formatDateTime } from "@/lib/format";

// Backend MIN_QUESTIONS..MAX_QUESTIONS, default DEFAULT_QUESTIONS.
const COUNTS = [3, 4, 5, 6, 7, 8].map((n) => ({ value: String(n), label: `${n} questions` }));
const DEFAULT_COUNT = "5";

// One synchronous LLM call after retrieval.
const STAGES: Stage[] = [
  { from: 0, label: "Finding your experience for each requirement…" },
  { from: 2, label: "Writing questions for your weakest must-haves first…" },
  { from: 20, label: "Still working. This can take up to a minute…" },
];

export function InterviewSection({ job }: { job: Schemas["JobOut"] }) {
  const queryClient = useQueryClient();
  const router = useRouter();
  const sessions = useInterviews(job.id);
  const start = useStartInterview(job.id);
  const { reset } = start;
  const [count, setCount] = useState(DEFAULT_COUNT);

  // Leaving the page hides it instead of unmounting it: clear a finished start's error, but
  // keep one in flight so its progress is there on return.
  useLayoutEffect(
    () => () => {
      if (queryClient.isMutating({ mutationKey: startInterviewMutationKey(job.id) }) === 0) {
        reset();
      }
    },
    [queryClient, job.id, reset],
  );

  function run() {
    start.mutate(Number(count), {
      // Only while this page still observes the mutation: no surprise redirect after leaving.
      onSuccess: (interview) => router.push(`/interviews/${interview.id}`),
    });
  }

  let body;
  if (sessions.isPending) {
    body = <Skeleton className="h-24 w-full" />;
  } else if (sessions.error) {
    body = (
      <ErrorAlert error={sessions.error} onRetry={() => void sessions.refetch()} />
    );
  } else if (sessions.data.length === 0) {
    body = !start.isPending && (
      <p className="rounded-lg border border-dashed p-6 text-center text-sm text-muted-foreground">
        No practice sessions yet. Each session asks one question per requirement, starting with
        the must-haves your fit analysis found weakest, and refers to your own projects where it
        can.
      </p>
    );
  } else {
    body = (
      <ul className="flex flex-col divide-y rounded-lg border">
        {sessions.data.map((s) => (
          <SessionRow key={s.id} session={s} jobId={job.id} />
        ))}
      </ul>
    );
  }

  return (
    <section className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center gap-3">
        <h2 className="text-lg font-semibold tracking-tight">Interview practice</h2>
        <div className="ml-auto flex items-center gap-2">
          <Select
            items={COUNTS}
            value={count}
            onValueChange={(value) => value && setCount(value)}
            disabled={start.isPending}
          >
            <SelectTrigger size="sm" aria-label="Number of questions">
              <SelectValue />
            </SelectTrigger>
            <SelectContent alignItemWithTrigger={false}>
              {COUNTS.map(({ value, label }) => (
                <SelectItem key={value} value={value}>
                  {label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <Button size="sm" onClick={run} disabled={start.isPending || sessions.isPending}>
            <MessageSquareIcon />
            {start.isPending ? "Preparing…" : "Start a session"}
          </Button>
        </div>
      </div>
      {start.isPending && <StagedProgress startedAt={start.submittedAt} stages={STAGES} />}
      {start.error && <StartError error={start.error} />}
      {body}
    </section>
  );
}

function SessionRow({ session, jobId }: { session: InterviewSummary; jobId: number }) {
  const deleteInterview = useDeleteInterview(jobId);
  const done = session.answered_count === session.question_count;

  return (
    <li className="flex flex-wrap items-center gap-3 px-4 py-3 text-sm">
      <span>{formatDateTime(session.created_at)}</span>
      <Badge variant={done ? "secondary" : "outline"}>
        {session.answered_count}/{session.question_count} answered
      </Badge>
      {session.average_score !== null && (
        <span className="text-muted-foreground">
          avg {session.average_score.toFixed(1)}/5 ({session.evaluated_count} scored)
        </span>
      )}
      <div className="ml-auto flex items-center gap-1">
        <Link
          href={`/interviews/${session.id}`}
          className={buttonVariants({ variant: "outline", size: "sm" })}
        >
          {done ? "Review" : session.answered_count > 0 ? "Continue" : "Start"}
        </Link>
        <ConfirmDelete
          trigger={
            <Button variant="ghost" size="sm" aria-label="Delete this session">
              <Trash2Icon />
            </Button>
          }
          title="Delete this practice session?"
          description="Its questions and your answers are deleted. Other sessions stay."
          onConfirm={async () => {
            await deleteInterview.mutateAsync(session.id);
            toast.success("Deleted.");
          }}
        />
      </div>
    </li>
  );
}

function StartError({ error }: { error: Error }) {
  const conflict = error instanceof ApiError && error.status === 409;
  return (
    <Alert variant="destructive">
      <AlertTitle>No session was started</AlertTitle>
      <AlertDescription>
        {errorText(error)}{" "}
        {conflict && /résumé|notes/i.test(error.message) ? (
          <Link href="/documents">Go to Documents</Link>
        ) : (
          !conflict && "Nothing was saved, so it's safe to try again."
        )}
      </AlertDescription>
    </Alert>
  );
}
