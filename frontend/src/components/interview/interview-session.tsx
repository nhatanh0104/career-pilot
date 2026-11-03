"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useLayoutEffect, useState } from "react";

import { AnswerForm } from "@/components/interview/answer-form";
import { QuestionCard } from "@/components/interview/question-card";
import { SessionSummary } from "@/components/interview/session-summary";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Skeleton } from "@/components/ui/skeleton";
import { ApiError, errorText } from "@/lib/api/client";
import { useAnswerTurn, useInterview, type Interview } from "@/lib/api/queries";
import { formatDateTime } from "@/lib/format";
import { cn } from "@/lib/utils";

export function InterviewSession() {
  const params = useParams<{ id: string }>();
  const id = Number(params.id);
  const { data: interview, error, isPending } = useInterview(id);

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
  if (isPending) return <InterviewSessionSkeleton />;
  // Keyed so another session starts from its own first unanswered question.
  return <SessionRunner key={interview.id} interview={interview} />;
}

// A turn index, or "summary" once past the last question.
type Position = number | "summary";

function firstOpen(interview: Interview): Position {
  const i = interview.turns.findIndex((t) => t.answer === null);
  return i === -1 ? "summary" : i;
}

function SessionRunner({ interview }: { interview: Interview }) {
  const [position, setPosition] = useState<Position>(() => firstOpen(interview));
  // Unsaved text per turn id; a turn without an entry shows its saved answer.
  const [drafts, setDrafts] = useState<Record<number, string>>({});
  const answer = useAnswerTurn(interview.id, interview.job_id);
  const { reset } = answer;
  const total = interview.turns.length;

  // Leaving the page hides it instead of unmounting it: drop a failed save's error. Drafts
  // and the current question stay, so the user picks up where they left off.
  useLayoutEffect(() => () => reset(), [reset]);

  function go(next: Position) {
    reset();
    setPosition(next);
  }

  const advance = (index: number) => go(index + 1 < total ? index + 1 : "summary");

  let body;
  if (position === "summary") {
    body = <SessionSummary interview={interview} onOpen={go} />;
  } else {
    const turn = interview.turns[position];
    const draft = drafts[turn.id] ?? turn.answer ?? "";
    body = (
      <div className="flex flex-col gap-5">
        <QuestionCard key={turn.id} turn={turn} index={position} total={total} />
        <AnswerForm
          key={`form-${turn.id}`}
          turn={turn}
          draft={draft}
          onDraftChange={(value) => setDrafts((d) => ({ ...d, [turn.id]: value }))}
          onSave={() => {
            const text = draft.trim();
            if (text === turn.answer) return advance(position);
            answer.mutate(
              { turnId: turn.id, answer: text },
              {
                onSuccess: () => {
                  setDrafts((d) => {
                    const rest = { ...d };
                    delete rest[turn.id];
                    return rest;
                  });
                  advance(position);
                },
              },
            );
          }}
          onSkip={() => advance(position)}
          onPrevious={position > 0 ? () => go(position - 1) : undefined}
          isLast={position === total - 1}
          pending={answer.isPending}
          error={answer.error}
        />
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-col gap-2">
        <Link
          href={`/jobs/${interview.job_id}`}
          className="text-sm text-muted-foreground hover:text-foreground"
        >
          ← {interview.job_title} at {interview.job_company}
        </Link>
        <h1 className="text-2xl font-semibold tracking-tight">Interview practice</h1>
        <p className="text-sm text-muted-foreground">
          Started {formatDateTime(interview.created_at)} · {interview.answered_count}/{total}{" "}
          answered
          {interview.degraded && " · questions picked with keyword search only"}
        </p>
      </div>
      <Steps
        interview={interview}
        position={position}
        drafts={drafts}
        onSelect={go}
        disabled={answer.isPending}
      />
      {body}
    </div>
  );
}

/** One dot per question (filled = saved, ring = current, dot = unsaved draft) + summary. */
function Steps({
  interview,
  position,
  drafts,
  onSelect,
  disabled,
}: {
  interview: Interview;
  position: Position;
  drafts: Record<number, string>;
  onSelect: (position: Position) => void;
  disabled: boolean;
}) {
  return (
    <nav aria-label="Questions" className="flex flex-wrap items-center gap-1.5">
      {interview.turns.map((turn, i) => {
        const saved = turn.answer !== null;
        const draft = drafts[turn.id] !== undefined && drafts[turn.id] !== (turn.answer ?? "");
        return (
          <button
            key={turn.id}
            type="button"
            onClick={() => onSelect(i)}
            disabled={disabled}
            aria-current={position === i ? "step" : undefined}
            aria-label={`Question ${i + 1}${saved ? ", answered" : ""}${draft ? ", unsaved draft" : ""}`}
            className={cn(
              "relative flex size-8 items-center justify-center rounded-full border text-xs transition-colors",
              saved ? "bg-primary text-primary-foreground" : "text-muted-foreground hover:bg-muted",
              position === i && "ring-2 ring-ring ring-offset-2 ring-offset-background",
            )}
          >
            {i + 1}
            {draft && (
              <span className="absolute -top-0.5 -right-0.5 size-2 rounded-full bg-amber-500" />
            )}
          </button>
        );
      })}
      <button
        type="button"
        onClick={() => onSelect("summary")}
        disabled={disabled}
        aria-current={position === "summary" ? "step" : undefined}
        className={cn(
          "ml-1 rounded-md px-2.5 py-1 text-sm text-muted-foreground hover:text-foreground",
          position === "summary" && "bg-muted text-foreground",
        )}
      >
        Summary
      </button>
    </nav>
  );
}

function NotFound() {
  return (
    <div className="flex flex-col items-start gap-2">
      <h1 className="text-2xl font-semibold tracking-tight">Session not found</h1>
      <Link href="/jobs" className="text-sm text-muted-foreground hover:text-foreground">
        ← Back to jobs
      </Link>
    </div>
  );
}

export function InterviewSessionSkeleton() {
  return (
    <div className="flex flex-col gap-6">
      <Skeleton className="h-10 w-1/2" />
      <Skeleton className="h-8 w-64" />
      <Skeleton className="h-64 w-full" />
    </div>
  );
}
