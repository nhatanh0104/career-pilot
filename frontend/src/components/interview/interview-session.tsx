"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useLayoutEffect, useState } from "react";

import { ErrorAlert } from "@/components/error-alert";
import { StagedProgress, type Stage } from "@/components/fit/analysis-progress";
import { AnswerFeedback } from "@/components/interview/answer-feedback";
import { AnswerForm, type SubmitMode } from "@/components/interview/answer-form";
import { QuestionCard } from "@/components/interview/question-card";
import { SessionSummary } from "@/components/interview/session-summary";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Skeleton } from "@/components/ui/skeleton";
import { ApiError, errorText } from "@/lib/api/client";
import {
  useAnswerTurn,
  useEvaluateTurn,
  useInterview,
  usePendingEvaluations,
  type Interview,
} from "@/lib/api/queries";
import { formatDateTime } from "@/lib/format";
import { cn } from "@/lib/utils";

export function InterviewSession() {
  const params = useParams<{ id: string }>();
  const id = Number(params.id);
  const { data: interview, error, isPending, refetch } = useInterview(id);

  if (!Number.isInteger(id) || id <= 0 || (error instanceof ApiError && error.status === 404)) {
    return <NotFound />;
  }
  if (error) {
    return (
      <ErrorAlert error={error} onRetry={() => void refetch()} />
    );
  }
  if (isPending) return <InterviewSessionSkeleton />;
  // Keyed so another session starts from its own first unanswered question.
  return <SessionRunner key={interview.id} interview={interview} />;
}

// One synchronous request; the coach makes a few lookups (≤ 6 model turns), typically
// 5-15 s. The stages describe the loop, not its actual progress.
const EVALUATION_STAGES: Stage[] = [
  { from: 0, label: "Reading your answer…" },
  { from: 3, label: "Checking your claims against your résumé and notes…" },
  { from: 10, label: "Scoring and writing feedback…" },
  { from: 30, label: "Still working. The coach is taking a few more lookups…" },
];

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
  const evaluate = useEvaluateTurn(interview.id, interview.job_id);
  // Read from the mutation cache, so an evaluation still running after the user left (and
  // came back, or moved to another question) keeps its progress.
  const evaluating = usePendingEvaluations(interview.id);
  const { reset: resetAnswer } = answer;
  const { reset: resetEvaluate } = evaluate;
  const total = interview.turns.length;

  // Leaving the page hides it instead of unmounting it: drop failed requests' errors. Drafts
  // and the current question stay, so the user picks up where they left off. A running
  // evaluation still lands in the cache (the hook's onSuccess).
  useLayoutEffect(
    () => () => {
      resetAnswer();
      resetEvaluate();
    },
    [resetAnswer, resetEvaluate],
  );

  function go(next: Position) {
    resetAnswer();
    resetEvaluate();
    setPosition(next);
  }

  const advance = (index: number) => go(index + 1 < total ? index + 1 : "summary");

  const clearDraft = (turnId: number) =>
    setDrafts((d) => {
      const rest = { ...d };
      delete rest[turnId];
      return rest;
    });

  let body;
  if (position === "summary") {
    body = <SessionSummary interview={interview} onOpen={go} />;
  } else {
    const index = position;
    const turn = interview.turns[index];
    const draft = drafts[turn.id] ?? turn.answer ?? "";
    const startedAt = evaluating.get(turn.id);
    const evaluateError = evaluate.variables === turn.id ? evaluate.error : null;

    const submit = (mode: SubmitMode) => {
      const text = draft.trim();
      const next = () => {
        clearDraft(turn.id);
        if (mode === "save") advance(index);
        else evaluate.mutate(turn.id);
      };
      if (text === turn.answer) return next();
      resetEvaluate();
      answer.mutate({ turnId: turn.id, answer: text }, { onSuccess: next });
    };

    body = (
      <div className="flex flex-col gap-5">
        <QuestionCard key={turn.id} turn={turn} index={index} total={total} />
        <AnswerForm
          key={`form-${turn.id}`}
          turn={turn}
          draft={draft}
          onDraftChange={(value) => setDrafts((d) => ({ ...d, [turn.id]: value }))}
          onSubmit={submit}
          onNext={() => advance(index)}
          onPrevious={index > 0 ? () => go(index - 1) : undefined}
          isLast={index === total - 1}
          pending={answer.isPending ? "saving" : startedAt !== undefined ? "evaluating" : null}
          error={answer.error}
        />
        {startedAt !== undefined && (
          <StagedProgress startedAt={startedAt} stages={EVALUATION_STAGES} />
        )}
        {evaluateError && (
          <Alert variant="destructive">
            <AlertDescription>
              {errorText(evaluateError)} Your answer is saved; ask for feedback again.
            </AlertDescription>
          </Alert>
        )}
        {turn.evaluation && startedAt === undefined && (
          <AnswerFeedback
            evaluation={turn.evaluation}
            stale={draft.trim() !== (turn.answer ?? "")}
          />
        )}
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
          {interview.average_score !== null &&
            ` · average ${interview.average_score.toFixed(1)}/5 over ${interview.evaluated_count} scored`}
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

/** One dot per question (filled = saved, ring = current, amber dot = unsaved draft, green
 * dot = has feedback) + summary. */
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
            aria-label={`Question ${i + 1}${saved ? ", answered" : ""}${turn.evaluation ? `, scored ${turn.evaluation.overall.toFixed(1)} of 5` : ""}${draft ? ", unsaved draft" : ""}`}
            title={turn.evaluation ? `Scored ${turn.evaluation.overall.toFixed(1)}/5` : undefined}
            className={cn(
              "relative flex size-8 items-center justify-center rounded-full border text-xs transition-colors",
              saved ? "bg-primary text-primary-foreground" : "text-muted-foreground hover:bg-muted",
              position === i && "ring-2 ring-ring ring-offset-2 ring-offset-background",
            )}
          >
            {i + 1}
            {draft ? (
              <span className="absolute -top-0.5 -right-0.5 size-2 rounded-full bg-amber-500" />
            ) : (
              turn.evaluation && (
                <span className="absolute -top-0.5 -right-0.5 size-2 rounded-full bg-emerald-600" />
              )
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
