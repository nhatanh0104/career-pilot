"use client";

import {
  ArrowLeftIcon,
  ArrowRightIcon,
  RefreshCwIcon,
  SkipForwardIcon,
  SparklesIcon,
} from "lucide-react";

import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { errorText } from "@/lib/api/client";
import type { InterviewTurn } from "@/lib/api/queries";
import { cn } from "@/lib/utils";

// Backend MAX_ANSWER_CHARS.
export const MAX_ANSWER_CHARS = 6000;

export type SubmitMode = "feedback" | "save";

/** The answer box for one turn. The draft lives in the parent so switching questions (or
 * leaving the page) keeps it. The main action saves the answer (if it changed) and asks the
 * coach for feedback; "Save without feedback" saves and moves on. Once the saved answer has
 * feedback, the main action moves on. */
export function AnswerForm({
  turn,
  draft,
  onDraftChange,
  onSubmit,
  onNext,
  onPrevious,
  isLast,
  pending,
  error,
}: {
  turn: InterviewTurn;
  draft: string;
  onDraftChange: (value: string) => void;
  onSubmit: (mode: SubmitMode) => void;
  onNext: () => void;
  onPrevious?: () => void;
  isLast: boolean;
  pending: "saving" | "evaluating" | null;
  error: Error | null;
}) {
  const trimmed = draft.trim();
  const tooLong = draft.length > MAX_ANSWER_CHARS;
  const changed = trimmed !== (turn.answer ?? "");
  const done = turn.evaluation !== null && !changed;
  const busy = pending !== null;
  const canSave = !busy && trimmed !== "" && !tooLong;
  const id = `answer-${turn.id}`;

  return (
    <form
      className="flex flex-col gap-3"
      onSubmit={(e) => {
        e.preventDefault();
        if (done) onNext();
        else if (canSave) onSubmit("feedback");
      }}
    >
      <div className="flex items-baseline justify-between gap-3">
        <Label htmlFor={id}>Your answer</Label>
        <span
          className={cn("text-xs text-muted-foreground", tooLong && "text-destructive")}
          aria-live="polite"
        >
          {draft.length.toLocaleString()} / {MAX_ANSWER_CHARS.toLocaleString()}
        </span>
      </div>
      <Textarea
        id={id}
        value={draft}
        onChange={(e) => onDraftChange(e.target.value)}
        onKeyDown={(e) => {
          // Ctrl/Cmd+Enter submits, like most chat and review tools.
          if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
            e.preventDefault();
            e.currentTarget.form?.requestSubmit();
          }
        }}
        rows={10}
        placeholder="Answer as you would out loud: the situation, what you did, and the result."
        aria-invalid={tooLong || undefined}
        disabled={busy}
      />
      {error && (
        <Alert variant="destructive">
          <AlertDescription>
            {errorText(error)} Your draft is kept; try saving again.
          </AlertDescription>
        </Alert>
      )}
      <div className="flex flex-wrap items-center gap-2">
        {onPrevious && (
          <Button type="button" variant="ghost" size="sm" onClick={onPrevious} disabled={busy}>
            <ArrowLeftIcon />
            Previous
          </Button>
        )}
        <span className="ml-auto hidden text-xs text-muted-foreground sm:inline">
          Ctrl+Enter to {done ? "continue" : "submit"}
        </span>
        {!done && (
          <Button type="button" variant="outline" size="sm" onClick={onNext} disabled={busy}>
            <SkipForwardIcon />
            {turn.answer === null ? "Skip" : "Next"}
          </Button>
        )}
        {changed && (
          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={() => onSubmit("save")}
            disabled={!canSave}
          >
            {pending === "saving" ? "Saving…" : "Save without feedback"}
          </Button>
        )}
        {done && (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            onClick={() => onSubmit("feedback")}
            disabled={busy}
          >
            <RefreshCwIcon />
            Get new feedback
          </Button>
        )}
        {done ? (
          <Button type="submit" size="sm">
            {isLast ? "Finish" : "Next question"}
            <ArrowRightIcon />
          </Button>
        ) : (
          <Button type="submit" size="sm" disabled={!canSave}>
            <SparklesIcon />
            {pending === "evaluating"
              ? "Getting feedback…"
              : changed
                ? "Save & get feedback"
                : "Get feedback"}
          </Button>
        )}
      </div>
      {changed && turn.evaluation !== null && (
        <p className="text-xs text-muted-foreground">
          Saving a changed answer clears its current feedback.
        </p>
      )}
    </form>
  );
}
