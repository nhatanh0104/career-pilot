"use client";

import { ArrowLeftIcon, SkipForwardIcon } from "lucide-react";

import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { errorText } from "@/lib/api/client";
import type { InterviewTurn } from "@/lib/api/queries";
import { cn } from "@/lib/utils";

// Backend MAX_ANSWER_CHARS.
export const MAX_ANSWER_CHARS = 6000;

/** The answer box for one turn. The draft lives in the parent so switching questions (or
 * leaving the page) keeps it. Saving an unchanged, already saved answer just moves on. */
export function AnswerForm({
  turn,
  draft,
  onDraftChange,
  onSave,
  onSkip,
  onPrevious,
  isLast,
  pending,
  error,
}: {
  turn: InterviewTurn;
  draft: string;
  onDraftChange: (value: string) => void;
  onSave: () => void;
  onSkip: () => void;
  onPrevious?: () => void;
  isLast: boolean;
  pending: boolean;
  error: Error | null;
}) {
  const trimmed = draft.trim();
  const tooLong = draft.length > MAX_ANSWER_CHARS;
  const unchanged = turn.answer !== null && trimmed === turn.answer;
  const id = `answer-${turn.id}`;

  return (
    <form
      className="flex flex-col gap-3"
      onSubmit={(e) => {
        e.preventDefault();
        if (trimmed && !tooLong) onSave();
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
          // Ctrl/Cmd+Enter saves, like most chat and review tools.
          if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
            e.preventDefault();
            e.currentTarget.form?.requestSubmit();
          }
        }}
        rows={10}
        placeholder="Answer as you would out loud: the situation, what you did, and the result."
        aria-invalid={tooLong || undefined}
        disabled={pending}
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
          <Button type="button" variant="ghost" size="sm" onClick={onPrevious} disabled={pending}>
            <ArrowLeftIcon />
            Previous
          </Button>
        )}
        <span className="ml-auto hidden text-xs text-muted-foreground sm:inline">
          Ctrl+Enter to save
        </span>
        <Button type="button" variant="outline" size="sm" onClick={onSkip} disabled={pending}>
          <SkipForwardIcon />
          {turn.answer === null ? "Skip" : "Next"}
        </Button>
        <Button type="submit" size="sm" disabled={pending || !trimmed || tooLong}>
          {pending
            ? "Saving…"
            : unchanged
              ? isLast
                ? "Finish"
                : "Next"
              : isLast
                ? "Save & finish"
                : "Save & next"}
        </Button>
      </div>
    </form>
  );
}
