"use client";

import { PencilIcon } from "lucide-react";

import { KIND_LABEL } from "@/components/interview/question-card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import type { Interview } from "@/lib/api/queries";

/** Every question with the saved answer (or "Skipped"); any question can be reopened. */
export function SessionSummary({
  interview,
  onOpen,
}: {
  interview: Interview;
  onOpen: (index: number) => void;
}) {
  const skipped = interview.question_count - interview.answered_count;

  return (
    <div className="flex flex-col gap-4">
      <div className="rounded-lg border bg-muted/40 px-4 py-3 text-sm">
        <p className="font-medium">
          {skipped === 0
            ? "All questions answered."
            : `${interview.answered_count} of ${interview.question_count} answered; ${skipped} skipped.`}
        </p>
        <p className="text-muted-foreground">
          Your answers are saved. Scored feedback on each answer is coming next; until then,
          compare each answer with its &ldquo;what a strong answer covers&rdquo; points.
        </p>
      </div>
      <ol className="flex flex-col gap-3">
        {interview.turns.map((turn, i) => (
          <li key={turn.id} className="flex flex-col gap-2 rounded-lg border p-4">
            <div className="flex items-center gap-2 text-xs text-muted-foreground">
              <span>Question {i + 1}</span>
              <Badge variant="outline">{KIND_LABEL[turn.kind]}</Badge>
              <Button
                variant="ghost"
                size="sm"
                className="ml-auto"
                onClick={() => onOpen(i)}
                aria-label={`Edit the answer to question ${i + 1}`}
              >
                <PencilIcon />
                {turn.answer === null ? "Answer" : "Edit"}
              </Button>
            </div>
            <p className="font-medium">{turn.question}</p>
            {turn.answer === null ? (
              <p className="text-sm text-muted-foreground italic">Skipped</p>
            ) : (
              <p className="text-sm whitespace-pre-wrap">{turn.answer}</p>
            )}
          </li>
        ))}
      </ol>
    </div>
  );
}
