"use client";

import { PencilIcon } from "lucide-react";

import { WeaknessBadge } from "@/components/interview/answer-feedback";
import { KIND_LABEL } from "@/components/interview/question-card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import type { Interview } from "@/lib/api/queries";

/** Every question with the saved answer (or "Skipped") and its score and weaknesses once
 * evaluated; any question can be reopened. */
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
          {interview.evaluated_count === 0
            ? "Your answers are saved. Open a question and choose “Get feedback” to have it scored."
            : `${interview.evaluated_count} of ${interview.answered_count} answers scored, average ${interview.average_score?.toFixed(1)}/5. Open a question for its full feedback.`}
        </p>
      </div>
      <ol className="flex flex-col gap-3">
        {interview.turns.map((turn, i) => (
          <li key={turn.id} className="flex flex-col gap-2 rounded-lg border p-4">
            <div className="flex items-center gap-2 text-xs text-muted-foreground">
              <span>Question {i + 1}</span>
              <Badge variant="outline">{KIND_LABEL[turn.kind]}</Badge>
              {turn.evaluation && (
                <span className="font-medium text-foreground tabular-nums">
                  {turn.evaluation.overall.toFixed(1)}/5
                </span>
              )}
              <Button
                variant="ghost"
                size="sm"
                className="ml-auto"
                onClick={() => onOpen(i)}
                aria-label={`Edit the answer to question ${i + 1}`}
              >
                <PencilIcon />
                {turn.answer === null ? "Answer" : turn.evaluation ? "Open" : "Edit"}
              </Button>
            </div>
            <p className="font-medium">{turn.question}</p>
            {turn.answer === null ? (
              <p className="text-sm text-muted-foreground italic">Skipped</p>
            ) : (
              <p className="text-sm whitespace-pre-wrap">{turn.answer}</p>
            )}
            {turn.evaluation && turn.evaluation.weakness_tags.length > 0 && (
              <ul aria-label="Weaknesses" className="flex flex-wrap gap-1.5">
                {turn.evaluation.weakness_tags.map((tag) => (
                  <li key={tag}>
                    <WeaknessBadge tag={tag} />
                  </li>
                ))}
              </ul>
            )}
          </li>
        ))}
      </ol>
    </div>
  );
}
