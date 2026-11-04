"use client";

import { SearchIcon, ListChecksIcon, HistoryIcon, TriangleAlertIcon } from "lucide-react";

import { EvidenceItem } from "@/components/fit/match-table";
import { flagLabel } from "@/components/fit/flags";
import { Badge } from "@/components/ui/badge";
import type { TurnEvaluation, WeaknessTag } from "@/lib/api/queries";
import { cn } from "@/lib/utils";
import { SCORE_DIMENSIONS, WEAKNESS } from "@/lib/weakness";

/** The coach's evaluation of one answer: scores, weakness tags, feedback, a better outline,
 * the experience the answer could have used, and the lookups the coach made. */
export function AnswerFeedback({
  evaluation,
  stale,
}: {
  evaluation: TurnEvaluation;
  // The draft differs from the evaluated answer.
  stale?: boolean;
}) {
  const flags = evaluation.flags.filter((f) => f !== "source_removed");
  const removed = evaluation.flags.includes("source_removed");

  return (
    <section
      aria-label="Feedback"
      className={cn("flex flex-col gap-5 rounded-lg border p-5", stale && "opacity-60")}
    >
      <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <h2 className="text-lg font-semibold">Feedback</h2>
        <span className="text-2xl font-semibold tabular-nums">
          {evaluation.overall.toFixed(1)}
          <span className="text-sm font-normal text-muted-foreground"> / 5</span>
        </span>
        {stale && (
          <span className="text-sm text-muted-foreground">
            For your saved answer; saving the changed one replaces it.
          </span>
        )}
      </div>

      <dl className="grid gap-2 sm:grid-cols-2">
        {SCORE_DIMENSIONS.map(({ key, label }) => (
          <ScoreBar key={key} label={label} value={evaluation.scores[key]} />
        ))}
      </dl>

      {evaluation.weakness_tags.length > 0 && (
        <ul aria-label="Weaknesses" className="flex flex-wrap gap-1.5">
          {evaluation.weakness_tags.map((tag) => (
            <li key={tag}>
              <WeaknessBadge tag={tag} />
            </li>
          ))}
        </ul>
      )}

      <p className="text-sm whitespace-pre-wrap">{evaluation.feedback}</p>

      <div className="flex flex-col gap-2">
        <h3 className="text-sm font-medium">A stronger answer could cover</h3>
        <ol className="list-decimal space-y-1 pl-5 text-sm">
          {evaluation.improved_answer_outline.map((point, i) => (
            <li key={i}>{point}</li>
          ))}
        </ol>
      </div>

      {(evaluation.evidence.length > 0 || removed) && (
        <details className="group">
          <summary className="text-sm font-medium">
            Experience you could use ({evaluation.evidence.length})
          </summary>
          {removed && (
            <p className="mt-2 text-xs text-muted-foreground">
              Some of it was in a document you have since deleted.
            </p>
          )}
          <ul className="mt-2 flex flex-col gap-2">
            {evaluation.evidence.map((e) => (
              <EvidenceItem key={e.chunk_id} evidence={e} />
            ))}
          </ul>
        </details>
      )}

      <details>
        <summary className="text-sm text-muted-foreground">
          How the coach checked ({evaluation.steps.length}{" "}
          {evaluation.steps.length === 1 ? "lookup" : "lookups"})
        </summary>
        {evaluation.steps.length === 0 ? (
          <p className="mt-2 text-sm text-muted-foreground">
            It answered from the question and its cited experience without looking anything
            else up.
          </p>
        ) : (
          <ol className="mt-2 flex flex-col gap-1.5 text-sm">
            {evaluation.steps.map((step, i) => (
              <li key={i} className="flex items-start gap-2">
                <StepIcon tool={step.tool} />
                <span className={cn(!step.ok && "text-muted-foreground line-through")}>
                  {stepText(step.tool, step.detail)}
                </span>
                {!step.ok && <span className="text-xs text-muted-foreground">failed</span>}
              </li>
            ))}
          </ol>
        )}
        {flags.length > 0 && (
          <ul className="mt-2 flex flex-col gap-1 text-xs text-muted-foreground">
            {flags.map((f) => (
              <li key={f}>{flagLabel(f)}</li>
            ))}
          </ul>
        )}
        <p className="mt-2 text-xs text-muted-foreground">
          {evaluation.model} · {evaluation.prompt_version}
        </p>
      </details>
    </section>
  );
}

export function ScoreBar({ label, value }: { label: string; value: number }) {
  return (
    <div className="flex flex-col gap-1">
      <div className="flex justify-between text-sm">
        <dt>{label}</dt>
        <dd className="tabular-nums text-muted-foreground">{value}/5</dd>
      </div>
      <div
        className="h-1.5 rounded-full bg-muted"
        role="meter"
        aria-label={label}
        aria-valuemin={1}
        aria-valuemax={5}
        aria-valuenow={value}
      >
        <div
          className={cn(
            "h-full rounded-full",
            value >= 4 ? "bg-emerald-600" : value >= 3 ? "bg-amber-500" : "bg-destructive",
          )}
          style={{ width: `${(value / 5) * 100}%` }}
        />
      </div>
    </div>
  );
}

export function WeaknessBadge({ tag }: { tag: WeaknessTag }) {
  const info = WEAKNESS[tag];
  return (
    <Badge variant="secondary" title={info.definition}>
      {info.label}
    </Badge>
  );
}

function StepIcon({ tool }: { tool: string }) {
  const className = "mt-0.5 size-4 shrink-0 text-muted-foreground";
  switch (tool) {
    case "search_experience":
      return <SearchIcon className={className} />;
    case "get_requirement":
      return <ListChecksIcon className={className} />;
    case "get_weakness_history":
      return <HistoryIcon className={className} />;
    default:
      return <TriangleAlertIcon className={className} />;
  }
}

function stepText(tool: string, detail: string): string {
  switch (tool) {
    case "search_experience":
      return `Searched your documents for “${detail}”`;
    case "get_requirement":
      return `Looked up requirement ${detail} and its fit assessment`;
    case "get_weakness_history":
      return `Read the weaknesses of your ${detail}`;
    case "submit_result":
      return "First result rejected by the schema check, then corrected";
    default:
      return `${tool} ${detail}`;
  }
}
