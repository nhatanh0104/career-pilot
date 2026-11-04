import { ScoreBar } from "@/components/interview/answer-feedback";
import type { WeaknessDashboard } from "@/lib/api/queries";
import { SCORE_DIMENSIONS } from "@/lib/weakness";

/** Mean 1–5 rubric scores over every evaluated answer, with the weakest one named. */
export function DimensionAverages({ dimensions }: { dimensions: WeaknessDashboard["dimensions"] }) {
  const scored = SCORE_DIMENSIONS.flatMap(({ key, label }) => {
    const value = dimensions[key];
    return value === null ? [] : [{ key, label, value }];
  });
  if (scored.length === 0) return null;
  const weakest = scored.reduce((low, d) => (d.value < low.value ? d : low));

  return (
    <div className="flex flex-col gap-3">
      <dl className="flex flex-col gap-3">
        {scored.map((d) => (
          <ScoreBar key={d.key} label={d.label} value={d.value} />
        ))}
      </dl>
      <p className="text-sm text-muted-foreground">
        Weakest on average: <span className="font-medium text-foreground">{weakest.label}</span>
      </p>
    </div>
  );
}
