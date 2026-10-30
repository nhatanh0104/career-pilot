import { PriorityBadge } from "@/components/job-badges";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import type { FitAnalysis } from "@/lib/api/queries";

export function GapsPanel({ analysis }: { analysis: FitAnalysis }) {
  const byId = new Map(analysis.matches.map((m) => [m.requirement_id, m]));
  // `gaps` is already ordered must-haves first.
  const gaps = analysis.gaps.flatMap((id) => byId.get(id) ?? []);

  return (
    <Card>
      <CardHeader>
        <CardTitle>Gaps</CardTitle>
        <CardDescription>
          {gaps.length === 0
            ? "None: every requirement has cited evidence in your documents."
            : `${gaps.length} requirement${gaps.length === 1 ? "" : "s"} with no cited evidence in your documents, must-haves first.`}
        </CardDescription>
      </CardHeader>
      {gaps.length > 0 && (
        <CardContent>
          <ul className="flex flex-col divide-y">
            {gaps.map((m) => (
              <li key={m.requirement_id} className="flex items-start gap-3 py-2.5">
                <PriorityBadge priority={m.priority} />
                <div className="flex flex-1 flex-col gap-0.5">
                  <span className="text-sm">{m.text}</span>
                  <span className="text-xs text-muted-foreground">{m.rationale}</span>
                </div>
              </li>
            ))}
          </ul>
        </CardContent>
      )}
    </Card>
  );
}
