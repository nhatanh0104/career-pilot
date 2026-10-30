"use client";

import { TriangleAlertIcon } from "lucide-react";

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import {
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import type { Schemas } from "@/lib/api/client";
import type { FitAnalysis } from "@/lib/api/queries";
import { formatDateTime } from "@/lib/format";

type Run = Schemas["FitAnalysisSummary"];

export function ScoreCard({
  analysis,
  runs,
  onSelectRun,
}: {
  analysis: FitAnalysis;
  runs: Run[];
  onSelectRun: (id: number) => void;
}) {
  const { matches } = analysis;
  const count = (level: string) => matches.filter((m) => m.level === level).length;
  const musts = matches.filter((m) => m.priority === "must");
  const mustsCovered = musts.filter((m) => m.level !== "none").length;
  const runItems = runs.map((run) => ({
    value: String(run.id),
    label: `${formatDateTime(run.created_at)} · ${run.overall_score}`,
  }));

  return (
    <Card>
      <CardHeader>
        <CardTitle>Overall fit</CardTitle>
        <CardDescription>
          Analyzed {formatDateTime(analysis.created_at)} · {analysis.model} ·{" "}
          {analysis.prompt_version}
        </CardDescription>
        {runs.length > 1 && (
          <CardAction>
            <Select
              items={runItems}
              value={String(analysis.id)}
              onValueChange={(value) => value && onSelectRun(Number(value))}
            >
              <SelectTrigger size="sm" aria-label="Analysis run">
                <SelectValue />
              </SelectTrigger>
              <SelectContent alignItemWithTrigger={false}>
                {runItems.map(({ value, label }) => (
                  <SelectItem key={value} value={value}>
                    {label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </CardAction>
        )}
      </CardHeader>
      <CardContent className="flex flex-col gap-4">
        <div className="flex flex-wrap items-end gap-x-10 gap-y-4">
          <div className="flex items-baseline gap-1">
            <span className="text-5xl font-semibold tabular-nums">{analysis.overall_score}</span>
            <span className="text-muted-foreground">/ 100</span>
          </div>
          <dl className="grid grid-cols-2 gap-x-6 gap-y-1 text-sm sm:grid-cols-4">
            <Stat label="Strong" value={count("strong")} />
            <Stat label="Partial" value={count("partial")} />
            <Stat label="No match" value={count("none")} />
            <Stat label="Must-haves with evidence" value={`${mustsCovered}/${musts.length}`} />
          </dl>
        </div>
        <div className="h-2 overflow-hidden rounded-full bg-muted">
          <div
            className="h-full rounded-full bg-primary transition-[width]"
            style={{ width: `${analysis.overall_score}%` }}
          />
        </div>
        <p className="text-xs text-muted-foreground">
          Computed from the levels below, not by the model: strong = 1, partial = ½, no match =
          0, with must-haves weighted twice as much as nice-to-haves.
          {runs.length > 1 &&
            " Runs on the same documents can differ on borderline requirements (strong vs partial) and in which chunks they cite, so a few points between runs isn't a real change."}
        </p>
        {analysis.degraded && (
          <Alert>
            <TriangleAlertIcon />
            <AlertTitle>Keyword-only retrieval</AlertTitle>
            <AlertDescription>
              The requirements couldn&apos;t be embedded when this ran, so evidence was found by
              keyword search alone and paraphrased experience may have been missed. Re-analyze
              once embeddings work again.
            </AlertDescription>
          </Alert>
        )}
      </CardContent>
    </Card>
  );
}

function Stat({ label, value }: { label: string; value: number | string }) {
  return (
    <div className="flex flex-col">
      <dt className="text-muted-foreground">{label}</dt>
      <dd className="font-medium tabular-nums">{value}</dd>
    </div>
  );
}
