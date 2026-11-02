"use client";

import { ChevronRightIcon, FileTextIcon } from "lucide-react";
import { useState } from "react";

import { flagLabel } from "@/components/fit/flags";
import { LevelBadge, PriorityBadge } from "@/components/job-badges";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import type { Schemas } from "@/lib/api/client";
import type { FitAnalysis, RequirementMatch } from "@/lib/api/queries";
import { cn } from "@/lib/utils";

type Evidence = Schemas["EvidenceOut"];

const KIND_LABEL: Record<Evidence["kind"], string> = { resume: "Résumé", notes: "Notes" };
// Longer chunks start clamped; about six lines of text at this width.
const CLAMP_CHARS = 450;

export function MatchTable({ analysis }: { analysis: FitAnalysis }) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>Requirements</CardTitle>
        <CardDescription>
          In posting order. Open a requirement to see the evidence it cites.
        </CardDescription>
      </CardHeader>
      <CardContent>
        <ol className="flex flex-col divide-y">
          {analysis.matches.map((m) => (
            <MatchRow key={m.requirement_id} match={m} />
          ))}
        </ol>
      </CardContent>
    </Card>
  );
}

function MatchRow({ match }: { match: RequirementMatch }) {
  const n = match.evidence.length;
  return (
    <li>
      <details className="group py-2.5">
        <summary className="flex list-none items-start gap-3 [&::-webkit-details-marker]:hidden">
          <ChevronRightIcon className="mt-0.5 size-4 shrink-0 text-muted-foreground transition-transform group-open:rotate-90" />
          <div className="flex min-w-0 flex-1 flex-col gap-0.5">
            <span className="text-sm">{match.text}</span>
            <span className="line-clamp-1 text-xs text-muted-foreground group-open:line-clamp-none">
              {match.rationale}
            </span>
          </div>
          <div className="flex shrink-0 items-center gap-2">
            <PriorityBadge priority={match.priority} />
            <LevelBadge level={match.level} />
            <span className="hidden w-20 text-right text-xs tabular-nums text-muted-foreground sm:inline">
              {n === 0 ? "no evidence" : `${n} source${n === 1 ? "" : "s"}`}
            </span>
          </div>
        </summary>
        <div className="mt-3 flex flex-col gap-3 pl-7">
          {match.flags.length > 0 && (
            <div className="flex flex-wrap gap-1.5">
              {match.flags.map((flag) => (
                <Badge key={flag} variant="outline" className="text-muted-foreground" title={flag}>
                  {flagLabel(flag)}
                </Badge>
              ))}
            </div>
          )}
          {n === 0 ? (
            <p className="text-sm text-muted-foreground">
              No evidence cited. Add it to your résumé or notes if you have this experience.
            </p>
          ) : (
            <ul className="flex flex-col gap-2">
              {match.evidence.map((e) => (
                <EvidenceItem key={e.chunk_id} evidence={e} />
              ))}
            </ul>
          )}
        </div>
      </details>
    </li>
  );
}

export function EvidenceItem({ evidence }: { evidence: Evidence }) {
  const [expanded, setExpanded] = useState(false);
  const long = evidence.text.length > CLAMP_CHARS;

  return (
    <li className="rounded-md border bg-muted/30 p-3">
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted-foreground">
        <Badge variant="outline" className="font-mono">
          C{evidence.chunk_id}
        </Badge>
        <FileTextIcon className="size-3.5" />
        <span>
          {evidence.filename} · {KIND_LABEL[evidence.kind]}
          {evidence.section && ` · ${evidence.section}`}
        </span>
      </div>
      <p
        className={cn("mt-2 whitespace-pre-wrap text-sm", long && !expanded && "line-clamp-6")}
      >
        {evidence.text}
      </p>
      {long && (
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          className="mt-1 text-xs text-muted-foreground underline-offset-3 hover:text-foreground hover:underline"
        >
          {expanded ? "Show less" : "Show more"}
        </button>
      )}
    </li>
  );
}
