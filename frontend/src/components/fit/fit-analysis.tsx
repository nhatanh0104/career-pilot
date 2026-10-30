"use client";

import { useQueryClient } from "@tanstack/react-query";
import { RefreshCwIcon, SparklesIcon } from "lucide-react";
import Link from "next/link";
import { useLayoutEffect, useState } from "react";
import { toast } from "sonner";

import { AnalysisProgress } from "@/components/fit/analysis-progress";
import { GapsPanel } from "@/components/fit/gaps-panel";
import { MatchTable } from "@/components/fit/match-table";
import { ScoreCard } from "@/components/fit/score-card";
import { RequirementsCard } from "@/components/requirements-card";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { ApiError, errorText, type Schemas } from "@/lib/api/client";
import {
  analyzeMutationKey,
  useAnalyses,
  useAnalysis,
  useAnalyzeJob,
} from "@/lib/api/queries";
import { cn } from "@/lib/utils";

export function FitAnalysisSection({ job }: { job: Schemas["JobOut"] }) {
  const queryClient = useQueryClient();
  const runs = useAnalyses(job.id);
  const analyze = useAnalyzeJob(job.id);
  const { reset } = analyze;
  // undefined = the newest run.
  const [selectedId, setSelectedId] = useState<number>();
  const currentId = selectedId ?? runs.data?.[0]?.id;
  const current = useAnalysis(job.id, currentId);

  // Leaving the page hides it instead of unmounting it: clear a finished run's error and the
  // run picked from the history, but keep a run that is still in flight so its progress is
  // there on return (and a second click doesn't start a duplicate).
  useLayoutEffect(
    () => () => {
      if (queryClient.isMutating({ mutationKey: analyzeMutationKey(job.id) }) === 0) {
        reset();
        setSelectedId(undefined);
      }
    },
    [queryClient, job.id, reset],
  );

  function runAnalysis() {
    analyze.mutate(undefined, {
      onSuccess: (analysis) => {
        setSelectedId(analysis.id);
        toast.success(`Analysis done: overall fit ${analysis.overall_score}/100.`);
      },
    });
  }

  const hasRuns = (runs.data?.length ?? 0) > 0;

  let body;
  if (runs.isPending) {
    body = <Skeleton className="h-48 w-full" />;
  } else if (runs.error) {
    body = (
      <>
        <ErrorAlert error={runs.error} />
        <RequirementsCard requirements={job.requirements} />
      </>
    );
  } else if (!hasRuns) {
    body = (
      <>
        {!analyze.isPending && (
          <p className="rounded-lg border border-dashed p-6 text-center text-sm text-muted-foreground">
            No analysis yet. Run one to match these requirements against your documents, with a
            citation for every match.
          </p>
        )}
        <RequirementsCard requirements={job.requirements} />
      </>
    );
  } else if (current.isPending) {
    body = <Skeleton className="h-48 w-full" />;
  } else if (current.error) {
    body = <ErrorAlert error={current.error} />;
  } else {
    body = (
      <div
        className={cn(
          "flex flex-col gap-6 transition-opacity",
          analyze.isPending && "pointer-events-none opacity-50",
        )}
        aria-busy={analyze.isPending}
      >
        <ScoreCard analysis={current.data} runs={runs.data} onSelectRun={setSelectedId} />
        <GapsPanel analysis={current.data} />
        {/* Keyed by run so switching runs closes the rows opened for the previous one. */}
        <MatchTable key={current.data.id} analysis={current.data} />
      </div>
    );
  }

  return (
    <section className="flex flex-col gap-4">
      <div className="flex items-center gap-3">
        <h2 className="text-lg font-semibold tracking-tight">Fit analysis</h2>
        <Button
          className="ml-auto"
          size="sm"
          onClick={runAnalysis}
          disabled={analyze.isPending || runs.isPending}
          variant={hasRuns ? "outline" : "default"}
        >
          {hasRuns ? <RefreshCwIcon /> : <SparklesIcon />}
          {analyze.isPending ? "Analyzing…" : hasRuns ? "Re-analyze" : "Analyze fit"}
        </Button>
      </div>
      {analyze.isPending && (
        <AnalysisProgress
          startedAt={analyze.submittedAt}
          requirementCount={job.requirements.length}
        />
      )}
      {analyze.error && <AnalyzeError error={analyze.error} />}
      {body}
    </section>
  );
}

function AnalyzeError({ error }: { error: Error }) {
  const noProfile = error instanceof ApiError && error.status === 409;
  return (
    <Alert variant="destructive">
      <AlertTitle>The analysis didn&apos;t run</AlertTitle>
      <AlertDescription>
        {errorText(error)}{" "}
        {noProfile ? (
          <Link href="/documents">Go to Documents</Link>
        ) : (
          "Nothing was saved, so it's safe to try again."
        )}
      </AlertDescription>
    </Alert>
  );
}

function ErrorAlert({ error }: { error: Error }) {
  return (
    <Alert variant="destructive">
      <AlertDescription>{errorText(error)}</AlertDescription>
    </Alert>
  );
}
