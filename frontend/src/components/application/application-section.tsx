"use client";

import { useQueryClient } from "@tanstack/react-query";
import { CopyIcon, RefreshCwIcon, SparklesIcon, Trash2Icon } from "lucide-react";
import Link from "next/link";
import { useLayoutEffect, useState } from "react";
import { toast } from "sonner";

import { ConfirmDelete } from "@/components/confirm-delete";
import { CoverLetter, coverLetterText } from "@/components/application/cover-letter";
import {
  ResumeSuggestions,
  resumeSuggestionsText,
} from "@/components/application/resume-suggestions";
import { VerdictSummary } from "@/components/application/verdicts";
import { StagedProgress, type Stage } from "@/components/fit/analysis-progress";
import { ErrorAlert } from "@/components/error-alert";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { ApiError, errorText, type Schemas } from "@/lib/api/client";
import {
  generateMutationKey,
  useDeleteGeneratedDoc,
  useGenerateDocument,
  useGeneratedDoc,
  useGeneratedDocs,
  type GeneratedDoc,
  type GeneratedKind,
} from "@/lib/api/queries";
import { formatDateTime } from "@/lib/format";
import { cn } from "@/lib/utils";

const KINDS: { kind: GeneratedKind; label: string; noun: string; empty: string }[] = [
  {
    kind: "cover_letter",
    label: "Cover letter",
    noun: "cover letter",
    empty:
      "No cover letter yet. Generate one from your documents: every sentence about you cites the excerpt it comes from, and a second check flags the ones your documents don't back.",
  },
  {
    kind: "resume_suggestions",
    label: "Résumé suggestions",
    noun: "suggestions",
    empty:
      "No suggestions yet. Generate bullet points that present your existing experience in this job's terms, each tied to the excerpt it rewrites and checked against it.",
  },
];

// Two synchronous LLM calls (write, then verify); about 5–8 s each way in the eval.
const STAGES: Stage[] = [
  { from: 0, label: "Finding your evidence for each requirement…" },
  { from: 2, label: "Writing from your evidence…" },
  { from: 7, label: "Checking every claim against the excerpts it cites…" },
  { from: 25, label: "Still working. This can take up to a minute…" },
];

export function ApplicationSection({ job }: { job: Schemas["JobOut"] }) {
  const [kind, setKind] = useState<GeneratedKind>("cover_letter");

  return (
    <section className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center gap-3">
        <h2 className="text-lg font-semibold tracking-tight">Application</h2>
        <div role="tablist" aria-label="Document type" className="flex rounded-lg border p-0.5">
          {KINDS.map((k) => (
            <button
              key={k.kind}
              type="button"
              role="tab"
              aria-selected={kind === k.kind}
              onClick={() => setKind(k.kind)}
              className={cn(
                "rounded-md px-3 py-1 text-sm transition-colors",
                kind === k.kind
                  ? "bg-muted font-medium"
                  : "text-muted-foreground hover:text-foreground",
              )}
            >
              {k.label}
            </button>
          ))}
        </div>
      </div>
      {/* Both stay mounted, so switching tabs doesn't lose a generation in flight. */}
      {KINDS.map((k) => (
        <div key={k.kind} role="tabpanel" hidden={kind !== k.kind}>
          <GeneratedPanel job={job} {...k} />
        </div>
      ))}
    </section>
  );
}

function GeneratedPanel({
  job,
  kind,
  noun,
  empty,
}: {
  job: Schemas["JobOut"];
  kind: GeneratedKind;
  noun: string;
  empty: string;
}) {
  const queryClient = useQueryClient();
  const runs = useGeneratedDocs(job.id, kind);
  const generate = useGenerateDocument(job.id, kind);
  const deleteDoc = useDeleteGeneratedDoc(job.id, kind);
  const { reset } = generate;
  // undefined = the newest run.
  const [selectedId, setSelectedId] = useState<number>();
  const currentId =
    runs.data?.find((r) => r.id === selectedId)?.id ?? runs.data?.[0]?.id;
  const current = useGeneratedDoc(job.id, currentId);

  // Leaving the page hides it instead of unmounting it: clear a finished run's error and the
  // run picked from the history, but keep a generation in flight so its progress is there on
  // return (and a second click doesn't start a duplicate).
  useLayoutEffect(
    () => () => {
      if (queryClient.isMutating({ mutationKey: generateMutationKey(job.id, kind) }) === 0) {
        reset();
        setSelectedId(undefined);
      }
    },
    [queryClient, job.id, kind, reset],
  );

  function run() {
    generate.mutate(undefined, {
      onSuccess: (doc) => {
        setSelectedId(doc.id);
        const flagged = doc.counts.unsupported;
        if (flagged > 0) {
          toast.warning(
            `Done, but ${flagged} claim${flagged === 1 ? " isn't" : "s aren't"} backed by your documents.`,
          );
        } else {
          toast.success(`Done: every claim checks out against your documents.`);
        }
      },
    });
  }

  const hasRuns = (runs.data?.length ?? 0) > 0;

  let body;
  if (runs.isPending) {
    body = <Skeleton className="h-48 w-full" />;
  } else if (runs.error) {
    body = <ErrorAlert error={runs.error} onRetry={() => void runs.refetch()} />;
  } else if (!hasRuns) {
    body = !generate.isPending && (
      <p className="rounded-lg border border-dashed p-6 text-center text-sm text-muted-foreground">
        {empty}
      </p>
    );
  } else if (current.isPending) {
    body = <Skeleton className="h-48 w-full" />;
  } else if (current.error) {
    body = <ErrorAlert error={current.error} onRetry={() => void current.refetch()} />;
  } else {
    const doc = current.data;
    const runItems = runs.data.map((r) => ({
      value: String(r.id),
      label: `${formatDateTime(r.created_at)}${r.counts.unsupported ? ` · ${r.counts.unsupported} flagged` : ""}`,
    }));
    body = (
      <div
        className={cn(
          "flex flex-col gap-4 transition-opacity",
          generate.isPending && "pointer-events-none opacity-50",
        )}
        aria-busy={generate.isPending}
      >
        <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
          <span>
            Generated {formatDateTime(doc.created_at)} · {doc.model} · {doc.prompt_version} ·
            checked by {doc.verifier_prompt_version}
          </span>
          <div className="ml-auto flex items-center gap-2">
            {runItems.length > 1 && (
              <Select
                items={runItems}
                value={String(doc.id)}
                onValueChange={(value) => value && setSelectedId(Number(value))}
              >
                <SelectTrigger size="sm" aria-label={`${noun} run`}>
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
            )}
            <CopyButton doc={doc} />
            <ConfirmDelete
              trigger={
                <Button variant="ghost" size="sm" aria-label={`Delete this ${noun}`}>
                  <Trash2Icon />
                </Button>
              }
              title={`Delete this ${noun}?`}
              description="Only this version is deleted; your documents and other versions stay."
              onConfirm={async () => {
                await deleteDoc.mutateAsync(doc.id);
                setSelectedId(undefined);
                toast.success("Deleted.");
              }}
            />
          </div>
        </div>
        {doc.degraded && (
          <p className="text-xs text-muted-foreground">
            Search ran on keywords only (the embedding service was unavailable), so some
            relevant evidence may have been missed.
          </p>
        )}
        <VerdictSummary doc={doc} />
        {/* docs/EVALUATION.md: the checker passes some partly supported claims as supported. */}
        <p className="text-xs text-muted-foreground">
          The checker misses some unsupported claims, so a &ldquo;supported&rdquo; mark isn&apos;t
          proof. Read every sentence against your experience before you send it.
        </p>
        {/* Keyed by run so switching runs clears the sentence picked in the previous one. */}
        {doc.kind === "cover_letter" ? (
          <CoverLetter key={doc.id} doc={doc} />
        ) : (
          <ResumeSuggestions key={doc.id} doc={doc} />
        )}
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-4">
      <div className="flex items-center gap-3">
        <p className="text-sm text-muted-foreground">
          Written only from your documents. Check flagged claims before using it.
        </p>
        <Button
          className="ml-auto"
          size="sm"
          onClick={run}
          disabled={generate.isPending || runs.isPending}
          variant={hasRuns ? "outline" : "default"}
        >
          {hasRuns ? <RefreshCwIcon /> : <SparklesIcon />}
          {generate.isPending ? "Generating…" : hasRuns ? "Regenerate" : `Generate ${noun}`}
        </Button>
      </div>
      {generate.isPending && (
        <StagedProgress startedAt={generate.submittedAt} stages={STAGES} />
      )}
      {generate.error && <GenerateError error={generate.error} />}
      {body}
    </div>
  );
}

/** Copies the plain text; asks first when some claims aren't backed by the documents. */
function CopyButton({ doc }: { doc: GeneratedDoc }) {
  const [open, setOpen] = useState(false);
  const flagged = doc.counts.unsupported;

  async function copy() {
    const text = doc.kind === "cover_letter" ? coverLetterText(doc) : resumeSuggestionsText(doc);
    try {
      await navigator.clipboard.writeText(text);
      toast.success("Copied to the clipboard.");
    } catch {
      toast.error("Couldn't copy. Select the text and copy it instead.");
    }
    setOpen(false);
  }

  return (
    <>
      <Button
        variant="outline"
        size="sm"
        onClick={() => (flagged > 0 ? setOpen(true) : copy())}
      >
        <CopyIcon />
        Copy
      </Button>
      <AlertDialog open={open} onOpenChange={setOpen}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Copy with unsupported claims?</AlertDialogTitle>
            <AlertDialogDescription>
              {flagged === 1 ? "1 claim isn't" : `${flagged} claims aren't`} backed by your
              documents. The copied text has no markings, so edit or remove{" "}
              {flagged === 1 ? "it" : "them"} before sending.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction onClick={copy}>Copy anyway</AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </>
  );
}

function GenerateError({ error }: { error: Error }) {
  const noProfile = error instanceof ApiError && error.status === 409;
  return (
    <Alert variant="destructive">
      <AlertTitle>Nothing was generated</AlertTitle>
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
