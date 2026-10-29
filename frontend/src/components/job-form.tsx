"use client";

import { useRouter } from "next/navigation";
import { useState, type FormEvent } from "react";

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { errorText } from "@/lib/api/client";
import { useCreateJob } from "@/lib/api/queries";
import { MAX_JD_CHARS } from "@/lib/format";
import { cn } from "@/lib/utils";

function isHttpUrl(value: string): boolean {
  try {
    const url = new URL(value);
    return url.protocol === "http:" || url.protocol === "https:";
  } catch {
    return false;
  }
}

export function JobForm() {
  const router = useRouter();
  const createJob = useCreateJob();
  const [company, setCompany] = useState("");
  const [title, setTitle] = useState("");
  const [url, setUrl] = useState("");
  const [jdText, setJdText] = useState("");

  const jdLength = jdText.trim().length;
  const urlInvalid = url.trim() !== "" && !isHttpUrl(url.trim());
  const tooLong = jdLength > MAX_JD_CHARS;
  const valid = company.trim() && title.trim() && jdLength > 0 && !tooLong && !urlInvalid;
  const pending = createJob.isPending;

  function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!valid) return;
    createJob.mutate(
      {
        company: company.trim(),
        title: title.trim(),
        jd_text: jdText.trim(),
        url: url.trim() || null,
      },
      // On error the form keeps its contents: nothing was stored, so retrying is safe.
      { onSuccess: (job) => router.push(`/jobs/${job.id}`) },
    );
  }

  return (
    <form onSubmit={onSubmit} className="flex flex-col gap-5">
      <fieldset disabled={pending} className="flex flex-col gap-5">
        <div className="grid gap-5 sm:grid-cols-2">
          <div className="flex flex-col gap-2">
            <Label htmlFor="company">Company</Label>
            <Input
              id="company"
              value={company}
              onChange={(e) => setCompany(e.target.value)}
              maxLength={255}
              required
            />
          </div>
          <div className="flex flex-col gap-2">
            <Label htmlFor="title">Title</Label>
            <Input
              id="title"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              maxLength={255}
              required
            />
          </div>
        </div>
        <div className="flex flex-col gap-2">
          <Label htmlFor="url">Posting URL (optional)</Label>
          <Input
            id="url"
            type="url"
            placeholder="https://…"
            value={url}
            onChange={(e) => setUrl(e.target.value)}
            aria-invalid={urlInvalid || undefined}
          />
          {urlInvalid && <p className="text-sm text-destructive">Enter a full http(s) URL.</p>}
        </div>
        <div className="flex flex-col gap-2">
          <div className="flex items-baseline justify-between">
            <Label htmlFor="jd">Job description</Label>
            <span
              className={cn(
                "text-xs tabular-nums text-muted-foreground",
                tooLong && "font-medium text-destructive",
              )}
            >
              {jdLength.toLocaleString()} / {MAX_JD_CHARS.toLocaleString()}
            </span>
          </div>
          <Textarea
            id="jd"
            value={jdText}
            onChange={(e) => setJdText(e.target.value)}
            placeholder="Paste the full job description here."
            className="min-h-72 font-mono text-xs"
            aria-invalid={tooLong || undefined}
            required
          />
        </div>
      </fieldset>

      {createJob.error && (
        <Alert variant="destructive">
          <AlertTitle>The job wasn&apos;t saved</AlertTitle>
          <AlertDescription>{errorText(createJob.error)}</AlertDescription>
        </Alert>
      )}

      <div className="flex items-center gap-3">
        <Button type="submit" disabled={!valid || pending}>
          {pending ? "Extracting requirements…" : "Save and extract requirements"}
        </Button>
        {pending && (
          <span className="text-sm text-muted-foreground">This takes a few seconds.</span>
        )}
      </div>
    </form>
  );
}
