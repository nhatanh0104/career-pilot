"use client";

import { useRef, useState, type FormEvent } from "react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { errorText, type Schemas } from "@/lib/api/client";
import { useUploadDocument, type DocumentKind } from "@/lib/api/queries";
import { MAX_UPLOAD_BYTES, UPLOAD_EXTENSIONS } from "@/lib/format";

const KINDS: { value: DocumentKind; label: string }[] = [
  { value: "resume", label: "Résumé" },
  { value: "notes", label: "Notes" },
];

/** Mirrors the server's checks so obvious mistakes fail fast; the server still decides. */
function checkFile(file: File): string | null {
  const name = file.name.toLowerCase();
  if (!UPLOAD_EXTENSIONS.some((ext) => name.endsWith(ext))) {
    return `Unsupported file type. Upload ${UPLOAD_EXTENSIONS.join(", ")}.`;
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    return `File is larger than ${MAX_UPLOAD_BYTES / (1024 * 1024)} MB.`;
  }
  return null;
}

function reportResult({ document, created, embedded, replaced_document_id }: Schemas["UploadResult"]) {
  if (!created) {
    toast.info(`${document.filename} is already uploaded; nothing changed.`);
    return;
  }
  const chunks = `${document.chunk_count} chunk${document.chunk_count === 1 ? "" : "s"}`;
  toast.success(
    replaced_document_id !== null && replaced_document_id !== undefined
      ? `Replaced the previous version of ${document.filename} (${chunks}).`
      : `Uploaded ${document.filename} (${chunks}).`,
  );
  if (!embedded) {
    toast.warning(
      "Stored, but embedding failed: this file is keyword-search only for now. Use Retry in the list below.",
    );
  }
}

export function UploadForm() {
  const upload = useUploadDocument();
  const [kind, setKind] = useState<DocumentKind>("resume");
  const [file, setFile] = useState<File | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!file) return;
    const problem = checkFile(file);
    if (problem) {
      toast.error(problem);
      return;
    }
    upload.mutate(
      { file, kind },
      {
        onSuccess: (result) => {
          reportResult(result);
          setFile(null);
          if (inputRef.current) inputRef.current.value = "";
        },
        onError: (error) => toast.error(errorText(error)),
      },
    );
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle>Upload a document</CardTitle>
        <CardDescription>
          PDF, DOCX or Markdown, up to {MAX_UPLOAD_BYTES / (1024 * 1024)} MB. Uploading a file
          with the same name again replaces the old version.
        </CardDescription>
      </CardHeader>
      <CardContent>
        <form onSubmit={onSubmit} className="flex flex-col gap-4 sm:flex-row sm:items-end">
          <div className="flex flex-col gap-2">
            <Label>Kind</Label>
            <Select
              items={KINDS}
              value={kind}
              onValueChange={(value) => value && setKind(value as DocumentKind)}
            >
              <SelectTrigger className="w-36">
                <SelectValue />
              </SelectTrigger>
              {/* Always open below the trigger; the default lines the selected item up with
                  the trigger, so the list jumped up or down depending on the current kind. */}
              <SelectContent alignItemWithTrigger={false}>
                {KINDS.map(({ value, label }) => (
                  <SelectItem key={value} value={value}>
                    {label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
          <div className="flex flex-1 flex-col gap-2">
            <Label htmlFor="file">File</Label>
            <Input
              ref={inputRef}
              id="file"
              type="file"
              accept={UPLOAD_EXTENSIONS.join(",")}
              // Style the browser's "Browse…" button as a secondary button so it doesn't read
              // as part of the file-name text.
              className="pl-1 text-muted-foreground file:mr-3 file:rounded-md file:border file:border-border file:bg-secondary file:px-2.5 file:text-secondary-foreground file:transition-colors file:hover:bg-[color-mix(in_oklch,var(--secondary),var(--foreground)_8%)]"
              onChange={(event) => setFile(event.target.files?.[0] ?? null)}
            />
          </div>
          <Button type="submit" disabled={!file || upload.isPending}>
            {upload.isPending ? "Uploading…" : "Upload"}
          </Button>
        </form>
      </CardContent>
    </Card>
  );
}
