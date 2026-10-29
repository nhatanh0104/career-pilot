"use client";

import { RefreshCwIcon, Trash2Icon } from "lucide-react";
import { toast } from "sonner";

import { ConfirmDelete } from "@/components/confirm-delete";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { errorText } from "@/lib/api/client";
import { useDeleteDocument, useDocuments, useEmbedDocument } from "@/lib/api/queries";
import { formatDateTime } from "@/lib/format";

export function DocumentsTable() {
  const { data, error, isPending } = useDocuments();
  const deleteDocument = useDeleteDocument();
  const embedDocument = useEmbedDocument();

  if (isPending) return <Skeleton className="h-32 w-full" />;
  if (error) {
    return (
      <Alert variant="destructive">
        <AlertDescription>{errorText(error)}</AlertDescription>
      </Alert>
    );
  }
  if (data.length === 0) {
    return (
      <p className="rounded-lg border border-dashed p-8 text-center text-sm text-muted-foreground">
        No documents yet. Upload your résumé to get started.
      </p>
    );
  }

  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead>File</TableHead>
          <TableHead>Kind</TableHead>
          <TableHead className="text-right">Chunks</TableHead>
          <TableHead>Embedded</TableHead>
          <TableHead>Uploaded</TableHead>
          <TableHead className="w-0">
            <span className="sr-only">Actions</span>
          </TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {data.map((doc) => {
          const pending = doc.embedded_count < doc.chunk_count;
          const retrying = embedDocument.isPending && embedDocument.variables === doc.id;
          return (
            <TableRow key={doc.id}>
              <TableCell className="font-medium">{doc.filename}</TableCell>
              <TableCell>
                <Badge variant="secondary">{doc.kind === "resume" ? "Résumé" : "Notes"}</Badge>
              </TableCell>
              <TableCell className="text-right tabular-nums">{doc.chunk_count}</TableCell>
              <TableCell>
                <div className="flex items-center gap-1.5">
                  <Badge
                    variant="outline"
                    className={
                      pending
                        ? "border-amber-500/50 bg-amber-500/10 text-amber-700 dark:text-amber-400"
                        : undefined
                    }
                    title={
                      pending
                        ? "Some chunks have no embedding: they're found by keyword search only."
                        : undefined
                    }
                  >
                    {doc.embedded_count}/{doc.chunk_count}
                  </Badge>
                  {pending && (
                    <Button
                      variant="ghost"
                      size="xs"
                      disabled={retrying}
                      onClick={() =>
                        embedDocument.mutate(doc.id, {
                          onSuccess: (updated) =>
                            toast.success(
                              `Embedded ${updated.embedded_count}/${updated.chunk_count} chunks of ${doc.filename}.`,
                            ),
                          onError: (error) => toast.error(errorText(error)),
                        })
                      }
                    >
                      <RefreshCwIcon className={retrying ? "animate-spin" : undefined} />
                      {retrying ? "Retrying…" : "Retry"}
                    </Button>
                  )}
                </div>
              </TableCell>
              <TableCell className="text-muted-foreground">{formatDateTime(doc.created_at)}</TableCell>
              <TableCell>
                <ConfirmDelete
                  trigger={
                    <Button variant="ghost" size="icon-sm" aria-label={`Delete ${doc.filename}`}>
                      <Trash2Icon />
                    </Button>
                  }
                  title={`Delete ${doc.filename}?`}
                  description={`Its ${doc.chunk_count} chunks are removed from search. Past fit analyses keep their scores, but evidence quoted from this file will show as removed. This can't be undone.`}
                  onConfirm={async () => {
                    await deleteDocument.mutateAsync(doc.id);
                    toast.success(`Deleted ${doc.filename}.`);
                  }}
                />
              </TableCell>
            </TableRow>
          );
        })}
      </TableBody>
    </Table>
  );
}
