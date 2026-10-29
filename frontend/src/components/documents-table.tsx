"use client";

import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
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
import { useDocuments } from "@/lib/api/queries";
import { formatDateTime } from "@/lib/format";

export function DocumentsTable() {
  const { data, error, isPending } = useDocuments();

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
        </TableRow>
      </TableHeader>
      <TableBody>
        {data.map((doc) => {
          const pending = doc.embedded_count < doc.chunk_count;
          return (
            <TableRow key={doc.id}>
              <TableCell className="font-medium">{doc.filename}</TableCell>
              <TableCell>
                <Badge variant="secondary">{doc.kind === "resume" ? "Résumé" : "Notes"}</Badge>
              </TableCell>
              <TableCell className="text-right tabular-nums">{doc.chunk_count}</TableCell>
              <TableCell>
                <Badge
                  variant="outline"
                  className={
                    pending
                      ? "border-amber-500/50 bg-amber-500/10 text-amber-700 dark:text-amber-400"
                      : undefined
                  }
                  title={pending ? "Run `make embed` to embed the rest" : undefined}
                >
                  {doc.embedded_count}/{doc.chunk_count}
                </Badge>
              </TableCell>
              <TableCell className="text-muted-foreground">{formatDateTime(doc.created_at)}</TableCell>
            </TableRow>
          );
        })}
      </TableBody>
    </Table>
  );
}
