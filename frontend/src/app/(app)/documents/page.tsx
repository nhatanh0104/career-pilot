import type { Metadata } from "next";

import { DocumentsTable } from "@/components/documents-table";
import { UploadForm } from "@/components/upload-form";

export const metadata: Metadata = { title: "Documents · CareerPilot" };

export default function DocumentsPage() {
  return (
    <div className="flex flex-col gap-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Documents</h1>
        <p className="text-sm text-muted-foreground">
          Your résumé and notes: the evidence every fit analysis cites.
        </p>
      </div>
      <UploadForm />
      <DocumentsTable />
    </div>
  );
}
