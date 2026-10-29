import type { Metadata } from "next";

import { JobForm } from "@/components/job-form";

export const metadata: Metadata = { title: "New job · CareerPilot" };

export default function NewJobPage() {
  return (
    <div className="flex flex-col gap-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">New job</h1>
        <p className="text-sm text-muted-foreground">
          The requirements are extracted from the description when you save.
        </p>
      </div>
      <JobForm />
    </div>
  );
}
