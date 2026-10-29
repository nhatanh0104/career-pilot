import type { Metadata } from "next";
import Link from "next/link";

import { JobsTable } from "@/components/jobs-table";
import { buttonVariants } from "@/components/ui/button";

export const metadata: Metadata = { title: "Jobs · CareerPilot" };

export default function JobsPage() {
  return (
    <div className="flex flex-col gap-6">
      <div className="flex items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Jobs</h1>
          <p className="text-sm text-muted-foreground">Job descriptions you&apos;re tracking.</p>
        </div>
        <Link href="/jobs/new" className={buttonVariants()}>
          New job
        </Link>
      </div>
      <JobsTable />
    </div>
  );
}
