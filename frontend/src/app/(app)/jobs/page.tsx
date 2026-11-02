import type { Metadata } from "next";
import Link from "next/link";
import { Suspense } from "react";

import { JobsTracker } from "@/components/jobs/jobs-tracker";
import { buttonVariants } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";

export const metadata: Metadata = { title: "Jobs · CareerPilot" };

export default function JobsPage() {
  return (
    <div className="flex flex-col gap-6">
      <div className="flex items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Jobs</h1>
          <p className="text-sm text-muted-foreground">
            Track where each application stands and how well you fit it.
          </p>
        </div>
        <Link href="/jobs/new" className={buttonVariants()}>
          New job
        </Link>
      </div>
      {/* The tracker reads its view and filter from the URL (useSearchParams). */}
      <Suspense fallback={<Skeleton className="h-32 w-full" />}>
        <JobsTracker />
      </Suspense>
    </div>
  );
}
