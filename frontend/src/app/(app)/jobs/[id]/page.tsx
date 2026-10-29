import { Suspense } from "react";

import { JobDetail, JobDetailSkeleton } from "@/components/job-detail";

export default function JobPage() {
  return (
    // useParams suspends: the id isn't known at build time.
    <Suspense fallback={<JobDetailSkeleton />}>
      <JobDetail />
    </Suspense>
  );
}
