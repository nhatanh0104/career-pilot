import { Suspense } from "react";

import {
  InterviewSession,
  InterviewSessionSkeleton,
} from "@/components/interview/interview-session";

export default function InterviewPage() {
  return (
    // useParams suspends: the id isn't known at build time.
    <Suspense fallback={<InterviewSessionSkeleton />}>
      <InterviewSession />
    </Suspense>
  );
}
