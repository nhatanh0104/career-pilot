import type { Metadata } from "next";
import { Suspense } from "react";

import { Skeleton } from "@/components/ui/skeleton";
import { WeaknessDashboard } from "@/components/weakness/weakness-dashboard";

export const metadata: Metadata = { title: "Progress · CareerPilot" };

export default function WeaknessesPage() {
  return (
    <div className="flex flex-col gap-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Interview progress</h1>
        <p className="text-sm text-muted-foreground">
          The weaknesses the coach found in your answers, across every mock interview.
        </p>
      </div>
      {/* The trend window comes from the URL (useSearchParams). */}
      <Suspense fallback={<Skeleton className="h-64 w-full" />}>
        <WeaknessDashboard />
      </Suspense>
    </div>
  );
}
