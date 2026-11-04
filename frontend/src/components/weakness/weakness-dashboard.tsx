"use client";

import Link from "next/link";
import { usePathname, useRouter, useSearchParams } from "next/navigation";

import { DimensionAverages } from "@/components/weakness/dimension-averages";
import { SessionTrend } from "@/components/weakness/session-trend";
import { TagChart } from "@/components/weakness/tag-chart";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { buttonVariants } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { errorText } from "@/lib/api/client";
import { useWeaknesses } from "@/lib/api/queries";
import {
  DEFAULT_RECENT_SESSIONS,
  RECENT_SESSION_OPTIONS,
  parseRecentSessions,
} from "@/lib/weakness";

const WINDOWS = RECENT_SESSION_OPTIONS.map((n) => ({
  value: String(n),
  label: `Last ${n} sessions`,
}));

/**
 * Weaknesses across interview sessions: tag counts (all time and in the last N sessions),
 * average rubric scores and a per-session trend. N lives in the URL (`?sessions=10`).
 */
export function WeaknessDashboard() {
  const searchParams = useSearchParams();
  const router = useRouter();
  const pathname = usePathname();
  const recent = parseRecentSessions(searchParams.get("sessions"));
  const { data, error, isPending } = useWeaknesses(recent);

  function setRecent(value: string) {
    const params = new URLSearchParams(searchParams);
    if (Number(value) === DEFAULT_RECENT_SESSIONS) params.delete("sessions");
    else params.set("sessions", value);
    const query = params.toString();
    router.replace(query ? `${pathname}?${query}` : pathname, { scroll: false });
  }

  if (isPending) return <Skeleton className="h-64 w-full" />;
  if (error) {
    return (
      <Alert variant="destructive">
        <AlertDescription>{errorText(error)}</AlertDescription>
      </Alert>
    );
  }

  if (data.evaluated_answers === 0) {
    return (
      <Card>
        <CardHeader>
          <CardTitle>No evaluated answers yet</CardTitle>
          <CardDescription>
            Start a mock interview from a job page, answer a question and choose “Save &amp; get
            feedback”. Your weaknesses and scores across sessions will show up here.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <Link href="/jobs" className={buttonVariants({ variant: "outline" })}>
            Go to jobs
          </Link>
        </CardContent>
      </Card>
    );
  }

  const split = data.session_count > data.trend.length;

  return (
    <div className="flex flex-col gap-6">
      <div className="grid gap-4 sm:grid-cols-3">
        <Stat label="Answers evaluated" value={String(data.evaluated_answers)} />
        <Stat label="Sessions" value={String(data.session_count)} />
        <Stat
          label="Average score"
          value={data.dimensions.overall === null ? "–" : `${data.dimensions.overall}/5`}
        />
      </div>

      <div className="grid gap-6 lg:grid-cols-[3fr_2fr]">
        <Card>
          <CardHeader>
            <CardTitle>Weaknesses</CardTitle>
            <CardDescription>
              How many evaluated answers the coach tagged with each weakness
              {split && <>; in brackets, how many of them were in the trend window</>}.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <TagChart tags={data.tags} recentSessions={data.trend.length} split={split} />
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>Rubric scores</CardTitle>
            <CardDescription>Average of every evaluated answer, 1–5.</CardDescription>
          </CardHeader>
          <CardContent>
            <DimensionAverages dimensions={data.dimensions} />
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader className="flex flex-row items-start justify-between gap-4">
          <div className="flex flex-col gap-1.5">
            <CardTitle>Trend</CardTitle>
            <CardDescription>
              Sessions with at least one evaluated answer, oldest first.
            </CardDescription>
          </div>
          <Select
            items={WINDOWS}
            value={String(recent)}
            onValueChange={(value) => value && setRecent(value)}
          >
            <SelectTrigger size="sm" aria-label="Trend window">
              <SelectValue />
            </SelectTrigger>
            <SelectContent alignItemWithTrigger={false}>
              {WINDOWS.map(({ value, label }) => (
                <SelectItem key={value} value={value}>
                  {label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </CardHeader>
        <CardContent>
          <SessionTrend trend={data.trend} />
        </CardContent>
      </Card>
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <Card size="sm">
      <CardContent className="flex flex-col gap-1">
        <p className="text-sm text-muted-foreground">{label}</p>
        <p className="text-2xl font-semibold tabular-nums">{value}</p>
      </CardContent>
    </Card>
  );
}
