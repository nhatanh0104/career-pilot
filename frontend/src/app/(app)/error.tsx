"use client";

import Link from "next/link";
import { useEffect } from "react";

import { Button, buttonVariants } from "@/components/ui/button";

/** A page crashed while rendering (a bug, not a failed request: those show inline). The nav
 * stays, since this boundary sits inside the (app) layout. */
export default function AppError({ error, retry }: { error: unknown; retry: () => void }) {
  useEffect(() => {
    console.error(error);
  }, [error]);
  const digest =
    error instanceof Error && "digest" in error ? String((error as { digest?: string }).digest) : null;
  return (
    <div className="mx-auto flex max-w-md flex-col items-center gap-4 py-16 text-center">
      <h1 className="text-xl font-semibold">This page hit an error</h1>
      <p className="text-sm text-muted-foreground">
        Your saved data is safe. Try again, or go back to your jobs.
        {digest ? ` (Reference: ${digest})` : null}
      </p>
      <div className="flex gap-2">
        <Button onClick={() => retry()}>Try again</Button>
        <Link href="/jobs" className={buttonVariants({ variant: "outline" })}>
          Go to Jobs
        </Link>
      </div>
    </div>
  );
}
