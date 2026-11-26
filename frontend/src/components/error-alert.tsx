"use client";

import { RotateCwIcon } from "lucide-react";
import { useEffect, useState } from "react";

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { ApiError, errorText } from "@/lib/api/client";

/** A heading per kind of failure; the message itself comes from the API's `detail`. */
export function errorTitle(error: unknown): string {
  if (!(error instanceof ApiError)) return "Something went wrong";
  if (error.status === 0) return "Can't reach the server";
  // Rate limits send Retry-After; the daily cost caps don't (they reset at 00:00 UTC).
  if (error.status === 429) return error.retryAfter ? "Slow down a little" : "Daily limit reached";
  if (error.status === 403) return "Not available right now";
  if (error.status === 503) return "Temporarily unavailable";
  if (error.status === 502) return "The AI returned an unusable answer";
  if (error.status >= 500) return "Server error";
  return "That didn't work";
}

/** Seconds left until a 429 may be retried, counting down. */
function useCountdown(seconds: number | null): number {
  const [deadline] = useState(() => (seconds ? Date.now() + seconds * 1000 : 0));
  const [left, setLeft] = useState(seconds ?? 0);
  useEffect(() => {
    if (!deadline) return;
    const timer = setInterval(() => {
      const next = Math.max(0, Math.ceil((deadline - Date.now()) / 1000));
      setLeft(next);
      if (next === 0) clearInterval(timer);
    }, 1000);
    return () => clearInterval(timer);
  }, [deadline]);
  return left;
}

/** Shows a failed request with a heading, the API's message, a request id for server errors
 * and, when `onRetry` is given, a Retry button (held back until a 429's `Retry-After`). */
export function ErrorAlert({
  error,
  onRetry,
  title,
  children,
}: {
  error: unknown;
  onRetry?: () => void;
  title?: string;
  children?: React.ReactNode;
}) {
  const api = error instanceof ApiError ? error : null;
  const wait = useCountdown(api?.status === 429 ? api.retryAfter : null);
  const canRetry = onRetry && (!api || api.transient || api.status === 429);
  return (
    <Alert variant="destructive">
      <AlertTitle>{title ?? errorTitle(error)}</AlertTitle>
      <AlertDescription>
        <p>
          {errorText(error)}
          {children ? <> {children}</> : null}
        </p>
        {api?.status && api.status >= 500 && api.requestId ? (
          <p className="text-xs opacity-80">Reference: {api.requestId}</p>
        ) : null}
        {canRetry ? (
          <Button
            variant="outline"
            size="sm"
            className="mt-2"
            disabled={wait > 0}
            onClick={onRetry}
          >
            <RotateCwIcon />
            {wait > 0 ? `Retry in ${wait}s` : "Retry"}
          </Button>
        ) : null}
      </AlertDescription>
    </Alert>
  );
}
