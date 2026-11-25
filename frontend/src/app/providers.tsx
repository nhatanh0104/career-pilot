"use client";

import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { ThemeProvider } from "next-themes";
import { useState, type ReactNode } from "react";

import { Toaster } from "@/components/ui/sonner";
import { ApiError } from "@/lib/api/client";

// Render's free plan sleeps the API after 15 min idle and takes up to ~1 min to wake, so an
// unreachable server or a 5xx is retried for about that long (2 + 4 + 8 + 16 + 20 s); a 4xx
// would fail the same way again. Locally, an unreachable API means `make dev` isn't running.
const TRANSIENT_RETRIES = process.env.NODE_ENV === "development" ? 1 : 5;

function retryQuery(failureCount: number, error: Error): boolean {
  if (error instanceof ApiError) return error.transient && failureCount < TRANSIENT_RETRIES;
  return failureCount < 1;
}

export function Providers({ children }: { children: ReactNode }) {
  const [queryClient] = useState(
    () =>
      new QueryClient({
        defaultOptions: {
          queries: {
            staleTime: 30_000,
            retry: retryQuery,
            retryDelay: (attempt) => Math.min(2_000 * 2 ** attempt, 20_000),
            refetchOnWindowFocus: false,
          },
          mutations: { retry: false },
        },
      }),
  );
  return (
    // Sets the `dark` class on <html> (globals.css: `@custom-variant dark`), following the OS
    // setting until the user picks one in the nav; the choice is kept in localStorage.
    // Its inline script runs from the server HTML; on the client it's typed text/plain so React
    // doesn't warn about rendering a <script> (Next docs: preventing-flash-before-hydration).
    <ThemeProvider
      attribute="class"
      defaultTheme="system"
      enableSystem
      disableTransitionOnChange
      scriptProps={{ type: typeof window === "undefined" ? "text/javascript" : "text/plain" }}
    >
      <QueryClientProvider client={queryClient}>
        {children}
        <Toaster richColors position="top-right" />
      </QueryClientProvider>
    </ThemeProvider>
  );
}
