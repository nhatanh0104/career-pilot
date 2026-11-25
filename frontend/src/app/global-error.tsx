"use client";

import "./globals.css";

/** The root layout itself failed: this replaces it, rendering its own document without the
 * theme provider, so it always uses the light palette. */
export default function GlobalError({ retry }: { error: unknown; retry: () => void }) {
  return (
    <html lang="en">
      <body className="flex min-h-screen flex-col items-center justify-center gap-4 bg-background p-4 text-center font-sans text-foreground antialiased">
        <title>Something went wrong · CareerPilot</title>
        <h1 className="text-xl font-semibold">CareerPilot hit an error</h1>
        <p className="max-w-md text-sm text-muted-foreground">
          Your saved data is safe. Reload the page; if it keeps happening, try again later.
        </p>
        <button
          type="button"
          onClick={() => retry()}
          className="rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground"
        >
          Try again
        </button>
      </body>
    </html>
  );
}
