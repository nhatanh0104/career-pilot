import createClient, { type Middleware } from "openapi-fetch";

import { env } from "@/lib/env";
import { getSupabase } from "@/lib/supabase/client";

import type { components, paths } from "./schema";

export type Schemas = components["schemas"];

/** A failed API call with a message that can be shown to the user as is. */
export class ApiError extends Error {
  constructor(
    message: string,
    // 0 when the API couldn't be reached at all.
    readonly status: number,
    // Seconds, from a 429's `Retry-After` header.
    readonly retryAfter: number | null = null,
    // The backend's `X-Request-ID`, to quote when reporting a server error.
    readonly requestId: string | null = null,
  ) {
    super(message);
    this.name = "ApiError";
  }

  /** Worth retrying as is: the server was unreachable (asleep on Render's free plan) or a
   * model/upstream failed. Anything else (4xx) fails the same way again. */
  get transient(): boolean {
    return this.status === 0 || this.status >= 500;
  }
}

const authHeader: Middleware = {
  async onRequest({ request }) {
    const { data } = await getSupabase().auth.getSession();
    const token = data.session?.access_token;
    if (token) request.headers.set("Authorization", `Bearer ${token}`);
    return request;
  },
};

export const api = createClient<paths>({ baseUrl: env.apiUrl });
api.use(authHeader);

type Result<T> = { data?: T; error?: unknown; response: Response };

/** Runs an openapi-fetch call and returns its data, or throws an `ApiError`. */
export async function call<T>(
  run: () => Promise<Result<T>>,
): Promise<{ data: T; response: Response }> {
  let result: Result<T>;
  try {
    result = await run();
  } catch {
    throw new ApiError(
      process.env.NODE_ENV === "development"
        ? `Can't reach the API at ${env.apiUrl}. Is the backend running (make dev)?`
        : "Can't reach the server. It may be starting up; try again in a minute.",
      0,
    );
  }
  const { data, error, response } = result;
  if (response.status === 401) void signOutExpired();
  if (error !== undefined || !response.ok) {
    const retryAfter = Number(response.headers.get("Retry-After"));
    throw new ApiError(
      errorMessage(error, response.status),
      response.status,
      Number.isFinite(retryAfter) && retryAfter > 0 ? retryAfter : null,
      response.headers.get("X-Request-ID"),
    );
  }
  return { data: data as T, response };
}

let signingOut = false;

/** The API rejected the token (expired or revoked session): sign out and go to the login page.
 * A full page load, like the nav's sign-out, so no state carries over. */
async function signOutExpired() {
  if (signingOut) return;
  signingOut = true;
  await getSupabase().auth.signOut({ scope: "local" });
  // eslint-disable-next-line @next/next/no-location-assign-relative-destination -- intentional full reload
  window.location.href = "/login";
}

type ValidationIssue = { loc?: (string | number)[]; msg?: string };

/** FastAPI errors are `{detail: string}` (our HTTPExceptions, written for display) or
 * `{detail: ValidationIssue[]}` (request validation). */
function errorMessage(error: unknown, status: number): string {
  const detail = (error as { detail?: unknown } | undefined)?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail) && detail.length > 0) {
    return (detail as ValidationIssue[])
      .map(({ loc, msg }) => {
        const field = loc?.filter((part) => part !== "body").join(".");
        return field ? `${field}: ${msg}` : (msg ?? "Invalid value");
      })
      .join("; ");
  }
  if (status === 413) return "That's too large to send.";
  if (status >= 500) return `The server failed (${status}). Try again in a moment.`;
  return `Request failed (${status}).`;
}

export function errorText(error: unknown): string {
  return error instanceof Error ? error.message : "Something went wrong.";
}
