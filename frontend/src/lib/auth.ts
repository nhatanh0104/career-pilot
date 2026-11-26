import type { AuthError } from "@supabase/supabase-js";

export const HOME_PATH = "/documents";
// Match Supabase → Auth → Providers → Email (minimum length, letters and digits).
export const MIN_PASSWORD_LENGTH = 8;

/** `next` from a link or query string, only if it's a path on this site (no open redirect
 * through `//evil.example` or `/\evil.example`). */
export function safeNext(next: string | null | undefined, fallback = HOME_PATH): string {
  if (!next || !next.startsWith("/") || next.startsWith("//") || next.startsWith("/\\")) {
    return fallback;
  }
  return next;
}

/** The absolute URL Supabase sends people back to (must be in the project's redirect
 * allowlist). */
export function authRedirect(path: string, next: string = HOME_PATH): string {
  const url = new URL(path, window.location.origin);
  url.searchParams.set("next", next);
  return url.toString();
}

const MESSAGES: Record<string, string> = {
  invalid_credentials: "Wrong email or password.",
  email_not_confirmed: "Confirm your email address first: open the link we sent you.",
  user_already_exists: "An account with this email already exists. Sign in instead.",
  weak_password: "Choose a stronger password: at least 8 characters, with letters and digits.",
  same_password: "The new password must be different from the current one.",
  over_email_send_rate_limit: "Too many emails sent. Wait a few minutes and try again.",
  over_request_rate_limit: "Too many attempts. Wait a few minutes and try again.",
  captcha_failed: "The security check failed. Complete it again and retry.",
  signup_disabled: "New sign-ups are closed right now.",
  otp_expired: "This link has expired. Request a new one.",
};

/** Displayable text for a Supabase Auth error (falls back to its own message). */
export function authErrorText(error: AuthError): string {
  return (error.code && MESSAGES[error.code]) || error.message;
}
