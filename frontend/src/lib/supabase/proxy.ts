import { createServerClient } from "@supabase/ssr";
import { NextResponse, type NextRequest } from "next/server";

import { HOME_PATH } from "@/lib/auth";
import { env } from "@/lib/env";

const LOGIN_PATH = "/login";
// Signed-in users are sent on to the app from these.
const SIGNED_OUT_ONLY = new Set([LOGIN_PATH, "/signup", "/forgot-password"]);

// Open to everyone: the email-link and OAuth handlers under /auth/ set the session themselves.
function isPublic(pathname: string): boolean {
  return SIGNED_OUT_ONLY.has(pathname) || pathname.startsWith("/auth/") || pathname === "/privacy";
}

/** Refreshes the Supabase session cookies and keeps signed-out users on the public pages.
 *
 * This is an optimistic check for routing only: the API authorizes every request itself
 * (bearer token, verified by the backend against the Supabase JWKS).
 */
export async function updateSession(request: NextRequest): Promise<NextResponse> {
  let response = NextResponse.next({ request });

  const supabase = createServerClient(env.supabaseUrl, env.supabaseKey, {
    cookies: {
      getAll() {
        return request.cookies.getAll();
      },
      setAll(cookiesToSet) {
        cookiesToSet.forEach(({ name, value }) => request.cookies.set(name, value));
        response = NextResponse.next({ request });
        cookiesToSet.forEach(({ name, value, options }) =>
          response.cookies.set(name, value, options),
        );
      },
    },
  });

  // getClaims validates the JWT (against the project's JWKS) and refreshes an expired session.
  // Nothing may run between creating the client and this call.
  const { data } = await supabase.auth.getClaims();
  const signedIn = Boolean(data?.claims);
  const { pathname } = request.nextUrl;

  if (!signedIn && !isPublic(pathname)) {
    return redirectKeepingCookies(request, response, LOGIN_PATH);
  }
  if (signedIn && (SIGNED_OUT_ONLY.has(pathname) || pathname === "/")) {
    return redirectKeepingCookies(request, response, HOME_PATH);
  }
  return response;
}

function redirectKeepingCookies(
  request: NextRequest,
  response: NextResponse,
  pathname: string,
): NextResponse {
  const url = request.nextUrl.clone();
  url.pathname = pathname;
  url.search = "";
  const redirect = NextResponse.redirect(url);
  response.cookies.getAll().forEach((cookie) => redirect.cookies.set(cookie));
  return redirect;
}
