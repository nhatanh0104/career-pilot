import type { NextRequest } from "next/server";
import { NextResponse } from "next/server";

import { safeNext } from "@/lib/auth";
import { getServerSupabase } from "@/lib/supabase/server";

/** Google sign-in lands here (PKCE): swap the one-time code for a session cookie. */
export async function GET(request: NextRequest) {
  const { searchParams } = request.nextUrl;
  const code = searchParams.get("code");
  const next = safeNext(searchParams.get("next"));

  if (code) {
    const supabase = await getServerSupabase();
    const { error } = await supabase.auth.exchangeCodeForSession(code);
    if (!error) return NextResponse.redirect(new URL(next, request.url));
  }
  // No code: the provider reported an error (e.g. the user cancelled).
  return NextResponse.redirect(new URL("/auth/error", request.url));
}
