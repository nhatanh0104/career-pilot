"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useLayoutEffect, useState, type FormEvent } from "react";

import { AuthCard } from "@/components/auth/auth-card";
import { useCaptcha } from "@/components/auth/captcha";
import { GoogleButton, OrDivider } from "@/components/auth/google-button";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { HOME_PATH, authErrorText, authRedirect } from "@/lib/auth";
import { resetOnHide } from "@/lib/forms";
import { getSupabase } from "@/lib/supabase/client";

export default function LoginPage() {
  const router = useRouter();
  const captcha = useCaptcha();
  const [error, setError] = useState<string | null>(null);
  // Set when the account exists but its email isn't confirmed: offers a resend.
  const [unconfirmed, setUnconfirmed] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [pending, setPending] = useState(false);

  // Next keeps this page mounted while hidden, so without this, coming back (e.g. browser
  // back after signing in) would show a stuck "Signing in…" button and the old messages.
  useLayoutEffect(
    () => () => {
      setPending(false);
      setError(null);
      setUnconfirmed(null);
      setNotice(null);
    },
    [],
  );

  async function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const email = String(form.get("email"));
    setPending(true);
    setError(null);
    setNotice(null);
    setUnconfirmed(null);
    const { error } = await getSupabase().auth.signInWithPassword({
      email,
      password: String(form.get("password")),
      options: { captchaToken: captcha.token },
    });
    captcha.reset();
    if (error) {
      setError(authErrorText(error));
      if (error.code === "email_not_confirmed") setUnconfirmed(email);
      setPending(false);
      return;
    }
    router.replace(HOME_PATH);
    router.refresh();
  }

  async function resend() {
    if (!unconfirmed) return;
    const { error } = await getSupabase().auth.resend({
      type: "signup",
      email: unconfirmed,
      options: { captchaToken: captcha.token, emailRedirectTo: authRedirect("/auth/confirm") },
    });
    captcha.reset();
    if (error) {
      setError(authErrorText(error));
      return;
    }
    setError(null);
    setUnconfirmed(null);
    setNotice(`We sent a new confirmation link to ${unconfirmed}.`);
  }

  return (
    <AuthCard
      title="Sign in to CareerPilot"
      footer={
        <>
          New here?{" "}
          <Link href="/signup" className="text-foreground underline underline-offset-4">
            Create an account
          </Link>
        </>
      }
    >
      <div className="flex flex-col gap-4">
        <GoogleButton onError={setError} />
        <OrDivider />
        <form
          onSubmit={onSubmit}
          // Clears the inputs when the page is hidden (see the effect above).
          ref={resetOnHide}
          className="flex flex-col gap-4"
        >
          <div className="flex flex-col gap-2">
            <Label htmlFor="email">Email</Label>
            <Input id="email" name="email" type="email" autoComplete="email" required />
          </div>
          <div className="flex flex-col gap-2">
            <div className="flex items-baseline justify-between">
              <Label htmlFor="password">Password</Label>
              <Link
                href="/forgot-password"
                className="text-xs text-muted-foreground underline-offset-4 hover:underline"
              >
                Forgot password?
              </Link>
            </div>
            <Input
              id="password"
              name="password"
              type="password"
              autoComplete="current-password"
              required
            />
          </div>
          {captcha.widget}
          {error && (
            <Alert variant="destructive">
              <AlertDescription>
                {error}
                {unconfirmed && (
                  <Button
                    type="button"
                    variant="link"
                    className="h-auto p-0"
                    onClick={resend}
                    disabled={!captcha.ready}
                  >
                    Resend the link
                  </Button>
                )}
              </AlertDescription>
            </Alert>
          )}
          {notice && (
            <Alert>
              <AlertDescription>{notice}</AlertDescription>
            </Alert>
          )}
          <Button type="submit" disabled={pending || !captcha.ready}>
            {pending ? "Signing in…" : "Sign in"}
          </Button>
        </form>
      </div>
    </AuthCard>
  );
}
