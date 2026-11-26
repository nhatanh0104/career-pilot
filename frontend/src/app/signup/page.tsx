"use client";

import Link from "next/link";
import { useLayoutEffect, useState, type FormEvent } from "react";

import { AuthCard } from "@/components/auth/auth-card";
import { useCaptcha } from "@/components/auth/captcha";
import { GoogleButton, OrDivider } from "@/components/auth/google-button";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { MIN_PASSWORD_LENGTH, authErrorText, authRedirect } from "@/lib/auth";
import { resetOnHide } from "@/lib/forms";
import { getSupabase } from "@/lib/supabase/client";

export default function SignupPage() {
  const captcha = useCaptcha();
  const [error, setError] = useState<string | null>(null);
  const [pending, setPending] = useState(false);
  // Set once the confirmation email is on its way.
  const [sentTo, setSentTo] = useState<string | null>(null);
  const [resent, setResent] = useState(false);

  useLayoutEffect(
    () => () => {
      setPending(false);
      setError(null);
      setSentTo(null);
      setResent(false);
    },
    [],
  );

  async function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const email = String(form.get("email"));
    const password = String(form.get("password"));
    if (password !== String(form.get("confirm"))) {
      setError("The passwords don't match.");
      return;
    }
    setPending(true);
    setError(null);
    const { error } = await getSupabase().auth.signUp({
      email,
      password,
      options: { captchaToken: captcha.token, emailRedirectTo: authRedirect("/auth/confirm") },
    });
    captcha.reset();
    setPending(false);
    if (error) {
      setError(authErrorText(error));
      return;
    }
    // Supabase answers the same way for an address that already has an account, so the page
    // doesn't reveal which addresses are registered.
    setSentTo(email);
  }

  async function resend() {
    if (!sentTo) return;
    const { error } = await getSupabase().auth.resend({
      type: "signup",
      email: sentTo,
      options: { captchaToken: captcha.token, emailRedirectTo: authRedirect("/auth/confirm") },
    });
    captcha.reset();
    if (error) {
      setError(authErrorText(error));
      return;
    }
    setError(null);
    setResent(true);
  }

  if (sentTo) {
    return (
      <AuthCard
        title="Check your email"
        description={
          <>
            We sent a confirmation link to <span className="text-foreground">{sentTo}</span>. Open
            it to finish creating your account.
          </>
        }
        footer={
          <Link href="/login" className="text-foreground underline underline-offset-4">
            Back to sign in
          </Link>
        }
      >
        <div className="flex flex-col gap-4">
          <p className="text-sm text-muted-foreground">
            Nothing after a few minutes? Check your spam folder, or send it again.
          </p>
          {captcha.widget}
          {error && (
            <Alert variant="destructive">
              <AlertDescription>{error}</AlertDescription>
            </Alert>
          )}
          {resent && (
            <Alert>
              <AlertDescription>Sent again.</AlertDescription>
            </Alert>
          )}
          <Button variant="outline" onClick={resend} disabled={!captcha.ready}>
            Resend the link
          </Button>
        </div>
      </AuthCard>
    );
  }

  return (
    <AuthCard
      title="Create your CareerPilot account"
      description="Free while in beta, with a daily AI usage limit per account."
      footer={
        <>
          Already have an account?{" "}
          <Link href="/login" className="text-foreground underline underline-offset-4">
            Sign in
          </Link>
        </>
      }
    >
      <div className="flex flex-col gap-4">
        <GoogleButton onError={setError} />
        <OrDivider />
        <form
          onSubmit={onSubmit}
          ref={resetOnHide}
          className="flex flex-col gap-4"
        >
          <div className="flex flex-col gap-2">
            <Label htmlFor="email">Email</Label>
            <Input id="email" name="email" type="email" autoComplete="email" required />
          </div>
          <div className="flex flex-col gap-2">
            <Label htmlFor="password">Password</Label>
            <Input
              id="password"
              name="password"
              type="password"
              autoComplete="new-password"
              minLength={MIN_PASSWORD_LENGTH}
              required
            />
            <p className="text-xs text-muted-foreground">
              At least {MIN_PASSWORD_LENGTH} characters, with letters and digits.
            </p>
          </div>
          <div className="flex flex-col gap-2">
            <Label htmlFor="confirm">Confirm password</Label>
            <Input
              id="confirm"
              name="confirm"
              type="password"
              autoComplete="new-password"
              minLength={MIN_PASSWORD_LENGTH}
              required
            />
          </div>
          {captcha.widget}
          {error && (
            <Alert variant="destructive">
              <AlertDescription>{error}</AlertDescription>
            </Alert>
          )}
          <Button type="submit" disabled={pending || !captcha.ready}>
            {pending ? "Creating account…" : "Create account"}
          </Button>
          <p className="text-xs text-muted-foreground">
            By creating an account you agree to how we handle your data, described in the{" "}
            <Link href="/privacy" className="underline underline-offset-4">
              privacy notice
            </Link>
            .
          </p>
        </form>
      </div>
    </AuthCard>
  );
}
