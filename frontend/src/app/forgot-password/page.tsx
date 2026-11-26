"use client";

import Link from "next/link";
import { useLayoutEffect, useState, type FormEvent } from "react";

import { AuthCard } from "@/components/auth/auth-card";
import { useCaptcha } from "@/components/auth/captcha";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { authErrorText, authRedirect } from "@/lib/auth";
import { resetOnHide } from "@/lib/forms";
import { getSupabase } from "@/lib/supabase/client";

export default function ForgotPasswordPage() {
  const captcha = useCaptcha();
  const [error, setError] = useState<string | null>(null);
  const [pending, setPending] = useState(false);
  const [sentTo, setSentTo] = useState<string | null>(null);

  useLayoutEffect(
    () => () => {
      setPending(false);
      setError(null);
      setSentTo(null);
    },
    [],
  );

  async function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const email = String(new FormData(event.currentTarget).get("email"));
    setPending(true);
    setError(null);
    const { error } = await getSupabase().auth.resetPasswordForEmail(email, {
      captchaToken: captcha.token,
      redirectTo: authRedirect("/auth/confirm", "/reset-password"),
    });
    captcha.reset();
    setPending(false);
    if (error) {
      setError(authErrorText(error));
      return;
    }
    setSentTo(email);
  }

  return (
    <AuthCard
      title="Reset your password"
      description="We'll email you a link to choose a new one."
      footer={
        <Link href="/login" className="text-foreground underline underline-offset-4">
          Back to sign in
        </Link>
      }
    >
      {sentTo ? (
        <Alert>
          {/* The same answer whether or not the address has an account. */}
          <AlertDescription>
            If {sentTo} has an account, a reset link is on its way. It works once, for about an
            hour.
          </AlertDescription>
        </Alert>
      ) : (
        <form
          onSubmit={onSubmit}
          ref={resetOnHide}
          className="flex flex-col gap-4"
        >
          <div className="flex flex-col gap-2">
            <Label htmlFor="email">Email</Label>
            <Input id="email" name="email" type="email" autoComplete="email" required />
          </div>
          {captcha.widget}
          {error && (
            <Alert variant="destructive">
              <AlertDescription>{error}</AlertDescription>
            </Alert>
          )}
          <Button type="submit" disabled={pending || !captcha.ready}>
            {pending ? "Sending…" : "Send reset link"}
          </Button>
        </form>
      )}
    </AuthCard>
  );
}
