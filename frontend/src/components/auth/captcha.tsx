"use client";

import { Turnstile, type TurnstileInstance } from "@marsidev/react-turnstile";
import { useCallback, useRef, useState } from "react";

import { env } from "@/lib/env";

/** The Turnstile widget plus its current token, for the Supabase calls CAPTCHA protects
 * (sign-in, sign-up, password reset, resending emails). A token is single-use, so call
 * `reset()` after every attempt. Without a site key there's no widget and no token. */
export function useCaptcha() {
  const ref = useRef<TurnstileInstance>(null);
  const [token, setToken] = useState<string | null>(null);
  const enabled = Boolean(env.turnstileSiteKey);

  const reset = useCallback(() => {
    setToken(null);
    ref.current?.reset();
  }, []);

  const widget = enabled ? (
    <Turnstile
      ref={ref}
      siteKey={env.turnstileSiteKey}
      onSuccess={setToken}
      onExpire={() => setToken(null)}
      onError={() => setToken(null)}
      options={{ size: "flexible", theme: "auto" }}
    />
  ) : null;

  return { widget, token: token ?? undefined, ready: !enabled || token !== null, reset };
}
