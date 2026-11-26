# Supabase Auth email templates

Supabase → Authentication → Emails. The links must go to the app's `/auth/confirm` route
(`frontend/src/app/auth/confirm/route.ts`), which verifies the token hash server-side and sets
the session cookie. The default `{{ .ConfirmationURL }}` links use the implicit flow and
don't work with the cookie-based SSR client. Keep this file in sync with the dashboard.

The links start from `{{ .RedirectTo }}`: the URL the app passed (`emailRedirectTo` /
`redirectTo`), e.g. `http://localhost:3000/auth/confirm?next=/documents`. So a sign-up started
locally comes back to localhost, and one started in production to the Vercel URL. It already
holds `?next=`, so the template appends with `&`. Supabase only uses it if it matches the
Redirect URLs allowlist; otherwise it substitutes the Site URL and the link breaks, so keep
both hosts in the allowlist.

## Confirm signup

Subject: `Confirm your CareerPilot account`

```html
<h2>Confirm your CareerPilot account</h2>
<p>Open this link to finish creating your account:</p>
<p><a href="{{ .RedirectTo }}&token_hash={{ .TokenHash }}&type=email">Confirm my email</a></p>
<p>If you didn't sign up, ignore this email.</p>
```

## Reset password

Subject: `Reset your CareerPilot password`

```html
<h2>Reset your CareerPilot password</h2>
<p>Open this link to choose a new password. It works once, for about an hour:</p>
<p><a href="{{ .RedirectTo }}&token_hash={{ .TokenHash }}&type=recovery">Choose a new password</a></p>
<p>If you didn't ask for this, ignore this email: your password stays the same.</p>
```

## Other settings (same dashboard)

- Authentication → Sign In / Providers → User Signups: **Allow new users to sign up on**
  (it was off while accounts were invite-only; off → "New sign-ups are closed" on `/signup`,
  and first-time Google sign-ins fail too).
- Authentication → Sign In / Providers → Email: confirm email **on**, minimum password length
  8, "letters and digits".
- Anonymous sign-ins: **off**. Google: client ID + secret from Google Cloud; the authorized
  redirect URI there is `https://<project-ref>.supabase.co/auth/v1/callback`.
- URL Configuration → Redirect URLs: `https://<vercel host>/**`, `http://localhost:3000/**`.
- Attack Protection → CAPTCHA: Turnstile, with the widget's secret key.
- SMTP: Gmail with an app password from a dedicated account (no domain needed): host
  `smtp.gmail.com`, port 587, username and sender = that address, password = the app password
  (myaccount.google.com/apppasswords, needs 2-Step Verification). Then raise the
  "emails per hour" rate limit. With a domain later, switch to Amazon SES (settings only).
