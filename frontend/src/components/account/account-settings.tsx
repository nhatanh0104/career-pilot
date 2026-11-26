"use client";

import type { User } from "@supabase/supabase-js";
import Link from "next/link";
import { useEffect, useLayoutEffect, useState } from "react";
import { toast } from "sonner";

import { NewPasswordForm } from "@/components/auth/new-password-form";
import { ConfirmDelete } from "@/components/confirm-delete";
import { ErrorAlert } from "@/components/error-alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { type Account, useAccount, useDeleteAccount } from "@/lib/api/queries";
import { getSupabase } from "@/lib/supabase/client";

const PROVIDER_LABELS: Record<string, string> = { email: "Email and password", google: "Google" };

const TIER_TEXT: Record<Account["tier"], string> = {
  new: "New account: a lower daily AI limit for the first week.",
  regular: "Standard daily AI limit.",
  trusted: "Trusted account.",
};

export function AccountSettings() {
  const [user, setUser] = useState<User | null>(null);
  const account = useAccount();

  useEffect(() => {
    getSupabase()
      .auth.getUser()
      .then(({ data }) => setUser(data.user));
  }, []);

  const providers = (user?.identities ?? []).map((identity) => identity.provider);

  return (
    <div className="flex flex-col gap-6">
      <Card>
        <CardHeader>
          <CardTitle>Sign-in</CardTitle>
          <CardDescription>
            {user ? user.email : <Skeleton className="h-4 w-48" />}
          </CardDescription>
        </CardHeader>
        <CardContent className="flex flex-wrap gap-2">
          {providers.map((provider) => (
            <Badge key={provider} variant="secondary">
              {PROVIDER_LABELS[provider] ?? provider}
            </Badge>
          ))}
        </CardContent>
      </Card>

      <UsageCard query={account} />

      {providers.includes("email") && <ChangePasswordCard />}

      <DeleteAccountCard />
    </div>
  );
}

function UsageCard({ query }: { query: ReturnType<typeof useAccount> }) {
  const account = query.data;
  return (
    <Card>
      <CardHeader>
        <CardTitle>Usage today</CardTitle>
        <CardDescription>AI usage resets at 00:00 UTC.</CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-3 text-sm">
        {query.isError ? (
          <ErrorAlert error={query.error} onRetry={() => query.refetch()} />
        ) : !account ? (
          <Skeleton className="h-16 w-full" />
        ) : (
          <>
            <UsageBar spent={account.spent_today_usd} cap={account.daily_cap_usd} />
            <p className="text-muted-foreground">{TIER_TEXT[account.tier]}</p>
            <dl className="grid grid-cols-2 gap-2 sm:max-w-xs">
              <dt className="text-muted-foreground">Documents</dt>
              <dd className="tabular-nums">
                {account.documents} of {account.max_documents}
              </dd>
              <dt className="text-muted-foreground">Jobs</dt>
              <dd className="tabular-nums">
                {account.jobs} of {account.max_jobs}
              </dd>
            </dl>
          </>
        )}
      </CardContent>
    </Card>
  );
}

function UsageBar({ spent, cap }: { spent: number; cap: number | null }) {
  if (cap === null) return <p className="tabular-nums">${spent.toFixed(3)} spent today.</p>;
  const used = cap > 0 ? Math.min(1, spent / cap) : 1;
  return (
    <div className="flex flex-col gap-1.5">
      <div
        className="h-2 overflow-hidden rounded-full bg-muted"
        role="meter"
        aria-label="AI usage today"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(used * 100)}
      >
        <div className="h-full rounded-full bg-primary" style={{ width: `${used * 100}%` }} />
      </div>
      <p className="tabular-nums text-muted-foreground">
        {Math.round(used * 100)}% of today&apos;s limit used
      </p>
    </div>
  );
}

function ChangePasswordCard() {
  const [open, setOpen] = useState(false);
  // Collapse the form when the page is hidden (Next keeps it mounted).
  useLayoutEffect(() => () => setOpen(false), []);

  return (
    <Card>
      <CardHeader>
        <CardTitle>Password</CardTitle>
        <CardDescription>
          Forgot it? <Link href="/forgot-password" className="underline">Reset it by email</Link>{" "}
          after signing out.
        </CardDescription>
      </CardHeader>
      <CardContent className="sm:max-w-sm">
        {open ? (
          <NewPasswordForm
            submitLabel="Change password"
            onDone={() => {
              setOpen(false);
              toast.success("Password changed.");
            }}
          />
        ) : (
          <Button variant="outline" onClick={() => setOpen(true)}>
            Change password
          </Button>
        )}
      </CardContent>
    </Card>
  );
}

function DeleteAccountCard() {
  const deleteAccount = useDeleteAccount();

  async function onConfirm() {
    await deleteAccount.mutateAsync();
    // The auth user is gone, so only the local session is left to clear.
    await getSupabase().auth.signOut({ scope: "local" });
    // A full page load, so no cached data survives (see app-nav's sign-out).
    // eslint-disable-next-line @next/next/no-location-assign-relative-destination -- intentional full reload
    window.location.href = "/login";
  }

  return (
    <Card className="border-destructive/40">
      <CardHeader>
        <CardTitle>Delete account</CardTitle>
        <CardDescription>
          Permanently deletes your documents, jobs, analyses, generated letters and interview
          sessions, then your sign-in. This can&apos;t be undone.
        </CardDescription>
      </CardHeader>
      <CardContent>
        <ConfirmDelete
          trigger={<Button variant="destructive">Delete my account</Button>}
          title="Delete your account?"
          description="Everything you've uploaded or created goes, and you'll be signed out."
          typeToConfirm="delete"
          onConfirm={onConfirm}
        />
      </CardContent>
    </Card>
  );
}
