"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { cn } from "@/lib/utils";

import { ThemeToggle } from "@/components/theme-toggle";
import { Button } from "@/components/ui/button";
import { getSupabase } from "@/lib/supabase/client";

const LINKS = [
  { href: "/documents", label: "Documents" },
  { href: "/jobs", label: "Jobs" },
  { href: "/weaknesses", label: "Progress" },
] as const;

export function AppNav() {
  const pathname = usePathname();
  const [email, setEmail] = useState<string | null>(null);

  useEffect(() => {
    getSupabase()
      .auth.getClaims()
      .then(({ data }) => setEmail((data?.claims.email as string | undefined) ?? null));
  }, []);

  async function signOut() {
    await getSupabase().auth.signOut();
    // A full page load, not router.replace: Next keeps visited pages mounted (hidden), so their
    // state (form drafts, cached API data) would otherwise survive into the next user's session.
    // eslint-disable-next-line @next/next/no-location-assign-relative-destination -- intentional full reload
    window.location.href = "/login";
  }

  return (
    <nav className="flex items-center gap-6">
      <Link href="/documents" className="font-semibold tracking-tight">
        CareerPilot
      </Link>
      <div className="flex gap-1">
        {LINKS.map(({ href, label }) => (
          <Link
            key={href}
            href={href}
            className={cn(
              "rounded-md px-2.5 py-1 text-sm text-muted-foreground hover:text-foreground",
              pathname.startsWith(href) && "bg-muted text-foreground",
            )}
          >
            {label}
          </Link>
        ))}
      </div>
      <div className="ml-auto flex items-center gap-3">
        <Link
          href="/account"
          className={cn(
            "rounded-md px-2.5 py-1 text-sm text-muted-foreground hover:text-foreground",
            pathname.startsWith("/account") && "bg-muted text-foreground",
          )}
        >
          <span className="hidden sm:inline">{email ?? "Account"}</span>
          <span className="sm:hidden">Account</span>
        </Link>
        <ThemeToggle />
        <Button variant="outline" size="sm" onClick={signOut}>
          Sign out
        </Button>
      </div>
    </nav>
  );
}

export function AppNavFallback() {
  return (
    <nav className="flex items-center gap-6">
      <span className="font-semibold tracking-tight">CareerPilot</span>
    </nav>
  );
}
