import type { Metadata } from "next";

import { AccountSettings } from "@/components/account/account-settings";

export const metadata: Metadata = { title: "Account · CareerPilot" };

export default function AccountPage() {
  return (
    <div className="flex flex-col gap-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Account</h1>
        <p className="text-sm text-muted-foreground">
          Your sign-in, today&apos;s AI usage, and deleting your account.
        </p>
      </div>
      <AccountSettings />
    </div>
  );
}
