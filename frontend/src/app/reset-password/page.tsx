"use client";

import { useRouter } from "next/navigation";

import { AuthCard } from "@/components/auth/auth-card";
import { NewPasswordForm } from "@/components/auth/new-password-form";
import { HOME_PATH } from "@/lib/auth";

/** Reached from the reset email via `/auth/confirm`, which signed the user in. */
export default function ResetPasswordPage() {
  const router = useRouter();
  return (
    <AuthCard title="Choose a new password">
      <NewPasswordForm
        submitLabel="Save password"
        onDone={() => {
          router.replace(HOME_PATH);
          router.refresh();
        }}
      />
    </AuthCard>
  );
}
