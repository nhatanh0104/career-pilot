import Link from "next/link";

import { AuthCard } from "@/components/auth/auth-card";
import { buttonVariants } from "@/components/ui/button";

export default function AuthErrorPage() {
  return (
    <AuthCard
      title="This link didn't work"
      description="It may have expired or been used already. Links in our emails work once, for about an hour."
    >
      <div className="flex flex-col gap-2">
        <Link href="/login" className={buttonVariants()}>
          Back to sign in
        </Link>
        <Link href="/forgot-password" className={buttonVariants({ variant: "outline" })}>
          Send a new password reset link
        </Link>
      </div>
    </AuthCard>
  );
}
