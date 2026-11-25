import Link from "next/link";

import { buttonVariants } from "@/components/ui/button";

export default function NotFound() {
  return (
    <main className="mx-auto flex max-w-md flex-1 flex-col items-center justify-center gap-4 px-4 py-16 text-center">
      <h1 className="text-xl font-semibold">Page not found</h1>
      <p className="text-sm text-muted-foreground">
        This address doesn&apos;t match any page. It may have been mistyped, or the item was
        deleted.
      </p>
      <Link href="/jobs" className={buttonVariants()}>
        Go to Jobs
      </Link>
    </main>
  );
}
