import { Badge } from "@/components/ui/badge";
import type { ClaimVerdict, GeneratedDoc } from "@/lib/api/queries";
import { cn } from "@/lib/utils";

export const VERDICT_LABEL: Record<ClaimVerdict, string> = {
  supported: "Supported",
  partial: "Partly supported",
  unsupported: "Unsupported",
  no_claim: "No claim",
};

const BADGE_STYLE: Record<ClaimVerdict, string> = {
  supported: "border-transparent bg-emerald-500/15 text-emerald-700 dark:text-emerald-400",
  partial: "border-transparent bg-amber-500/15 text-amber-700 dark:text-amber-400",
  unsupported: "border-transparent bg-red-500/15 text-red-700 dark:text-red-400",
  no_claim: "border-border text-muted-foreground",
};

// How a claim reads inside the letter: unsupported ones must stand out, partial ones a little.
export const INLINE_STYLE: Record<ClaimVerdict, string> = {
  supported: "decoration-transparent hover:decoration-emerald-500/60",
  partial: "decoration-amber-500 decoration-dotted",
  unsupported: "bg-red-500/10 decoration-red-500 decoration-wavy",
  no_claim: "decoration-transparent hover:decoration-border",
};

export function VerdictBadge({ verdict }: { verdict: ClaimVerdict }) {
  return (
    <Badge variant="outline" className={BADGE_STYLE[verdict]}>
      {VERDICT_LABEL[verdict]}
    </Badge>
  );
}

/** Counts per verdict, and a warning when some claims aren't backed by the documents. */
export function VerdictSummary({ doc }: { doc: GeneratedDoc }) {
  const { counts } = doc;
  const flagged = counts.unsupported;
  const order: ClaimVerdict[] = ["supported", "partial", "unsupported", "no_claim"];
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-2 text-sm">
        {order
          .filter((v) => counts[v] > 0)
          .map((v) => (
            <span key={v} className="inline-flex items-center gap-1.5">
              <VerdictBadge verdict={v} />
              <span className="tabular-nums text-muted-foreground">{counts[v]}</span>
            </span>
          ))}
      </div>
      {flagged > 0 && (
        <p
          role="alert"
          className={cn(
            "rounded-md border border-red-500/40 bg-red-500/10 px-3 py-2 text-sm",
            "text-red-800 dark:text-red-300",
          )}
        >
          {flagged === 1 ? "1 claim isn't" : `${flagged} claims aren't`} backed by your documents
          (marked with a wavy underline). Edit or remove{" "}
          {flagged === 1 ? "it" : "them"} before you send this.
        </p>
      )}
    </div>
  );
}
