import { ChevronRightIcon } from "lucide-react";

import { ClaimDetail } from "@/components/application/claim-detail";
import { VerdictBadge } from "@/components/application/verdicts";
import type { GeneratedDoc } from "@/lib/api/queries";

export function resumeSuggestionsText(doc: GeneratedDoc): string {
  return doc.claims.map((c) => `• ${c.text}`).join("\n");
}

/** One row per suggested bullet; open it to see the excerpts it rewrites. */
export function ResumeSuggestions({ doc }: { doc: GeneratedDoc }) {
  return (
    <ol className="flex flex-col divide-y rounded-lg border">
      {doc.claims.map((claim, i) => (
        <li key={i}>
          <details className="group px-4 py-2.5">
            <summary className="flex list-none items-start gap-3 [&::-webkit-details-marker]:hidden">
              <ChevronRightIcon className="mt-0.5 size-4 shrink-0 text-muted-foreground transition-transform group-open:rotate-90" />
              <div className="flex min-w-0 flex-1 flex-col gap-0.5">
                <span className="text-sm">{claim.text}</span>
                {claim.requirement_text && (
                  <span className="text-xs text-muted-foreground">
                    For: {claim.requirement_text}
                  </span>
                )}
              </div>
              <VerdictBadge verdict={claim.verdict} />
            </summary>
            <div className="mt-3 pl-7">
              <ClaimDetail claim={claim} />
            </div>
          </details>
        </li>
      ))}
    </ol>
  );
}
