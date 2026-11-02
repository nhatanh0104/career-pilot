"use client";

import { VerdictBadge } from "@/components/application/verdicts";
import { flagLabel } from "@/components/fit/flags";
import { EvidenceItem } from "@/components/fit/match-table";
import { Badge } from "@/components/ui/badge";
import type { Claim } from "@/lib/api/queries";

/** Why a claim got its verdict: the verifier's reason, flags, and the excerpts it cites. */
export function ClaimDetail({ claim }: { claim: Claim }) {
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-2">
        <VerdictBadge verdict={claim.verdict} />
        {claim.requirement_text && (
          <span className="text-xs text-muted-foreground">For: {claim.requirement_text}</span>
        )}
      </div>
      <p className="text-sm">{claim.reason}</p>
      {claim.flags.length > 0 && (
        <div className="flex flex-wrap gap-1.5">
          {claim.flags.map((flag) => (
            <Badge key={flag} variant="outline" className="text-muted-foreground" title={flag}>
              {flagLabel(flag)}
            </Badge>
          ))}
        </div>
      )}
      {claim.evidence.length > 0 ? (
        <ul className="flex flex-col gap-2">
          {claim.evidence.map((e) => (
            <EvidenceItem key={e.chunk_id} evidence={e} />
          ))}
        </ul>
      ) : (
        claim.verdict !== "no_claim" && (
          <p className="text-sm text-muted-foreground">No evidence cited.</p>
        )
      )}
    </div>
  );
}
