"use client";

import { useState } from "react";

import { ClaimDetail } from "@/components/application/claim-detail";
import { INLINE_STYLE, VERDICT_LABEL } from "@/components/application/verdicts";
import type { Claim, GeneratedDoc } from "@/lib/api/queries";
import { cn } from "@/lib/utils";

/** Paragraphs in order, each claim's sentences in generation order. */
export function paragraphs(doc: GeneratedDoc): { index: number; claims: Claim[] }[] {
  const byIndex = new Map<number, Claim[]>();
  doc.claims.forEach((claim) => {
    byIndex.set(claim.paragraph, [...(byIndex.get(claim.paragraph) ?? []), claim]);
  });
  return [...byIndex.entries()]
    .sort(([a], [b]) => a - b)
    .map(([index, claims]) => ({ index, claims }));
}

export function coverLetterText(doc: GeneratedDoc): string {
  return paragraphs(doc)
    .map((p) => p.claims.map((c) => c.text).join(" "))
    .join("\n\n");
}

/** The letter with every sentence clickable; the picked one's evidence shows below. */
export function CoverLetter({ doc }: { doc: GeneratedDoc }) {
  const [selected, setSelected] = useState<Claim>();

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-col gap-4 rounded-lg border bg-card p-5 text-[15px] leading-7">
        {paragraphs(doc).map((p) => (
          <p key={p.index}>
            {p.claims.map((claim, i) => (
              <span key={i}>
                {i > 0 && " "}
                <button
                  type="button"
                  onClick={() => setSelected(claim === selected ? undefined : claim)}
                  aria-pressed={claim === selected}
                  aria-label={`${claim.text} (${VERDICT_LABEL[claim.verdict]})`}
                  className={cn(
                    "inline cursor-pointer rounded-sm text-left underline decoration-2 underline-offset-4",
                    "focus-visible:outline-2 focus-visible:outline-ring",
                    INLINE_STYLE[claim.verdict],
                    claim === selected && "bg-muted",
                  )}
                >
                  {claim.text}
                </button>
              </span>
            ))}
          </p>
        ))}
      </div>
      <div className="rounded-lg border bg-muted/30 p-4">
        {selected ? (
          <ClaimDetail claim={selected} />
        ) : (
          <p className="text-sm text-muted-foreground">
            Select a sentence to see whether your documents back it and which excerpts it
            cites.
          </p>
        )}
      </div>
    </div>
  );
}
