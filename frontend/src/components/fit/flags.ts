// Flags set by the validators (app/pipelines/fit_analysis.validate_matches,
// app/pipelines/generation) and by the routes ("source_removed"), in words a user can act on.
const FLAG_LABELS: Record<string, string> = {
  uncited_strong: "Downgraded: no valid citation",
  uncited_partial: "Downgraded: no valid citation",
  too_many_citations: "Extra citations trimmed",
  not_assessed: "Not assessed by the model",
  duplicate: "Duplicate answer ignored",
  source_removed: "Some cited evidence was deleted",
  uncited: "No valid evidence cited",
  not_verified: "Not checked by the verifier",
  unknown_requirement: "Unknown requirement label ignored",
  uncited_no_claim: "Meant as evidence for a requirement, but cites none: not checked",
};

export function flagLabel(flag: string): string {
  if (flag.startsWith("invalid_citation:")) {
    return `Dropped invalid citation ${flag.slice("invalid_citation:".length)}`;
  }
  return FLAG_LABELS[flag] ?? flag;
}
