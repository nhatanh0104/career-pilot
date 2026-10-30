// Flags set by the citation validator (app/pipelines/fit_analysis.validate_matches) and by
// the analysis route ("source_removed"), in words a user can act on.
const FLAG_LABELS: Record<string, string> = {
  uncited_strong: "Downgraded: no valid citation",
  uncited_partial: "Downgraded: no valid citation",
  too_many_citations: "Extra citations trimmed",
  not_assessed: "Not assessed by the model",
  duplicate: "Duplicate answer ignored",
  source_removed: "Some cited evidence was deleted",
};

export function flagLabel(flag: string): string {
  if (flag.startsWith("invalid_citation:")) {
    return `Dropped invalid citation ${flag.slice("invalid_citation:".length)}`;
  }
  return FLAG_LABELS[flag] ?? flag;
}
