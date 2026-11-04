import type { WeaknessTagStat } from "@/lib/api/queries";
import { WEAKNESS } from "@/lib/weakness";
import { cn } from "@/lib/utils";

// One blue ramp, two steps (validated with the dataviz palette script against the card
// surface in both modes): the recent sessions are the darker/more prominent step.
const RECENT = "bg-[#2a78d6] dark:bg-[#6da7ec]";
const EARLIER = "bg-[#86b6ef] dark:bg-[#1c5cab]";

/**
 * Horizontal bars: how many evaluated answers got each weakness tag. When there are sessions
 * outside the trend window, each bar splits into the recent part (from the baseline) and the
 * earlier part, so you can see whether a weakness is still current.
 */
export function TagChart({
  tags,
  recentSessions,
  split,
}: {
  tags: WeaknessTagStat[];
  recentSessions: number;
  /** False when every session is in the window: one series, no legend. */
  split: boolean;
}) {
  // Stable sort: ties keep the taxonomy order.
  const seen = tags.filter((t) => t.count > 0).sort((a, b) => b.count - a.count);
  const unseen = tags.filter((t) => t.count === 0);
  const max = Math.max(1, ...seen.map((t) => t.count));
  const recentLabel = `Last ${recentSessions} ${recentSessions === 1 ? "session" : "sessions"}`;

  return (
    <div className="flex flex-col gap-4">
      {split && (
        <ul aria-label="Legend" className="flex gap-4 text-xs text-muted-foreground">
          <li className="flex items-center gap-1.5">
            <span className={cn("size-2.5 rounded-[2px]", RECENT)} />
            {recentLabel}
          </li>
          <li className="flex items-center gap-1.5">
            <span className={cn("size-2.5 rounded-[2px]", EARLIER)} />
            Earlier
          </li>
        </ul>
      )}

      {seen.length === 0 ? (
        <p className="text-sm text-muted-foreground">
          No weaknesses tagged yet: every evaluated answer was clean.
        </p>
      ) : (
        <ul className="flex flex-col gap-2.5">
          {seen.map((t) => {
            const earlier = split ? t.count - t.recent_count : 0;
            const recent = split ? t.recent_count : t.count;
            const summary =
              `${WEAKNESS[t.tag].label}: ${t.count} ${t.count === 1 ? "answer" : "answers"} in ` +
              `${t.sessions_with_tag} ${t.sessions_with_tag === 1 ? "session" : "sessions"}` +
              (split ? `, ${t.recent_count} in the ${recentLabel.toLowerCase()}` : "");
            return (
              <li
                key={t.tag}
                title={summary}
                className="grid grid-cols-[minmax(7rem,11rem)_1fr_auto] items-center gap-3"
              >
                <span className="truncate text-sm" title={WEAKNESS[t.tag].definition}>
                  {WEAKNESS[t.tag].label}
                </span>
                <div className="flex h-4 gap-[2px]" aria-hidden>
                  {recent > 0 && (
                    <div
                      className={cn(RECENT, earlier === 0 && "rounded-r-[4px]")}
                      style={{ width: `${(recent / max) * 100}%` }}
                    />
                  )}
                  {earlier > 0 && (
                    <div
                      className={cn(EARLIER, "rounded-r-[4px]")}
                      style={{ width: `${(earlier / max) * 100}%` }}
                    />
                  )}
                </div>
                <span className="w-16 text-right text-sm tabular-nums">
                  {t.count}
                  {split && (
                    <span className="text-xs text-muted-foreground"> ({t.recent_count})</span>
                  )}
                  <span className="sr-only">{summary}</span>
                </span>
              </li>
            );
          })}
        </ul>
      )}

      {unseen.length > 0 && (
        <p className="text-xs text-muted-foreground">
          Not seen yet: {unseen.map((t) => WEAKNESS[t.tag].label).join(", ")}
        </p>
      )}
    </div>
  );
}
