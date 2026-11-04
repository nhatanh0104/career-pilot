import Link from "next/link";

import { WeaknessBadge } from "@/components/interview/answer-feedback";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import type { SessionTrend as Trend, WeaknessTag } from "@/lib/api/queries";
import { formatDate } from "@/lib/format";

/** The last N sessions with an evaluated answer, oldest first, each linking to the session. */
export function SessionTrend({ trend }: { trend: Trend[] }) {
  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead>Session</TableHead>
          <TableHead className="text-right">Answers</TableHead>
          <TableHead className="text-right">Average</TableHead>
          <TableHead>Weaknesses</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {trend.map((s) => {
          const tags = Object.entries(s.tag_counts) as [WeaknessTag, number][];
          return (
            <TableRow key={s.session_id}>
              <TableCell>
                <Link
                  href={`/interviews/${s.session_id}`}
                  className="font-medium underline-offset-4 hover:underline"
                >
                  {s.job_title}
                </Link>
                <div className="text-xs text-muted-foreground">{formatDate(s.created_at)}</div>
              </TableCell>
              <TableCell className="text-right tabular-nums">{s.evaluated_count}</TableCell>
              <TableCell className="text-right tabular-nums">
                {s.average_score === null ? "–" : `${s.average_score}/5`}
              </TableCell>
              <TableCell className="whitespace-normal">
                {tags.length === 0 ? (
                  <span className="text-sm text-muted-foreground">None</span>
                ) : (
                  <ul className="flex flex-wrap gap-1.5">
                    {tags.map(([tag, n]) => (
                      <li key={tag} className="flex items-center gap-1">
                        <WeaknessBadge tag={tag} />
                        {n > 1 && (
                          <span className="text-xs tabular-nums text-muted-foreground">×{n}</span>
                        )}
                      </li>
                    ))}
                  </ul>
                )}
              </TableCell>
            </TableRow>
          );
        })}
      </TableBody>
    </Table>
  );
}
