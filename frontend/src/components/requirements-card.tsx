import { PriorityBadge } from "@/components/job-badges";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import type { Schemas } from "@/lib/api/client";

export function RequirementsCard({ requirements }: { requirements: Schemas["RequirementOut"][] }) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>Requirements</CardTitle>
        <CardDescription>
          {requirements.length} extracted from the job description, in posting order.
        </CardDescription>
      </CardHeader>
      <CardContent>
        <ol className="flex flex-col divide-y">
          {requirements.map((req) => (
            <li key={req.id} className="flex items-start gap-3 py-2.5">
              <PriorityBadge priority={req.priority} />
              <span className="flex-1 text-sm">{req.text}</span>
              <Badge variant="outline" className="text-muted-foreground">
                {req.category.replace("_", " ")}
              </Badge>
            </li>
          ))}
        </ol>
      </CardContent>
    </Card>
  );
}
