"use client";

import {
  DndContext,
  DragOverlay,
  KeyboardCode,
  KeyboardSensor,
  PointerSensor,
  pointerWithin,
  rectIntersection,
  useDraggable,
  useDroppable,
  useSensor,
  useSensors,
  type Announcements,
  type CollisionDetection,
  type DragEndEvent,
  type DragStartEvent,
  type KeyboardCoordinateGetter,
  type UniqueIdentifier,
} from "@dnd-kit/core";
import { ExternalLinkIcon, GripVerticalIcon } from "lucide-react";
import Link from "next/link";
import { useMemo, useState, type PointerEvent, type ReactNode } from "react";

import { ScoreLink } from "@/components/jobs/score-link";
import { StatusSelect, statusErrorToast } from "@/components/jobs/status-select";
import { useUpdateJobStatus } from "@/lib/api/queries";
import { formatDate } from "@/lib/format";
import {
  STATUS_LABELS,
  groupByStatus,
  isJobStatus,
  type JobStatus,
  type JobSummary,
} from "@/lib/jobs";
import { cn } from "@/lib/utils";

/**
 * Kanban view of the tracker: one column per status. Cards are dragged with the mouse or touch
 * (anywhere on the card except its links and dropdown) or with the keyboard (the grip button:
 * Space, Left/Right between columns, Space to drop, Escape to cancel). The status dropdown on
 * each card does the same without dragging.
 */
export function JobBoard({ jobs, statuses }: { jobs: JobSummary[]; statuses: JobStatus[] }) {
  const update = useUpdateJobStatus();
  const [activeId, setActiveId] = useState<UniqueIdentifier | null>(null);
  const groups = useMemo(() => groupByStatus(jobs), [jobs]);
  const byId = useMemo(() => new Map(jobs.map((job) => [job.id, job])), [jobs]);
  const active = activeId === null ? undefined : byId.get(Number(activeId));

  const sensors = useSensors(
    // A few pixels of movement before a drag starts, so plain clicks still reach the card.
    useSensor(PointerSensor, { activationConstraint: { distance: 6 } }),
    useSensor(KeyboardSensor, { coordinateGetter: columnCoordinates }),
  );

  const announcements = useMemo<Announcements>(() => {
    const name = (id: UniqueIdentifier) => {
      const job = byId.get(Number(id));
      return job ? `${job.title} at ${job.company}` : "the job";
    };
    const column = (id: UniqueIdentifier | undefined) =>
      id !== undefined && isJobStatus(id) ? STATUS_LABELS[id] : undefined;
    return {
      onDragStart: ({ active }) => `Picked up ${name(active.id)}.`,
      onDragOver: ({ active, over }) =>
        column(over?.id)
          ? `${name(active.id)} is over ${column(over?.id)}.`
          : `${name(active.id)} is not over a column.`,
      onDragEnd: ({ active, over }) =>
        column(over?.id)
          ? `${name(active.id)} was moved to ${column(over?.id)}.`
          : `${name(active.id)} was dropped. Its status didn't change.`,
      onDragCancel: ({ active }) => `Moving ${name(active.id)} was cancelled.`,
    };
  }, [byId]);

  function onDragStart({ active }: DragStartEvent) {
    setActiveId(active.id);
  }

  function onDragEnd({ active, over }: DragEndEvent) {
    setActiveId(null);
    const job = byId.get(Number(active.id));
    if (!job || !over || !isJobStatus(over.id) || over.id === job.status) return;
    update.mutate({ id: job.id, status: over.id }, { onError: statusErrorToast });
  }

  return (
    <DndContext
      sensors={sensors}
      collisionDetection={columnCollision}
      accessibility={{
        announcements,
        screenReaderInstructions: {
          draggable:
            "To move this job to another status, press Space, then the Left and Right arrow keys to pick a column, and Space again to drop it. Press Escape to cancel.",
        },
      }}
      onDragStart={onDragStart}
      onDragEnd={onDragEnd}
      onDragCancel={() => setActiveId(null)}
    >
      <div className="grid auto-cols-[minmax(16rem,1fr)] grid-flow-col gap-3 overflow-x-auto pb-2">
        {statuses.map((status) => (
          <Column key={status} status={status} jobs={groups[status]} />
        ))}
      </div>
      <DragOverlay dropAnimation={null}>
        {active ? <CardBody job={active} overlay /> : null}
      </DragOverlay>
    </DndContext>
  );
}

function Column({ status, jobs }: { status: JobStatus; jobs: JobSummary[] }) {
  const { setNodeRef, isOver } = useDroppable({ id: status });
  return (
    <section
      ref={setNodeRef}
      aria-label={`${STATUS_LABELS[status]}, ${jobs.length} ${jobs.length === 1 ? "job" : "jobs"}`}
      className={cn(
        "flex min-h-48 flex-col gap-2 rounded-lg border bg-muted/40 p-2 transition-colors",
        isOver && "border-primary bg-primary/5",
      )}
    >
      <h2 className="flex items-center justify-between px-1 text-sm font-medium">
        {STATUS_LABELS[status]}
        <span className="text-xs tabular-nums text-muted-foreground">{jobs.length}</span>
      </h2>
      {jobs.map((job) => (
        <JobCard key={job.id} job={job} />
      ))}
      {jobs.length === 0 && (
        <p className="px-1 py-4 text-center text-xs text-muted-foreground">Drop a job here</p>
      )}
    </section>
  );
}

function JobCard({ job }: { job: JobSummary }) {
  const { setNodeRef, setActivatorNodeRef, listeners, attributes, isDragging } = useDraggable({
    id: job.id,
  });
  // Pointer drags start anywhere on the card except on its links and dropdown; keyboard drags
  // start from the grip button, so Enter/Space on a link or the dropdown keep their meaning.
  const onPointerDown = (event: PointerEvent<HTMLElement>) => {
    const control = (event.target as HTMLElement).closest("a, button, [role=combobox]");
    if (control && !control.hasAttribute("data-drag-handle")) return;
    listeners?.onPointerDown?.(event);
  };
  return (
    <div
      ref={setNodeRef}
      onPointerDown={onPointerDown}
      className={cn("touch-none", isDragging && "opacity-40")}
    >
      <CardBody
        job={job}
        handle={
          <button
            ref={setActivatorNodeRef}
            type="button"
            data-drag-handle
            {...attributes}
            onKeyDown={(event) => listeners?.onKeyDown?.(event)}
            aria-label={`Move ${job.title} at ${job.company}`}
            className="-ml-1 cursor-grab rounded text-muted-foreground hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none active:cursor-grabbing"
          >
            <GripVerticalIcon className="size-4" />
          </button>
        }
      />
    </div>
  );
}

/** The card's content; also rendered (without controls) in the drag overlay. */
function CardBody({
  job,
  handle,
  overlay = false,
}: {
  job: JobSummary;
  handle?: ReactNode;
  overlay?: boolean;
}) {
  const label = `${job.title} at ${job.company}`;
  return (
    <article
      className={cn(
        "flex flex-col gap-2 rounded-md border bg-card p-3 text-card-foreground shadow-xs",
        overlay ? "cursor-grabbing shadow-lg" : "cursor-grab",
      )}
    >
      <div className="flex items-start gap-1.5">
        {overlay ? (
          <GripVerticalIcon className="-ml-1 size-4 shrink-0 text-muted-foreground" />
        ) : (
          handle
        )}
        <div className="min-w-0 flex-1">
          <Link
            href={`/jobs/${job.id}`}
            className="line-clamp-2 text-sm font-medium hover:underline"
            tabIndex={overlay ? -1 : undefined}
          >
            {job.title}
          </Link>
          <p className="flex items-center gap-1 truncate text-xs text-muted-foreground">
            {job.company}
            {job.url && !overlay && (
              <a
                href={job.url}
                target="_blank"
                rel="noreferrer"
                className="hover:text-foreground"
                aria-label={`Open the posting for ${label}`}
              >
                <ExternalLinkIcon className="size-3" />
              </a>
            )}
          </p>
        </div>
      </div>
      <div className="flex items-center justify-between gap-2">
        {overlay ? (
          <span className="text-xs text-muted-foreground">{STATUS_LABELS[job.status]}</span>
        ) : (
          <StatusSelect id={job.id} status={job.status} label={label} className="h-7 w-auto" />
        )}
        <div className="flex items-center gap-2 text-xs text-muted-foreground">
          <span title="Last updated">{formatDate(job.updated_at)}</span>
          {overlay ? null : <ScoreLink job={job} />}
        </div>
      </div>
    </article>
  );
}

/** The pointer's column while dragging with a mouse; the overlapping one for keyboard drags. */
const columnCollision: CollisionDetection = (args) => {
  const hits = pointerWithin(args);
  return hits.length > 0 ? hits : rectIntersection(args);
};

/** Left/Right jump a keyboard-dragged card to the centre of the neighbouring column. */
const columnCoordinates: KeyboardCoordinateGetter = (event, { currentCoordinates, context }) => {
  const step =
    event.code === KeyboardCode.Right ? 1 : event.code === KeyboardCode.Left ? -1 : undefined;
  const current = context.collisionRect;
  if (step === undefined || !current) return undefined;
  event.preventDefault();
  const center = current.left + current.width / 2;
  const columns = [...context.droppableRects.values()].sort((a, b) => a.left - b.left);
  const target =
    step > 0
      ? columns.find((rect) => rect.left > center)
      : columns.findLast((rect) => rect.left + rect.width < center);
  if (!target) return currentCoordinates;
  return { x: currentCoordinates.x + target.left + target.width / 2 - center, y: currentCoordinates.y };
};
