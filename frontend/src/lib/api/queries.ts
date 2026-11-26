"use client";

import {
  type QueryClient,
  useMutation,
  useMutationState,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query";

import type { JobStatus } from "@/lib/jobs";

import { api, call, type Schemas } from "./client";

export type DocumentKind = Schemas["DocumentOut"]["kind"];
export type JobCreate = Schemas["JobCreate"];
export type FitAnalysis = Schemas["FitAnalysisOut"];
export type RequirementMatch = Schemas["RequirementMatchOut"];
export type GeneratedDoc = Schemas["GeneratedDocOut"];
export type GeneratedKind = GeneratedDoc["kind"];
export type Claim = Schemas["ClaimOut"];
export type ClaimVerdict = Claim["verdict"];
export type Interview = Schemas["InterviewOut"];
export type InterviewSummary = Schemas["InterviewSummary"];
export type InterviewTurn = Schemas["TurnOut"];
export type TurnEvaluation = Schemas["TurnEvaluationOut"];
export type WeaknessTag = TurnEvaluation["weakness_tags"][number];
export type WeaknessDashboard = Schemas["WeaknessDashboard"];
export type WeaknessTagStat = Schemas["WeaknessTagStat"];
export type SessionTrend = Schemas["SessionTrend"];
export type Account = Schemas["AccountOut"];

const keys = {
  documents: ["documents"] as const,
  jobs: ["jobs"] as const,
  job: (id: number) => ["jobs", id] as const,
  // Under the job's key, so removing the job's queries removes these too.
  analyses: (jobId: number) => ["jobs", jobId, "analyses"] as const,
  analysis: (jobId: number, analysisId: number) =>
    ["jobs", jobId, "analyses", analysisId] as const,
  generatedList: (jobId: number, kind: GeneratedKind) =>
    ["jobs", jobId, "generated", kind] as const,
  generatedDoc: (jobId: number, docId: number) =>
    ["jobs", jobId, "generated", "doc", docId] as const,
  interviews: (jobId: number) => ["jobs", jobId, "interviews"] as const,
  interview: (id: number) => ["interviews", id] as const,
  // Every N shares the prefix, so one invalidation covers them all.
  weaknesses: ["weaknesses"] as const,
  weaknessesFor: (sessions: number) => ["weaknesses", sessions] as const,
  account: ["account"] as const,
};

export const analyzeMutationKey = (jobId: number) => ["analyze", jobId] as const;
export const startInterviewMutationKey = (jobId: number) => ["interview", jobId] as const;
export const generateMutationKey = (jobId: number, kind: GeneratedKind) =>
  ["generate", jobId, kind] as const;

export function useDocuments() {
  return useQuery({
    queryKey: keys.documents,
    queryFn: async () => (await call(() => api.GET("/documents"))).data,
  });
}

export function useUploadDocument() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: async ({ file, kind }: { file: File; kind: DocumentKind }) => {
      const { data } = await call(() =>
        api.POST("/documents", {
          // The schema types the file as a string; the serializer sends the real File.
          body: { file: file as unknown as string, kind },
          bodySerializer: (body) => {
            const form = new FormData();
            form.append("file", file);
            form.append("kind", body.kind);
            return form;
          },
        }),
      );
      return data;
    },
    onSuccess: () => queryClient.invalidateQueries({ queryKey: keys.documents }),
  });
}

export function useEmbedDocument() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: async (id: number) =>
      (
        await call(() =>
          api.POST("/documents/{document_id}/embed", { params: { path: { document_id: id } } }),
        )
      ).data,
    // Partial progress is kept on failure, so refresh the counts either way.
    onSettled: () => queryClient.invalidateQueries({ queryKey: keys.documents }),
  });
}

export function useDeleteDocument() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: async (id: number) =>
      call(() => api.DELETE("/documents/{document_id}", { params: { path: { document_id: id } } })),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: keys.documents }),
  });
}

export function useJobs() {
  return useQuery({
    queryKey: keys.jobs,
    queryFn: async () => (await call(() => api.GET("/jobs"))).data,
  });
}

export function useJob(id: number) {
  return useQuery({
    queryKey: keys.job(id),
    queryFn: async () =>
      (await call(() => api.GET("/jobs/{job_id}", { params: { path: { job_id: id } } }))).data,
    enabled: Number.isInteger(id) && id > 0,
  });
}

export function useCreateJob() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: async (body: JobCreate) => (await call(() => api.POST("/jobs", { body }))).data,
    onSuccess: (job) => {
      queryClient.setQueryData(keys.job(job.id), job);
      return queryClient.invalidateQueries({ queryKey: keys.jobs, exact: true });
    },
  });
}

export function useDeleteJob() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: async (id: number) =>
      call(() => api.DELETE("/jobs/{job_id}", { params: { path: { job_id: id } } })),
    onSuccess: (_, id) => {
      queryClient.removeQueries({ queryKey: keys.job(id) });
      // Its interview sessions go with it.
      queryClient.invalidateQueries({ queryKey: keys.weaknesses });
      return queryClient.invalidateQueries({ queryKey: keys.jobs, exact: true });
    },
  });
}

export function useUpdateJobStatus() {
  const queryClient = useQueryClient();
  type Job = Schemas["JobSummary"];
  type JobDetail = Schemas["JobOut"];
  return useMutation({
    mutationFn: async ({ id, status }: { id: number; status: JobStatus }) =>
      (
        await call(() =>
          api.PATCH("/jobs/{job_id}", { params: { path: { job_id: id } }, body: { status } }),
        )
      ).data,
    // Optimistic: the list (and the job page, if cached) show the new status at once and roll
    // back if the request fails. The local updated_at moves the card to the top of its column
    // until the server's value replaces it.
    onMutate: async ({ id, status }) => {
      await Promise.all([
        queryClient.cancelQueries({ queryKey: keys.jobs, exact: true }),
        queryClient.cancelQueries({ queryKey: keys.job(id), exact: true }),
      ]);
      const previous = queryClient.getQueryData<Job[]>(keys.jobs);
      const previousJob = queryClient.getQueryData<JobDetail>(keys.job(id));
      const updated_at = new Date().toISOString();
      queryClient.setQueryData<Job[]>(keys.jobs, (jobs) =>
        jobs?.map((job) => (job.id === id ? { ...job, status, updated_at } : job)),
      );
      queryClient.setQueryData<JobDetail>(keys.job(id), (job) =>
        job ? { ...job, status, updated_at } : job,
      );
      return { previous, previousJob };
    },
    onError: (_, { id }, context) => {
      if (context?.previous) queryClient.setQueryData(keys.jobs, context.previous);
      if (context?.previousJob) queryClient.setQueryData(keys.job(id), context.previousJob);
    },
    onSuccess: (updated) => {
      queryClient.setQueryData<Job[]>(keys.jobs, (jobs) =>
        jobs?.map((job) => (job.id === updated.id ? updated : job)),
      );
      queryClient.setQueryData<JobDetail>(keys.job(updated.id), (job) =>
        job ? { ...job, status: updated.status, updated_at: updated.updated_at } : job,
      );
    },
  });
}

export function useAnalyses(jobId: number) {
  return useQuery({
    queryKey: keys.analyses(jobId),
    queryFn: async () =>
      (
        await call(() =>
          api.GET("/jobs/{job_id}/analyses", { params: { path: { job_id: jobId } } }),
        )
      ).data,
  });
}

export function useAnalysis(jobId: number, analysisId: number | undefined) {
  return useQuery({
    queryKey: keys.analysis(jobId, analysisId ?? 0),
    queryFn: async () =>
      (
        await call(() =>
          api.GET("/jobs/{job_id}/analyses/{analysis_id}", {
            params: { path: { job_id: jobId, analysis_id: analysisId! } },
          }),
        )
      ).data,
    enabled: analysisId !== undefined,
  });
}

export function useAnalyzeJob(jobId: number) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationKey: analyzeMutationKey(jobId),
    mutationFn: async () =>
      (
        await call(() =>
          api.POST("/jobs/{job_id}/analyze", { params: { path: { job_id: jobId } } }),
        )
      ).data,
    // Here rather than in mutate()'s options, which only run while the page still observes the
    // mutation: the result is cached even if the user left before the request finished.
    onSuccess: (analysis) => {
      queryClient.setQueryData(keys.analysis(jobId, analysis.id), analysis);
      // The tracker shows each job's latest score.
      return Promise.all([
        queryClient.invalidateQueries({ queryKey: keys.analyses(jobId), exact: true }),
        queryClient.invalidateQueries({ queryKey: keys.jobs, exact: true }),
      ]);
    },
  });
}

export function useGeneratedDocs(jobId: number, kind: GeneratedKind) {
  return useQuery({
    queryKey: keys.generatedList(jobId, kind),
    queryFn: async () =>
      (
        await call(() =>
          api.GET("/jobs/{job_id}/generated", {
            params: { path: { job_id: jobId }, query: { kind } },
          }),
        )
      ).data,
  });
}

export function useGeneratedDoc(jobId: number, docId: number | undefined) {
  return useQuery({
    queryKey: keys.generatedDoc(jobId, docId ?? 0),
    queryFn: async () =>
      (
        await call(() =>
          api.GET("/jobs/{job_id}/generated/{doc_id}", {
            params: { path: { job_id: jobId, doc_id: docId! } },
          }),
        )
      ).data,
    enabled: docId !== undefined,
  });
}

export function useGenerateDocument(jobId: number, kind: GeneratedKind) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationKey: generateMutationKey(jobId, kind),
    mutationFn: async () =>
      (
        await call(() =>
          api.POST("/jobs/{job_id}/generated", {
            params: { path: { job_id: jobId } },
            body: { kind },
          }),
        )
      ).data,
    // In the hook (not mutate()'s options) so the result is cached even if the user left.
    onSuccess: (doc) => {
      queryClient.setQueryData(keys.generatedDoc(jobId, doc.id), doc);
      return queryClient.invalidateQueries({
        queryKey: keys.generatedList(jobId, kind),
        exact: true,
      });
    },
  });
}

export function useDeleteGeneratedDoc(jobId: number, kind: GeneratedKind) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (docId: number) =>
      call(() =>
        api.DELETE("/jobs/{job_id}/generated/{doc_id}", {
          params: { path: { job_id: jobId, doc_id: docId } },
        }),
      ),
    onSuccess: (_, docId) => {
      queryClient.removeQueries({ queryKey: keys.generatedDoc(jobId, docId) });
      return queryClient.invalidateQueries({
        queryKey: keys.generatedList(jobId, kind),
        exact: true,
      });
    },
  });
}

export function useInterviews(jobId: number) {
  return useQuery({
    queryKey: keys.interviews(jobId),
    queryFn: async () =>
      (
        await call(() =>
          api.GET("/jobs/{job_id}/interviews", { params: { path: { job_id: jobId } } }),
        )
      ).data,
  });
}

export function useInterview(id: number) {
  return useQuery({
    queryKey: keys.interview(id),
    queryFn: async () =>
      (
        await call(() =>
          api.GET("/interviews/{session_id}", { params: { path: { session_id: id } } }),
        )
      ).data,
    enabled: Number.isInteger(id) && id > 0,
  });
}

export function useStartInterview(jobId: number) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationKey: startInterviewMutationKey(jobId),
    mutationFn: async (questionCount: number) =>
      (
        await call(() =>
          api.POST("/jobs/{job_id}/interviews", {
            params: { path: { job_id: jobId } },
            body: { question_count: questionCount },
          }),
        )
      ).data,
    // In the hook (not mutate()'s options) so the result is cached even if the user left.
    onSuccess: (interview) => {
      queryClient.setQueryData(keys.interview(interview.id), interview);
      return queryClient.invalidateQueries({ queryKey: keys.interviews(jobId), exact: true });
    },
  });
}

/** Put a turn returned by the API into its cached session and recount the progress. */
function putTurn(queryClient: QueryClient, interviewId: number, turn: InterviewTurn) {
  queryClient.setQueryData<Interview>(keys.interview(interviewId), (interview) => {
    if (!interview) return interview;
    const turns = interview.turns.map((t) => (t.id === turn.id ? turn : t));
    const scores = turns.flatMap((t) => (t.evaluation ? [t.evaluation.overall] : []));
    return {
      ...interview,
      turns,
      answered_count: turns.filter((t) => t.answer !== null).length,
      evaluated_count: scores.length,
      average_score: scores.length
        ? Math.round((scores.reduce((a, b) => a + b, 0) / scores.length) * 10) / 10
        : null,
    };
  });
}

export function useAnswerTurn(interviewId: number, jobId: number) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: async ({ turnId, answer }: { turnId: number; answer: string }) =>
      (
        await call(() =>
          api.PATCH("/interviews/{session_id}/turns/{turn_id}", {
            params: { path: { session_id: interviewId, turn_id: turnId } },
            body: { answer },
          }),
        )
      ).data,
    onSuccess: (turn) => {
      // A changed answer comes back without its old evaluation.
      putTurn(queryClient, interviewId, turn);
      queryClient.invalidateQueries({ queryKey: keys.weaknesses });
      // The job page lists each session's progress.
      return queryClient.invalidateQueries({ queryKey: keys.interviews(jobId), exact: true });
    },
  });
}

export const evaluateMutationKey = (interviewId: number) =>
  ["interviews", interviewId, "evaluate"] as const;

/** Ask the coach to score a saved answer (synchronous, several seconds). */
export function useEvaluateTurn(interviewId: number, jobId: number) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationKey: evaluateMutationKey(interviewId),
    mutationFn: async (turnId: number) =>
      (
        await call(() =>
          api.POST("/interviews/{session_id}/turns/{turn_id}/evaluate", {
            params: { path: { session_id: interviewId, turn_id: turnId } },
          }),
        )
      ).data,
    // In the hook (not mutate()'s options) so the result lands even if the user left.
    onSuccess: (turn) => {
      putTurn(queryClient, interviewId, turn);
      queryClient.invalidateQueries({ queryKey: keys.weaknesses });
      return queryClient.invalidateQueries({ queryKey: keys.interviews(jobId), exact: true });
    },
  });
}

/** Turn id → when its evaluation started, for every evaluation of this session in flight
 * (also ones started before the page was left and reopened). */
export function usePendingEvaluations(interviewId: number): Map<number, number> {
  const pending = useMutationState({
    filters: { mutationKey: evaluateMutationKey(interviewId), status: "pending" },
    select: (m) => [m.state.variables as number, m.state.submittedAt] as const,
  });
  return new Map(pending);
}

export function useDeleteInterview(jobId: number) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (id: number) =>
      call(() =>
        api.DELETE("/interviews/{session_id}", { params: { path: { session_id: id } } }),
      ),
    onSuccess: (_, id) => {
      queryClient.removeQueries({ queryKey: keys.interview(id) });
      queryClient.invalidateQueries({ queryKey: keys.weaknesses });
      return queryClient.invalidateQueries({ queryKey: keys.interviews(jobId), exact: true });
    },
  });
}

/** Weakness tags and scores across every evaluated answer, with a trend over the last
 * `sessions` interview sessions. */
export function useWeaknesses(sessions: number) {
  return useQuery({
    queryKey: keys.weaknessesFor(sessions),
    queryFn: async () =>
      (await call(() => api.GET("/weaknesses", { params: { query: { sessions } } }))).data,
  });
}

/** The account's tier, today's AI spend against its cap, and its document/job counts. */
export function useAccount() {
  return useQuery({
    queryKey: keys.account,
    queryFn: async () => (await call(() => api.GET("/me"))).data,
  });
}

/** Deletes the account and all of its data; the caller signs out and reloads. */
export function useDeleteAccount() {
  return useMutation({
    mutationFn: async () => call(() => api.DELETE("/me")),
  });
}
