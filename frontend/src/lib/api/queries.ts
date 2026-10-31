"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { api, call, type Schemas } from "./client";

export type DocumentKind = Schemas["DocumentOut"]["kind"];
export type JobCreate = Schemas["JobCreate"];
export type JobStatus = Schemas["JobSummary"]["status"];
export const JOB_STATUSES: JobStatus[] = ["saved", "applied", "interviewing", "offer", "rejected"];
export type FitAnalysis = Schemas["FitAnalysisOut"];
export type RequirementMatch = Schemas["RequirementMatchOut"];

const keys = {
  documents: ["documents"] as const,
  jobs: ["jobs"] as const,
  job: (id: number) => ["jobs", id] as const,
  // Under the job's key, so removing the job's queries removes these too.
  analyses: (jobId: number) => ["jobs", jobId, "analyses"] as const,
  analysis: (jobId: number, analysisId: number) =>
    ["jobs", jobId, "analyses", analysisId] as const,
};

export const analyzeMutationKey = (jobId: number) => ["analyze", jobId] as const;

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
      return queryClient.invalidateQueries({ queryKey: keys.jobs, exact: true });
    },
  });
}

export function useUpdateJobStatus() {
  const queryClient = useQueryClient();
  type Job = Schemas["JobSummary"];
  return useMutation({
    mutationFn: async ({ id, status }: { id: number; status: JobStatus }) =>
      (
        await call(() =>
          api.PATCH("/jobs/{job_id}", { params: { path: { job_id: id } }, body: { status } }),
        )
      ).data,
    // Optimistic: the list shows the new status at once and rolls back if the request fails.
    onMutate: async ({ id, status }) => {
      await queryClient.cancelQueries({ queryKey: keys.jobs, exact: true });
      const previous = queryClient.getQueryData<Job[]>(keys.jobs);
      queryClient.setQueryData<Job[]>(keys.jobs, (jobs) =>
        jobs?.map((job) => (job.id === id ? { ...job, status } : job)),
      );
      return { previous };
    },
    onError: (_, __, context) => {
      if (context?.previous) queryClient.setQueryData(keys.jobs, context.previous);
    },
    onSuccess: (updated) => {
      queryClient.setQueryData<Job[]>(keys.jobs, (jobs) =>
        jobs?.map((job) => (job.id === updated.id ? updated : job)),
      );
      return queryClient.invalidateQueries({ queryKey: keys.job(updated.id), exact: true });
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
      return queryClient.invalidateQueries({ queryKey: keys.analyses(jobId), exact: true });
    },
  });
}
