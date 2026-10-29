"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { api, call, type Schemas } from "./client";

export type DocumentKind = Schemas["DocumentOut"]["kind"];
export type JobCreate = Schemas["JobCreate"];

const keys = {
  documents: ["documents"] as const,
  jobs: ["jobs"] as const,
  job: (id: number) => ["jobs", id] as const,
};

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
