import type {
  ExperimentalOptions,
  ExportResponse,
  HealthStatus,
  JobProgressEvent,
  JobSummary,
  MeshPayload,
  ModelInfo,
  SlotName,
  UploadValidationResponse,
  WeightsPayload,
  WorkflowInfo,
} from "../types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const text = await res.text();
    let msg = text;
    try {
      const parsed = JSON.parse(text);
      msg = parsed.detail || parsed.message || text;
    } catch {
      // plain text fallback
    }
    throw new Error(msg || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getHealth: () => requestJson<HealthStatus>("/api/health"),

  getModels: () => requestJson<ModelInfo[]>("/api/models"),

  downloadModel: (modelId: string, force = false) =>
    requestJson<{
      model_id: string;
      status: string;
      message: string;
      downloaded_files: string[];
      manual_instructions: Array<Record<string, string>>;
    }>(`/api/models/${encodeURIComponent(modelId)}/download`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ force }),
    }),

  getWorkflows: () =>
    requestJson<{
      workflows: WorkflowInfo[];
      experimental_options: ExperimentalOptions;
    }>("/api/workflows"),

  uploadFiles: async (
    files: Partial<Record<SlotName, File>>,
    existingUploadId?: string | null,
    photos: File[] = [],
    replacePhoto?: string
  ): Promise<UploadValidationResponse> => {
    const fd = new FormData();
    if (existingUploadId) {
      fd.append("upload_id", existingUploadId);
    }
    for (const photo of photos) fd.append("photos", photo);
    if (replacePhoto) fd.append("replace_photo", replacePhoto);
    for (const [slot, file] of Object.entries(files)) {
      if (file) {
        fd.append(slot, file);
      }
    }
    return requestJson<UploadValidationResponse>("/api/uploads", {
      method: "POST",
      body: fd,
    });
  },

  deleteUpload: (uploadId: string) =>
    requestJson<{ deleted: boolean }>(`/api/uploads/${encodeURIComponent(uploadId)}`, {
      method: "DELETE",
    }),

  startReconstruction: (payload: {
    upload_id: string;
    workflow_id: string;
    backbone_id?: string | null;
    fitting_id?: string | null;
    texture_resolution?: number;
    max_input_images?: number;
    allow_baseline_fallback?: boolean;
    settings?: Record<string, number | boolean>;
  }) =>
    requestJson<JobSummary>("/api/reconstruct", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  createSampleDemo: () =>
    requestJson<JobSummary>("/api/demo/sample", { method: "POST" }),

  getJob: (jobId: string) => requestJson<JobSummary>(`/api/jobs/${encodeURIComponent(jobId)}`),

  cancelJob: (jobId: string) =>
    requestJson<{ cancelled: boolean }>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: "POST",
    }),

  getJobMesh: (jobId: string) =>
    requestJson<MeshPayload>(`/api/jobs/${encodeURIComponent(jobId)}/mesh`),

  getJobWeights: (jobId: string) =>
    requestJson<WeightsPayload>(`/api/jobs/${encodeURIComponent(jobId)}/weights`),

  subscribeJobProgress: (
    jobId: string,
    onEvent: (evt: JobProgressEvent) => void,
    onError: (err: unknown) => void
  ) => {
    const es = new EventSource(`/api/jobs/${encodeURIComponent(jobId)}/progress`);
    es.addEventListener("progress", (msg) => {
      try {
        const parsed = JSON.parse((msg as MessageEvent).data) as JobProgressEvent;
        onEvent(parsed);
        if (parsed.status === "completed" || parsed.status === "failed" || parsed.status === "cancelled") {
          es.close();
        }
      } catch (e) {
        onError(e);
      }
    });
    es.onerror = (err) => {
      onError(err);
    };
    return () => es.close();
  },

  exportJob: (
    jobId: string,
    payload: {
      changes: Record<string, number>;
      calibrated?: boolean;
      custom_ipd_mm?: number | null;
      view_snapshots_base64?: Record<string, string>;
    }
  ) =>
    requestJson<ExportResponse>(`/api/export/${encodeURIComponent(jobId)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  deleteJobData: (jobId: string) =>
    requestJson<{ deleted: boolean; upload_link_known?: boolean }>(`/api/jobs/${encodeURIComponent(jobId)}`, {
      method: "DELETE",
    }),
};
