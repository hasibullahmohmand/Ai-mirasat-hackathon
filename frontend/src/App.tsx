import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  Cpu,
  Globe,
  HardDrive,
  Moon,
  Play,
  ShieldCheck,
  Sliders,
  Sun,
  UploadCloud,
  X,
} from "lucide-react";
import { CameraControls } from "./components/CameraControls/CameraControls";
import { ComparisonViewer } from "./components/ComparisonViewer/ComparisonViewer";
import { ExportPanel } from "./components/ExportPanel/ExportPanel";
import { Heatmap } from "./components/Heatmap/Heatmap";
import { Measurements } from "./components/Measurements/Measurements";
import { ModelManager } from "./components/ModelManager/ModelManager";
import { ModelSelector } from "./components/ModelSelector/ModelSelector";
import { NoseSliders } from "./components/NoseSliders/NoseSliders";
import { ProgressPanel } from "./components/ProgressPanel/ProgressPanel";
import { UploadPanel } from "./components/UploadPanel/UploadPanel";
import type { CaptureHooks } from "./components/Viewer3D/HeadMeshCanvas";
import { api } from "./services/api";
import { useAppStore } from "./stores/useAppStore";
import type { CameraPresetId } from "./types";
import { t } from "./utils/i18n";
import { buildLandmarkIndexMap, computeLiveMeasurements, scaleNoseWeights, validCustomIpd } from "./utils/measurements";
import { applyNoseDeformationClient } from "./utils/noseDeformation";

export function App() {
  const {
    language,
    theme,
    activeStage,
    health,
    models,
    uploadSession,
    uploading,
    selectedWorkflowId,
    customBackboneId,
    customFittingId,
    textureResolution,
    allowBaselineFallback,
    workflows,
    workflowSettings,
    meshPayload,
    weightsPayload,
    sliders,
    isFullscreen,
    customIpdMm,
    licensesModalOpen,
    setLanguage,
    setTheme,
    setActiveStage,
    setHealth,
    setModels,
    setWorkflowsData,
    setModelManagerOpen,
    setLicensesModalOpen,
    setActiveJobId,
    setJobProgress,
    setStudioData,
  } = useAppStore();

  const [startingRecon, setStartingRecon] = useState(false);
  const [sampleLoading, setSampleLoading] = useState(false);
  const [rightTab, setRightTab] = useState<"tools" | "metrics" | "export">("tools");
  const sseCleanupRef = useRef<(() => void) | null>(null);

  const captureAfterRef = useRef<CaptureHooks | null>(null);
  const captureBeforeRef = useRef<CaptureHooks | null>(null);

  // Initial catalog & health load
  useEffect(() => {
    let active = true;
    const loadAll = async () => {
      try {
        const [h, m, wf] = await Promise.all([api.getHealth(), api.getModels(), api.getWorkflows()]);
        if (!active) return;
        setHealth(h);
        setModels(m);
        setWorkflowsData(wf.workflows, wf.experimental_options);
      } catch {
        // Backend may still be starting
      }
    };
    void loadAll();
    return () => {
      active = false;
      sseCleanupRef.current?.();
    };
  }, [setHealth, setModels, setWorkflowsData]);

  const uncalibratedPositions = useMemo(
    () => (meshPayload ? new Float32Array(meshPayload.positions) : null),
    [meshPayload]
  );
  const landmarkMap = useMemo(
    () => (meshPayload && uncalibratedPositions ? buildLandmarkIndexMap(meshPayload, uncalibratedPositions) : null),
    [meshPayload, uncalibratedPositions]
  );
  const ipd = validCustomIpd(customIpdMm);
  const scaleFactor = ipd === null ? 1 : ipd / (meshPayload?.metadata.scale?.ipd_assumed_mm ?? 63);
  const basePositions = useMemo(
    () => scaleFactor === 1 ? uncalibratedPositions : uncalibratedPositions?.map((value) => value * scaleFactor) ?? null,
    [uncalibratedPositions, scaleFactor]
  );
  const calibratedWeights = useMemo(
    () => weightsPayload && scaleNoseWeights(weightsPayload, scaleFactor),
    [weightsPayload, scaleFactor]
  );

  const deformResult = useMemo(() => {
    if (!basePositions || !calibratedWeights) return null;
    return applyNoseDeformationClient(basePositions, calibratedWeights, sliders);
  }, [basePositions, calibratedWeights, sliders]);

  const liveMeasurements = useMemo(() => {
    if (!basePositions || !deformResult || !landmarkMap) return null;
    return computeLiveMeasurements(basePositions, deformResult.positions, landmarkMap, deformResult.maxDisplacementMm);
  }, [basePositions, deformResult, landmarkMap]);

  const loadCompletedJob = async (jobId: string) => {
    const [mesh, weights] = await Promise.all([api.getJobMesh(jobId), api.getJobWeights(jobId)]);
    setStudioData(mesh, weights);
    void api
      .getWorkflows()
      .then((wf) => setWorkflowsData(wf.workflows, wf.experimental_options))
      .catch(() => {});
  };

  // Only send overrides the selected workflow still declares (stale keys would be rejected by the API).
  const settingsForRequest = (workflowId: string) => {
    const specs = workflows.find((w) => w.id === workflowId)?.settings ?? [];
    const overrides = workflowSettings[workflowId] ?? {};
    return Object.fromEntries(Object.entries(overrides).filter(([k]) => specs.some((s) => s.key === k)));
  };

  const handleStartReconstruction = async () => {
    if (!uploadSession?.upload_id) return;
    setStartingRecon(true);
    sseCleanupRef.current?.();
    try {
      const job = await api.startReconstruction({
        upload_id: uploadSession.upload_id,
        workflow_id: selectedWorkflowId,
        backbone_id: selectedWorkflowId === "custom_experimental" ? customBackboneId : undefined,
        fitting_id: selectedWorkflowId === "custom_experimental" ? customFittingId : undefined,
        texture_resolution: textureResolution,
        allow_baseline_fallback: allowBaselineFallback,
        settings: settingsForRequest(selectedWorkflowId),
      });
      setActiveJobId(job.job_id);
      setJobProgress({
        job_id: job.job_id,
        status: job.status,
        stage: job.stage,
        stage_label_en: "Starting reconstruction...",
        stage_label_tr: "Rekonstrüksiyon başlatılıyor...",
        progress: job.progress,
        elapsed_sec: job.elapsed_sec,
        estimated_remaining_sec: null,
        peak_gpu_memory_mb: job.peak_gpu_memory_mb,
        error: null,
        missing_dependencies: [],
      });
      setActiveStage("processing");

      let unreachableSince: number | null = null;
      const failJob = (status: "failed" | "cancelled", error: string) => {
        const prev = useAppStore.getState().jobProgress;
        setJobProgress({
          ...(prev ?? {
            job_id: job.job_id, stage: "error", stage_label_en: "", stage_label_tr: "", progress: 0,
            elapsed_sec: 0, estimated_remaining_sec: null, peak_gpu_memory_mb: 0, missing_dependencies: [],
          }),
          status,
          stage: "error",
          stage_label_en: "Reconstruction failed",
          stage_label_tr: "Rekonstrüksiyon başarısız",
          error,
        });
      };
      sseCleanupRef.current = api.subscribeJobProgress(
        job.job_id,
        (evt) => {
          setJobProgress(evt);
          if (evt.status === "completed") {
            void loadCompletedJob(job.job_id);
          }
        },
        () => {
          // The live stream dropped (backend restarted, crashed or a proxy timed out): ask for the real state.
          void api
            .getJob(job.job_id)
            .then((st) => {
              unreachableSince = null;
              if (st.status === "completed") {
                void loadCompletedJob(job.job_id);
              } else if (st.status === "failed" || st.status === "cancelled") {
                sseCleanupRef.current?.();
                failJob(st.status, st.error ?? "Reconstruction was interrupted.");
              }
            })
            .catch(() => {
              unreachableSince ??= Date.now();
              if (Date.now() - unreachableSince > 10_000) {
                sseCleanupRef.current?.();
                failJob(
                  "failed",
                  "Backend unreachable: the server stopped (for example out of memory) and the job was interrupted. " +
                    "It restarts automatically; please start the reconstruction again.",
                );
              }
            });
        }
      );
    } finally {
      setStartingRecon(false);
    }
  };

  const handleTrySample = async () => {
    setSampleLoading(true);
    try {
      const job = await api.createSampleDemo();
      setActiveJobId(job.job_id);
      setJobProgress({
        job_id: job.job_id,
        status: "completed",
        stage: "glb_export",
        stage_label_en: "Sample 3D head ready",
        stage_label_tr: "Örnek 3D kafa hazır",
        progress: 100,
        elapsed_sec: job.total_processing_time_sec ?? 0.5,
        estimated_remaining_sec: 0,
        peak_gpu_memory_mb: 0,
        error: null,
        missing_dependencies: [],
      });
      await loadCompletedJob(job.job_id);
    } finally {
      setSampleLoading(false);
    }
  };

  return (
    <div className="min-h-screen flex flex-col bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      {/* Top Clinical Navigation Bar */}
      <header className="sticky top-0 z-30 border-b border-[var(--border-subtle)] bg-[var(--bg-surface)]/95 backdrop-blur-sm px-4 py-2.5">
        <div className="max-w-[1600px] mx-auto flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-[var(--color-primary)]/15 border border-[var(--color-primary)]/40 flex items-center justify-center text-[var(--color-primary-bright)]">
              <Activity className="w-5 h-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-tight text-[var(--text-primary)]">
                  {t(language, "appTitle")}
                </h1>
                <span className="hidden sm:inline-block rounded-full bg-cyan-500/15 border border-cyan-500/30 px-2 py-0.5 text-[10px] font-semibold text-cyan-300">
                  Local GPU Studio
                </span>
              </div>
              <p className="text-[11px] text-[var(--text-secondary)] hidden md:block">
                {t(language, "appSubtitle")}
              </p>
            </div>
          </div>

          {/* Workflow Stage Switcher */}
          <nav className="flex items-center gap-1 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-1" aria-label="Workflow steps">
            <button
              type="button"
              onClick={() => setActiveStage("upload")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-medium transition ${
                activeStage === "upload"
                  ? "bg-[var(--color-primary)] text-white"
                  : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
            >
              <UploadCloud className="w-3.5 h-3.5" />
              {t(language, "stepUpload")}
            </button>
            <button
              type="button"
              disabled={!meshPayload}
              onClick={() => setActiveStage("studio")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-medium transition disabled:opacity-40 ${
                activeStage === "studio"
                  ? "bg-[var(--color-primary)] text-white"
                  : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
            >
              <Sliders className="w-3.5 h-3.5" />
              {t(language, "stepStudio")}
            </button>
          </nav>

          {/* Hardware status + Licenses + Theme + TR/EN toggle */}
          <div className="flex items-center gap-2">
            {health && (
              <div className="hidden xl:flex items-center gap-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1 text-[11px] font-mono-tabular text-[var(--text-secondary)]">
                <Cpu className="w-3.5 h-3.5 text-emerald-400" />
                <span>{health.gpu_name ?? "CPU"}</span>
                {health.gpu_vram_total_mb && (
                  <span>({Math.round(health.gpu_vram_total_mb / 1024)} GB)</span>
                )}
              </div>
            )}

            <button
              type="button"
              onClick={() => setModelManagerOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs font-medium text-[var(--text-primary)] hover:border-[var(--color-primary)]"
            >
              <HardDrive className="w-3.5 h-3.5 text-[var(--color-primary-bright)]" />
              <span className="hidden sm:inline">{t(language, "modelManager")}</span>
            </button>

            <button
              type="button"
              onClick={() => setLicensesModalOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs font-medium text-[var(--text-primary)] hover:border-[var(--color-primary)]"
            >
              <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" />
              <span className="hidden sm:inline">{t(language, "licenses")}</span>
            </button>

            <button
              type="button"
              onClick={() => setLanguage(language === "tr" ? "en" : "tr")}
              aria-label="Toggle TR/EN language"
              className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs font-semibold text-[var(--color-primary-bright)]"
            >
              <Globe className="w-3.5 h-3.5" />
              <span>{language.toUpperCase()}</span>
            </button>

            <button
              type="button"
              onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
              aria-label="Toggle light or dark theme"
              className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-1.5 text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            >
              {theme === "dark" ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 flex flex-col">
        {activeStage === "upload" && (
          <div className="max-w-7xl w-full mx-auto p-4 md:p-6 space-y-5">
            <UploadPanel onTrySample={() => void handleTrySample()} sampleLoading={sampleLoading} />
            <ModelSelector onOpenModelManager={() => setModelManagerOpen(true)} />

            <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-5 py-4">
              <p className="text-xs text-[var(--text-secondary)] flex items-center gap-2">
                <ShieldCheck className="w-4 h-4 text-emerald-400 shrink-0" />
                <span>{t(language, "privacyBanner")}</span>
              </p>

              <button
                type="button"
                disabled={uploading || !uploadSession?.valid_for_reconstruction || startingRecon}
                onClick={() => void handleStartReconstruction()}
                className="inline-flex items-center gap-2 rounded-xl bg-[var(--color-accent)] px-5 py-3 text-sm font-semibold text-white shadow-md hover:opacity-95 transition disabled:opacity-40"
              >
                <Play className="w-4 h-4 fill-current" />
                {startingRecon ? "..." : t(language, "startReconstruction")}
              </button>
            </div>
          </div>
        )}

        {activeStage === "processing" && (
          <div className="flex-1 flex items-center justify-center p-4 md:p-8">
            <ProgressPanel />
          </div>
        )}

        {activeStage === "studio" && meshPayload && weightsPayload && basePositions && deformResult && liveMeasurements && (
          <div
            className={`flex-1 grid grid-cols-1 lg:grid-cols-[1fr_390px] xl:grid-cols-[1fr_420px] ${
              isFullscreen ? "fixed inset-0 z-40 bg-[var(--bg-canvas)]" : "min-h-[calc(100vh-58px)]"
            }`}
          >
            {/* Left / Center: Dominant 3D Viewport & Controls */}
            <div className="flex flex-col min-h-[520px] lg:h-[calc(100vh-58px)] border-r border-[var(--border-subtle)]">
              <CameraControls />

              <div className="relative flex-1 min-h-[420px]">
                <ComparisonViewer
                  mesh={meshPayload}
                  weights={weightsPayload}
                  landmarkMap={landmarkMap}
                  basePositions={basePositions}
                  editedPositions={deformResult.positions}
                  displacementsMm={deformResult.displacementsMm}
                  captureHooksRef={captureAfterRef}
                  originalCaptureHooksRef={captureBeforeRef}
                />

                {/* Bottom-right clinical telemetry pill */}
                <div className="pointer-events-none absolute bottom-3 right-3 z-10 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)]/85 backdrop-blur-sm px-3 py-1.5 text-[11px] font-mono-tabular text-[var(--text-secondary)] flex items-center gap-3">
                  <span>{meshPayload.metadata.workflow_name ?? meshPayload.topology_id}</span>
                  <span>·</span>
                  <span>{meshPayload.vertex_count.toLocaleString()} verts</span>
                  {meshPayload.metadata.inference_time_sec !== undefined && (
                    <>
                      <span>·</span>
                      <span className="text-emerald-400">
                        {meshPayload.metadata.inference_time_sec.toFixed(1)}s
                      </span>
                    </>
                  )}
                </div>
              </div>
            </div>

            {/* Right Sidebar: 12 Sliders + Measurements + Heatmap + Exports */}
            <aside className="flex flex-col bg-[var(--bg-surface)] lg:h-[calc(100vh-58px)] overflow-hidden">
              <div className="grid grid-cols-3 border-b border-[var(--border-subtle)] bg-[var(--bg-canvas)]/40 text-xs font-semibold">
                <button
                  type="button"
                  onClick={() => setRightTab("tools")}
                  className={`py-2.5 border-b-2 transition ${
                    rightTab === "tools"
                      ? "border-[var(--color-primary-bright)] text-[var(--color-primary-bright)]"
                      : "border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  {language === "tr" ? "Burun (8)" : "Nose Tools (8)"}
                </button>
                <button
                  type="button"
                  onClick={() => setRightTab("metrics")}
                  className={`py-2.5 border-b-2 transition ${
                    rightTab === "metrics"
                      ? "border-[var(--color-primary-bright)] text-[var(--color-primary-bright)]"
                      : "border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  {language === "tr" ? "Ölçüm & Harita" : "Metrics & Map"}
                </button>
                <button
                  type="button"
                  onClick={() => setRightTab("export")}
                  className={`py-2.5 border-b-2 transition ${
                    rightTab === "export"
                      ? "border-[var(--color-primary-bright)] text-[var(--color-primary-bright)]"
                      : "border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  {language === "tr" ? "Dışa Aktar" : "Export"}
                </button>
              </div>

              <div className="flex-1 overflow-y-auto p-3.5 space-y-4">
                {rightTab === "tools" && (
                  <NoseSliders tools={weightsPayload.tools} warnings={deformResult.warnings} />
                )}
                {rightTab === "metrics" && (
                  <>
                    <Measurements measurements={liveMeasurements} />
                    <Heatmap
                      maxDisplacementMm={deformResult.maxDisplacementMm}
                      meanActiveDisplacementMm={deformResult.meanActiveDisplacementMm}
                    />
                  </>
                )}
                {rightTab === "export" && (
                  <ExportPanel
                    captureHooksRef={captureAfterRef}
                    originalCaptureHooksRef={captureBeforeRef}
                  />
                )}
              </div>
            </aside>
          </div>
        )}
      </main>

      <ModelManager />

      {/* Licenses & Hardware Declaration Modal (Required by Competition Rule 10.3) */}
      {licensesModalOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4"
          role="dialog"
          aria-modal="true"
          aria-label="Model Licenses"
        >
          <div className="max-w-3xl w-full max-h-[85vh] rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] shadow-2xl flex flex-col overflow-hidden">
            <div className="flex items-center justify-between px-5 py-3.5 border-b border-[var(--border-subtle)]">
              <h2 className="text-sm font-semibold text-[var(--text-primary)] flex items-center gap-2">
                <ShieldCheck className="w-4 h-4 text-emerald-400" />
                {language === "tr"
                  ? "Model Lisans Beyanları & Donanım Bilgisi"
                  : "Model License Declarations & Hardware Statement"}
              </h2>
              <button
                type="button"
                onClick={() => setLicensesModalOpen(false)}
                className="rounded-lg p-1 text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                aria-label="Close"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="p-5 overflow-y-auto space-y-3 text-xs">
              {health && (
                <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/60 p-3 font-mono-tabular">
                  Local Hardware: {health.gpu_name ?? "CPU"} · CUDA {health.cuda_version ?? "N/A"} · PyTorch {health.torch_version}
                </div>
              )}
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-[var(--border-subtle)] text-[var(--text-secondary)]">
                    <th className="py-2 pr-3">Model</th>
                    <th className="py-2 pr-3">Provider</th>
                    <th className="py-2 pr-3">License</th>
                    <th className="py-2">Commercial</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-subtle)]/50">
                  {models.map((m) => (
                    <tr key={m.id}>
                      <td className="py-2 pr-3 font-medium text-[var(--text-primary)]">{m.name}</td>
                      <td className="py-2 pr-3 text-[var(--text-secondary)]">{m.provider}</td>
                      <td className="py-2 pr-3 text-[var(--text-secondary)]">{m.license}</td>
                      <td className="py-2">
                        <span
                          className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                            m.commercial_use
                              ? "bg-emerald-500/15 text-emerald-300"
                              : "bg-amber-500/15 text-amber-300"
                          }`}
                        >
                          {m.commercial_use ? "Allowed" : "Research Only"}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
