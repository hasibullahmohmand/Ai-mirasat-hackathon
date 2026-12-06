import React, { useState } from "react";
import { CheckCircle2, Download, ExternalLink, HardDrive, ShieldCheck, X, AlertTriangle } from "lucide-react";
import { api } from "../../services/api";
import { useAppStore } from "../../stores/useAppStore";

export const ModelManager: React.FC = () => {
  const {
    language,
    health,
    models,
    modelManagerOpen,
    setModelManagerOpen,
    setModels,
    setWorkflowsData,
  } = useAppStore();

  const [busyId, setBusyId] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<string | null>(null);

  if (!modelManagerOpen) return null;

  const handleDownload = async (modelId: string) => {
    setBusyId(modelId);
    setFeedback(null);
    try {
      const res = await api.downloadModel(modelId);
      setFeedback(`${modelId}: ${res.message}`);
      const [mList, wfData] = await Promise.all([api.getModels(), api.getWorkflows()]);
      setModels(mList);
      setWorkflowsData(wfData.workflows, wfData.experimental_options);
    } catch (err) {
      setFeedback(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-xs p-4"
      role="dialog"
      aria-modal="true"
      aria-label="Model Manager"
    >
      <div className="w-full max-w-4xl max-h-[88vh] rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] shadow-2xl flex flex-col overflow-hidden">
        <div className="flex items-center justify-between px-5 py-4 border-b border-[var(--border-subtle)]">
          <div>
            <h2 className="text-base font-semibold text-[var(--text-primary)] flex items-center gap-2">
              <HardDrive className="w-5 h-5 text-[var(--color-primary-bright)]" />
              {language === "tr" ? "Merkezi Model Yöneticisi ve Lisanslar" : "Centralized Model Manager & Licenses"}
            </h2>
            {health && (
              <p className="text-xs font-mono-tabular text-[var(--text-secondary)] mt-0.5">
                MODEL_ROOT: {health.model_root} · Free: {health.disk_free_gb} GB
                {health.model_root_using_fallback ? " (fallback)" : ""}
              </p>
            )}
          </div>
          <button
            type="button"
            onClick={() => setModelManagerOpen(false)}
            aria-label="Close"
            className="rounded-lg p-1.5 text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)]"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {health?.model_root_hint && (
          <div className="mx-5 mt-3 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-[11px] text-amber-200 flex items-start gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
            <span>{health.model_root_hint}</span>
          </div>
        )}

        {feedback && (
          <div className="mx-5 mt-3 rounded-lg border border-cyan-500/30 bg-cyan-500/10 px-3 py-2 text-xs text-cyan-200">
            {feedback}
          </div>
        )}

        <div className="flex-1 overflow-y-auto p-5 space-y-3">
          {models.map((m) => (
            <div
              key={m.id}
              className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/60 p-3.5 flex flex-col gap-2"
            >
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div>
                  <div className="flex items-center gap-2 flex-wrap">
                    <h3 className="text-sm font-semibold text-[var(--text-primary)]">{m.name}</h3>
                    <span className="text-[11px] text-[var(--color-primary-bright)]">{m.provider}</span>
                    <span
                      className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-medium ${
                        m.commercial_use
                          ? "bg-emerald-500/15 text-emerald-300 border border-emerald-500/30"
                          : "bg-amber-500/15 text-amber-300 border border-amber-500/30"
                      }`}
                    >
                      <ShieldCheck className="w-3 h-3" />
                      {m.license}
                    </span>
                  </div>
                  {m.status.instructions && (
                    <p className="text-[11px] text-[var(--text-secondary)] mt-1">{m.status.instructions}</p>
                  )}
                </div>

                <div className="flex items-center gap-2">
                  {m.status.available ? (
                    <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2.5 py-1 text-xs text-emerald-300 border border-emerald-500/30">
                      <CheckCircle2 className="w-3.5 h-3.5" />
                      Ready
                    </span>
                  ) : (
                    <button
                      type="button"
                      disabled={busyId === m.id}
                      onClick={() => void handleDownload(m.id)}
                      className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--color-primary)] px-3 py-1.5 text-xs font-medium text-white hover:opacity-90 disabled:opacity-50"
                    >
                      <Download className="w-3.5 h-3.5" />
                      {busyId === m.id ? "..." : language === "tr" ? "İndir / Kontrol Et" : "Download / Check"}
                    </button>
                  )}
                  {m.repository && (
                    <a
                      href={m.repository}
                      target="_blank"
                      rel="noreferrer"
                      className="rounded-lg border border-[var(--border-subtle)] p-1.5 text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                      aria-label={`Open repository for ${m.name}`}
                    >
                      <ExternalLink className="w-3.5 h-3.5" />
                    </a>
                  )}
                </div>
              </div>

              {m.status.checkpoints.length > 0 && (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 text-[11px] font-mono-tabular">
                  {m.status.checkpoints.map((cp) => (
                    <div
                      key={cp.path}
                      className="rounded bg-[var(--bg-canvas)]/70 px-2.5 py-1.5 flex items-center justify-between gap-2 border border-[var(--border-subtle)]/60"
                    >
                      <span className="truncate text-[var(--text-secondary)]">{cp.path}</span>
                      <span className={cp.valid ? "text-emerald-400" : "text-amber-300"}>
                        {cp.valid
                          ? `${cp.actual_size_mb ?? cp.size_mb ?? "?"} MB`
                          : cp.status}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
