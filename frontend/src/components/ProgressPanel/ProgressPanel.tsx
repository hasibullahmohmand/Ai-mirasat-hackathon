import React, { useEffect, useRef, useState } from "react";
import { AlertCircle, CheckCircle2, Cpu, Loader2, Timer, XOctagon } from "lucide-react";
import { api } from "../../services/api";
import { useAppStore } from "../../stores/useAppStore";
import { t } from "../../utils/i18n";

const MILESTONES = [5, 10, 15, 20, 50, 65, 85, 95, 100];

export const ProgressPanel: React.FC = () => {
  const { language, activeJobId, jobProgress, setActiveStage } = useAppStore();
  const anchorMsRef = useRef<number>(performance.now());
  const lastJobIdRef = useRef<string | null>(null);
  const [liveElapsedSec, setLiveElapsedSec] = useState<number>(0);

  useEffect(() => {
    if (!jobProgress) return;
    if (lastJobIdRef.current !== jobProgress.job_id) {
      lastJobIdRef.current = jobProgress.job_id;
      anchorMsRef.current = performance.now() - jobProgress.elapsed_sec * 1000;
      setLiveElapsedSec(jobProgress.elapsed_sec);
    }
    if (jobProgress.status !== "queued" && jobProgress.status !== "running") {
      setLiveElapsedSec(jobProgress.elapsed_sec);
      return;
    }
    const timerId = window.setInterval(() => {
      setLiveElapsedSec(Math.max(0, (performance.now() - anchorMsRef.current) / 1000));
    }, 100);
    return () => window.clearInterval(timerId);
  }, [jobProgress]);

  if (!jobProgress) return null;

  const handleCancel = async () => {
    if (!activeJobId) return;
    try {
      await api.cancelJob(activeJobId);
    } catch {
      // ignore
    }
    setActiveStage("upload");
  };

  return (
    <section className="max-w-3xl mx-auto rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-6 shadow-lg">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
        <div className="flex items-center gap-3">
          {jobProgress.status === "failed" ? (
            <AlertCircle className="w-6 h-6 text-red-400" />
          ) : jobProgress.status === "completed" ? (
            <CheckCircle2 className="w-6 h-6 text-emerald-400" />
          ) : (
            <Loader2 className="w-6 h-6 text-[var(--color-primary-bright)] animate-spin" />
          )}
          <div>
            <h2 className="text-lg font-semibold text-[var(--text-primary)]">
              {language === "tr" ? jobProgress.stage_label_tr : jobProgress.stage_label_en}
            </h2>
            <p className="text-xs font-mono-tabular text-[var(--text-secondary)]">
              Job ID: {jobProgress.job_id} · {jobProgress.progress}%
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2.5">
          <div className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs font-mono-tabular text-[var(--text-primary)]">
            <Timer className="w-3.5 h-3.5 text-[var(--color-primary-bright)]" />
            <span>{liveElapsedSec.toFixed(1)}s</span>
          </div>

          {jobProgress.peak_gpu_memory_mb > 0 && (
            <div className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs font-mono-tabular text-[var(--text-secondary)]">
              <Cpu className="w-3.5 h-3.5 text-[var(--color-primary-bright)]" />
              <span>{Math.round(jobProgress.peak_gpu_memory_mb)} MB</span>
            </div>
          )}
        </div>
      </div>

      {/* Progress track */}
      <div className="h-3 w-full rounded-full bg-[var(--bg-canvas)] overflow-hidden border border-[var(--border-subtle)]">
        <div
          className={`h-full transition-all duration-300 ${
            jobProgress.status === "failed" ? "bg-red-500" : "bg-[var(--color-primary-bright)]"
          }`}
          style={{ width: `${Math.min(100, Math.max(2, jobProgress.progress))}%` }}
        />
      </div>

      {/* Milestone pills */}
      <div className="mt-3 flex items-center justify-between text-[10px] font-mono-tabular text-[var(--text-secondary)]">
        {MILESTONES.map((m) => (
          <span
            key={m}
            className={jobProgress.progress >= m ? "text-[var(--color-primary-bright)] font-semibold" : ""}
          >
            {m}%
          </span>
        ))}
      </div>

      {jobProgress.error && (
        <div className="mt-4 rounded-xl border border-red-500/40 bg-red-500/10 p-4 text-xs text-red-200 space-y-2" role="alert">
          <p className="font-semibold">{jobProgress.error}</p>
          {jobProgress.missing_dependencies.length > 0 && (
            <ul className="list-disc pl-5 space-y-1 font-mono-tabular text-[11px]">
              {jobProgress.missing_dependencies.map((d, i) => (
                <li key={i}>
                  [{d.model_id}] {d.filename}: {d.reason}
                </li>
              ))}
            </ul>
          )}
          <button
            type="button"
            onClick={() => setActiveStage("upload")}
            className="mt-2 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] hover:border-[var(--color-primary)]"
          >
            {language === "tr" ? "Geri Dön ve Model Seç" : "Back to Upload & Model Selector"}
          </button>
        </div>
      )}

      {(jobProgress.status === "queued" || jobProgress.status === "running") && (
        <div className="mt-5 flex justify-end">
          <button
            type="button"
            onClick={() => void handleCancel()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-red-500/40 bg-red-500/10 px-3 py-1.5 text-xs font-medium text-red-300 hover:bg-red-500/20"
          >
            <XOctagon className="w-3.5 h-3.5" />
            {t(language, "cancel")}
          </button>
        </div>
      )}
    </section>
  );
};
