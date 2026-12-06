import React, { useState } from "react";
import { AlertCircle, CheckCircle2, Cpu, DownloadCloud, FlaskConical, Layers, Settings2 } from "lucide-react";
import { useAppStore } from "../../stores/useAppStore";
import { t } from "../../utils/i18n";
import { WorkflowSettingsDialog } from "./WorkflowSettingsDialog";

export const ModelSelector: React.FC<{ onOpenModelManager: () => void }> = ({ onOpenModelManager }) => {
  const {
    language,
    workflows,
    experimentalOptions,
    selectedWorkflowId,
    customBackboneId,
    customFittingId,
    textureResolution,
    allowBaselineFallback,
    setSelectedWorkflowId,
    setCustomBackboneId,
    setCustomFittingId,
    setTextureResolution,
    setAllowBaselineFallback,
    workflowSettings,
  } = useAppStore();
  const [settingsFor, setSettingsFor] = useState<string | null>(null);
  const settingsWorkflow = workflows.find((w) => w.id === settingsFor) ?? null;

  return (
    <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 shadow-sm">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
        <div>
          <h2 className="text-lg font-semibold text-[var(--text-primary)] flex items-center gap-2">
            <Layers className="w-5 h-5 text-[var(--color-primary-bright)]" />
            {t(language, "workflowSelectorTitle")}
          </h2>
          <p className="text-xs text-[var(--text-secondary)] mt-0.5">
            {language === "tr"
              ? "12 planlanan model/hibrit akış ve yerleşik fotometrik motor aynı ortak geometri, doku ve burun düzenleme motorunu paylaşır."
              : "All 12 planned workflows and the built-in photometric engine share the same mesh, texture, and nose deformation pipeline."}
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <label className="text-xs text-[var(--text-secondary)] flex items-center gap-1.5">
            <span>{language === "tr" ? "Doku:" : "Texture:"}</span>
            <select
              value={textureResolution}
              onChange={(e) => setTextureResolution(Number(e.target.value))}
              className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-1 text-xs font-mono-tabular text-[var(--text-primary)]"
            >
              <option value={1024}>1024 px</option>
              <option value={2048}>2048 px</option>
              <option value={4096}>4096 px</option>
            </select>
          </label>
          <button
            type="button"
            onClick={onOpenModelManager}
            className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] hover:border-[var(--color-primary)] transition"
          >
            {t(language, "modelManager")}
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-2.5">
        {workflows.map((wf) => {
          const selected = selectedWorkflowId === wf.id;
          const nChanged = Object.keys(workflowSettings[wf.id] ?? {}).length;
          return (
            <div
              key={wf.id}
              role="button"
              tabIndex={0}
              aria-pressed={selected}
              onClick={() => setSelectedWorkflowId(wf.id)}
              onKeyDown={(e) => {
                if (e.target !== e.currentTarget) return;
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  setSelectedWorkflowId(wf.id);
                }
              }}
              className={`cursor-pointer text-left rounded-xl border p-3 transition flex flex-col justify-between gap-2 ${
                selected
                  ? "border-[var(--color-primary-bright)] bg-[var(--color-primary)]/12 ring-1 ring-[var(--color-primary-bright)]/40"
                  : "border-[var(--border-subtle)] bg-[var(--bg-elevated)]/50 hover:border-[var(--color-primary)]/50"
              }`}
            >
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5 flex-wrap">
                    <span className="text-[10px] font-mono-tabular px-1.5 py-0.5 rounded bg-[var(--bg-canvas)] text-[var(--text-secondary)] border border-[var(--border-subtle)]">
                      {wf.order === 0 ? "BASE" : `#${wf.order}`} · {wf.priority}
                    </span>
                    {wf.experimental && (
                      <span className="inline-flex items-center gap-1 text-[10px] px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-300 border border-amber-500/30">
                        <FlaskConical className="w-2.5 h-2.5" />
                        {t(language, "experimentalBadge")}
                      </span>
                    )}
                  </div>
                  <h3 className="text-sm font-semibold text-[var(--text-primary)] mt-1 truncate">
                    {wf.name}
                  </h3>
                  <p className="text-[11px] text-[var(--color-primary-bright)]">{wf.provider}</p>
                </div>

                {wf.ready ? (
                  <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2 py-0.5 text-[10px] font-medium text-emerald-300 border border-emerald-500/30 shrink-0">
                    <CheckCircle2 className="w-3 h-3" />
                    {t(language, "readyBadge")}
                  </span>
                ) : wf.auto_downloadable ? (
                  <span className="inline-flex items-center gap-1 rounded-full bg-cyan-500/15 px-2 py-0.5 text-[10px] font-medium text-cyan-300 border border-cyan-500/30 shrink-0">
                    <DownloadCloud className="w-3 h-3" />
                    {t(language, "autoDlBadge")}
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1 rounded-full bg-slate-500/15 px-2 py-0.5 text-[10px] font-medium text-[var(--text-secondary)] border border-[var(--border-subtle)] shrink-0">
                    <AlertCircle className="w-3 h-3" />
                    {t(language, "missingBadge")}
                  </span>
                )}
              </div>

              <p className="text-[11px] text-[var(--text-secondary)] line-clamp-2">
                {language === "tr" ? wf.purpose_tr : wf.purpose_en}
              </p>

              <div className="flex items-center justify-between text-[10px] font-mono-tabular text-[var(--text-secondary)] pt-1 border-t border-[var(--border-subtle)]/50">
                <span className={wf.last_measured_time_sec != null ? "text-emerald-300 font-medium" : undefined}>
                  {wf.last_measured_time_sec != null
                    ? `${wf.last_measured_time_sec.toFixed(1)}s`
                    : `~${wf.estimated_time_sec}s`}
                </span>
                <span className="inline-flex items-center gap-2">
                  <span
                    className={`inline-flex items-center gap-1 ${
                      wf.last_measured_vram_mb != null ? "text-emerald-300 font-medium" : ""
                    }`}
                  >
                    <Cpu className="w-3 h-3" />
                    {wf.last_measured_vram_mb != null
                      ? `${Math.round(wf.last_measured_vram_mb)} MB`
                      : `~${wf.estimated_vram_mb} MB`}
                  </span>
                  {wf.settings?.length > 0 && (
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        setSettingsFor(wf.id);
                      }}
                      aria-label={language === "tr" ? `${wf.name} ayarları` : `${wf.name} settings`}
                      title={language === "tr" ? "Model ayarları" : "Model settings"}
                      className={`relative inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 font-sans text-[10px] transition ${
                        nChanged > 0
                          ? "border-amber-500/50 text-amber-300 bg-amber-500/10"
                          : "border-[var(--border-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:border-[var(--color-primary)]"
                      }`}
                    >
                      <Settings2 className="w-3 h-3" />
                      {language === "tr" ? "Ayarlar" : "Settings"}
                      {nChanged > 0 && <span className="font-mono-tabular">·{nChanged}</span>}
                    </button>
                  )}
                </span>
              </div>
            </div>
          );
        })}

        {/* Custom experimental combination card */}
        <div
          onClick={() => setSelectedWorkflowId("custom_experimental")}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              setSelectedWorkflowId("custom_experimental");
            }
          }}
          className={`rounded-xl border p-3 transition flex flex-col justify-between gap-2 ${
            selectedWorkflowId === "custom_experimental"
              ? "border-[var(--color-primary-bright)] bg-[var(--color-primary)]/12 ring-1 ring-[var(--color-primary-bright)]/40"
              : "border-[var(--border-subtle)] bg-[var(--bg-elevated)]/50 hover:border-[var(--color-primary)]/50"
          }`}
        >
          <div className="flex items-center gap-1.5">
            <FlaskConical className="w-4 h-4 text-amber-300" />
            <h3 className="text-xs font-semibold text-[var(--text-primary)]">
              {t(language, "customHybridTab")}
            </h3>
          </div>
          <div className="grid grid-cols-1 gap-1.5" onClick={(e) => e.stopPropagation()}>
            <select
              value={customBackboneId}
              aria-label="Geometry Backbone"
              onChange={(e) => {
                setCustomBackboneId(e.target.value);
                setSelectedWorkflowId("custom_experimental");
              }}
              className="rounded border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2 py-1 text-[11px] text-[var(--text-primary)]"
            >
              {experimentalOptions.backbones.map((b) => (
                <option key={b.id} value={b.id}>
                  {b.label}
                </option>
              ))}
            </select>
            <select
              value={customFittingId}
              aria-label="Facial Fitting Method"
              onChange={(e) => {
                setCustomFittingId(e.target.value);
                setSelectedWorkflowId("custom_experimental");
              }}
              className="rounded border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2 py-1 text-[11px] text-[var(--text-primary)]"
            >
              {experimentalOptions.fittings.map((f) => (
                <option key={f.id} value={f.id}>
                  {f.label}
                </option>
              ))}
            </select>
          </div>
        </div>
      </div>

      <label className="mt-3.5 inline-flex items-center gap-2 text-xs text-[var(--text-secondary)]">
        <input
          type="checkbox"
          checked={allowBaselineFallback}
          onChange={(e) => setAllowBaselineFallback(e.target.checked)}
          className="rounded border-[var(--border-subtle)] accent-[var(--color-primary)]"
        />
        <span>{t(language, "fallbackLabel")}</span>
      </label>
      {settingsWorkflow && (
        <WorkflowSettingsDialog workflow={settingsWorkflow} onClose={() => setSettingsFor(null)} />
      )}
    </section>
  );
};
