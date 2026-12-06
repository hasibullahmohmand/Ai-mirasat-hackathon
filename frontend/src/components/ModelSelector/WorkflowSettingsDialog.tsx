import React, { useEffect, useRef } from "react";
import { RotateCcw, SlidersHorizontal, X } from "lucide-react";
import { useAppStore } from "../../stores/useAppStore";
import type { WorkflowInfo, WorkflowSettingSpec } from "../../types";

interface Props {
  workflow: WorkflowInfo;
  onClose: () => void;
}

/** Tunable parameters of one workflow. Values are validated and clamped again by the server. */
export const WorkflowSettingsDialog: React.FC<Props> = ({ workflow, onClose }) => {
  const { language, workflowSettings, setWorkflowSetting, resetWorkflowSettings } = useAppStore();
  const overrides = workflowSettings[workflow.id] ?? {};
  const tr = language === "tr";
  const closeRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    closeRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const groups: Array<{ id: WorkflowSettingSpec["group"]; title: string; note: string }> = [
    {
      id: "full_head",
      title: tr ? "Tam kafa aşaması (tüm modeller)" : "Full-head stage (all models)",
      note: tr
        ? "Fotoğraflar genişliği ve dış hattı belirler; model yalnızca derinliği iyileştirir."
        : "Photos decide width and outline; the model only refines depth.",
    },
    {
      id: "model",
      title: tr ? "Bu modele özel" : "Specific to this model",
      note: "",
    },
  ];

  const valueOf = (s: WorkflowSettingSpec) => (s.key in overrides ? overrides[s.key] : s.default);
  const changed = Object.keys(overrides).length;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-xs p-4"
      role="dialog"
      aria-modal="true"
      aria-label={`${workflow.name} settings`}
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="w-full max-w-xl max-h-[88vh] rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] shadow-2xl flex flex-col overflow-hidden">
        <div className="flex items-start justify-between gap-3 px-5 py-4 border-b border-[var(--border-subtle)]">
          <div className="min-w-0">
            <h2 className="text-base font-semibold text-[var(--text-primary)] flex items-center gap-2">
              <SlidersHorizontal className="w-5 h-5 text-[var(--color-primary-bright)]" />
              {workflow.name}
            </h2>
            <p className="text-xs text-[var(--text-secondary)] mt-0.5">
              {tr
                ? "Ayarlar bu tarayıcıda model başına saklanır ve bir sonraki rekonstrüksiyonda uygulanır."
                : "Saved per model in this browser and applied to the next reconstruction."}
            </p>
          </div>
          <button
            ref={closeRef}
            type="button"
            onClick={onClose}
            aria-label={tr ? "Kapat" : "Close"}
            className="rounded-lg p-1.5 text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-elevated)]"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="overflow-y-auto px-5 py-4 space-y-5">
          {workflow.settings.length === 0 && (
            <p className="text-sm text-[var(--text-secondary)]">
              {tr ? "Bu model için ayarlanabilir parametre yok." : "This model has no tunable parameters."}
            </p>
          )}
          {groups.map((g) => {
            const specs = workflow.settings.filter((s) => s.group === g.id);
            if (specs.length === 0) return null;
            return (
              <section key={g.id} className="space-y-3">
                <div>
                  <h3 className="text-xs font-semibold uppercase tracking-wide text-[var(--text-secondary)]">{g.title}</h3>
                  {g.note && <p className="text-[11px] text-[var(--text-secondary)] mt-0.5">{g.note}</p>}
                </div>
                {specs.map((s) => (
                  <SettingRow
                    key={s.key}
                    spec={s}
                    value={valueOf(s)}
                    modified={s.key in overrides}
                    language={language}
                    onChange={(v) => setWorkflowSetting(workflow.id, s.key, v, s.default)}
                  />
                ))}
              </section>
            );
          })}
        </div>

        <div className="flex items-center justify-between gap-3 px-5 py-3 border-t border-[var(--border-subtle)]">
          <span className="text-[11px] text-[var(--text-secondary)]">
            {changed === 0
              ? tr ? "Tüm değerler varsayılan (test edilmiş)." : "All values at their tested defaults."
              : tr ? `${changed} değer değiştirildi.` : `${changed} value(s) changed.`}
          </span>
          <div className="flex gap-2">
            <button
              type="button"
              disabled={changed === 0}
              onClick={() => resetWorkflowSettings(workflow.id)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] hover:border-[var(--color-primary)] disabled:opacity-40 disabled:cursor-not-allowed"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              {tr ? "Varsayılana dön" : "Reset to defaults"}
            </button>
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg bg-[var(--color-primary)] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[var(--color-primary-bright)]"
            >
              {tr ? "Tamam" : "Done"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};

const SettingRow: React.FC<{
  spec: WorkflowSettingSpec;
  value: number | boolean;
  modified: boolean;
  language: string;
  onChange: (v: number | boolean) => void;
}> = ({ spec, value, modified, language, onChange }) => {
  const tr = language === "tr";
  const label = tr ? spec.label_tr : spec.label_en;
  const help = tr ? spec.help_tr : spec.help_en;
  const id = `setting-${spec.key}`;
  const fmt = (v: number) => (spec.type === "int" ? String(Math.round(v)) : String(Number(v.toFixed(3))));

  const clamp = (v: number) => {
    let x = v;
    if (spec.min !== null) x = Math.max(spec.min, x);
    if (spec.max !== null) x = Math.min(spec.max, x);
    return spec.type === "int" ? Math.round(x) : x;
  };

  return (
    <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/50 p-3">
      <div className="flex items-center justify-between gap-3">
        <label htmlFor={id} className="text-sm font-medium text-[var(--text-primary)] flex items-center gap-1.5">
          {label}
          {modified && (
            <span
              className="inline-block w-1.5 h-1.5 rounded-full bg-amber-400"
              title={tr ? "Varsayılandan farklı" : "Differs from default"}
            />
          )}
        </label>
        {spec.type === "bool" ? (
          <input
            id={id}
            type="checkbox"
            checked={Boolean(value)}
            onChange={(e) => onChange(e.target.checked)}
            className="w-4 h-4 accent-[var(--color-primary)]"
          />
        ) : (
          <input
            id={id}
            type="number"
            value={fmt(Number(value))}
            min={spec.min ?? undefined}
            max={spec.max ?? undefined}
            step={spec.step ?? undefined}
            onChange={(e) => {
              const n = Number(e.target.value);
              if (Number.isFinite(n)) onChange(clamp(n));
            }}
            className="w-24 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2 py-1 text-xs font-mono-tabular text-right text-[var(--text-primary)]"
          />
        )}
      </div>
      {spec.type !== "bool" && spec.min !== null && spec.max !== null && (
        <input
          type="range"
          aria-label={label}
          min={spec.min}
          max={spec.max}
          step={spec.step ?? (spec.type === "int" ? 1 : 0.01)}
          value={Number(value)}
          onChange={(e) => onChange(clamp(Number(e.target.value)))}
          className="mt-2 w-full accent-[var(--color-primary)]"
        />
      )}
      <p className="mt-1.5 text-[11px] leading-snug text-[var(--text-secondary)]">
        {help}{" "}
        <span className="font-mono-tabular">
          ({tr ? "varsayılan" : "default"}: {typeof spec.default === "boolean" ? (spec.default ? (tr ? "açık" : "on") : (tr ? "kapalı" : "off")) : fmt(spec.default)})
        </span>
      </p>
    </div>
  );
};
