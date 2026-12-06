import React from "react";
import { AlertTriangle, Minus, Plus, Redo2, RotateCcw, Sliders, Undo2 } from "lucide-react";
import { useAppStore } from "../../stores/useAppStore";
import type { NoseToolSpec } from "../../types";
import { t } from "../../utils/i18n";

interface Props {
  tools: NoseToolSpec[];
  warnings: string[];
}

export const NoseSliders: React.FC<Props> = ({ tools, warnings }) => {
  const {
    language,
    sliders,
    activeToolId,
    historyIndex,
    history,
    setSliderValue,
    commitHistorySnapshot,
    selectToolAndCamera,
    undo,
    redo,
    resetSliders,
  } = useAppStore();

  const visibleOptionalIds = new Set(["columella", "crooked_nose_correction"]);
  const mandatoryTools = tools.filter((tool) => tool.priority === "mandatory");
  const additionalTools = tools.filter(
    (tool) => tool.priority === "additional" && visibleOptionalIds.has(tool.id)
  );
  const visibleCount = mandatoryTools.length + additionalTools.length;

  const canUndo = historyIndex > 0;
  const canRedo = historyIndex < history.length - 1;
  const hasEdits = Object.values(sliders).some((v) => Math.abs(v) > 1e-4);

  const renderToolCard = (tool: NoseToolSpec) => {
    const val = sliders[tool.id] ?? tool.default;
    const isActive = activeToolId === tool.id;
    const unitDisplay = tool.unit === "deg" ? "°" : tool.unit;

    const handleStep = (delta: number) => {
      const next = Math.max(tool.min, Math.min(tool.max, Number((val + delta).toFixed(2))));
      selectToolAndCamera(tool.id, tool.reference_view);
      setSliderValue(tool.id, next, true);
    };

    return (
      <div
        key={tool.id}
        onClick={() => selectToolAndCamera(tool.id, tool.reference_view)}
        className={`rounded-xl border p-3 transition ${
          isActive
            ? "border-[var(--color-primary-bright)] bg-[var(--color-primary)]/10"
            : "border-[var(--border-subtle)] bg-[var(--bg-elevated)]/45 hover:border-[var(--color-primary)]/50"
        }`}
      >
        <div className="flex items-center justify-between gap-2 mb-1.5">
          <label
            htmlFor={`slider-${tool.id}`}
            className="text-xs font-semibold text-[var(--text-primary)] truncate cursor-pointer"
          >
            {language === "tr" ? tool.name_tr : tool.name_en}
          </label>
          <span
            className={`font-mono-tabular text-xs font-semibold px-1.5 py-0.5 rounded ${
              Math.abs(val) > 1e-4
                ? "bg-[var(--color-primary)]/20 text-[var(--color-primary-bright)]"
                : "text-[var(--text-secondary)]"
            }`}
          >
            {val > 0 ? `+${val}` : val} {unitDisplay}
          </span>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            aria-label={`Decrease ${tool.name_en}`}
            onClick={(e) => {
              e.stopPropagation();
              handleStep(-tool.step);
            }}
            className="rounded border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-1 text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
          >
            <Minus className="w-3 h-3" />
          </button>

          <input
            id={`slider-${tool.id}`}
            type="range"
            className="clinical-slider flex-1"
            min={tool.min}
            max={tool.max}
            step={tool.step}
            value={val}
            onFocus={() => selectToolAndCamera(tool.id, tool.reference_view)}
            onChange={(e) => {
              selectToolAndCamera(tool.id, tool.reference_view);
              setSliderValue(tool.id, Number(e.target.value), false);
            }}
            onMouseUp={() => commitHistorySnapshot()}
            onTouchEnd={() => commitHistorySnapshot()}
            onKeyUp={() => commitHistorySnapshot()}
          />

          <button
            type="button"
            aria-label={`Increase ${tool.name_en}`}
            onClick={(e) => {
              e.stopPropagation();
              handleStep(tool.step);
            }}
            className="rounded border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-1 text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
          >
            <Plus className="w-3 h-3" />
          </button>
        </div>

        <div className="mt-1 flex items-center justify-between text-[10px] text-[var(--text-secondary)]">
          <span className="font-mono-tabular">
            {tool.min}..+{tool.max} {unitDisplay}
          </span>
          <span className="truncate max-w-[140px]">
            {t(language, `view_${tool.reference_view}`)}
          </span>
        </div>
      </div>
    );
  };

  return (
    <div className="flex flex-col gap-3">
      {/* Undo / Redo / Reset Toolbar */}
      <div className="flex items-center justify-between gap-2 pb-2 border-b border-[var(--border-subtle)]">
        <div className="flex items-center gap-1.5 text-xs font-semibold text-[var(--text-primary)]">
          <Sliders className="w-4 h-4 text-[var(--color-primary-bright)]" />
          <span>
            {language === "tr" ? `Burun Araçları (${visibleCount})` : `Rhinoplasty Tools (${visibleCount})`}
          </span>
        </div>

        <div className="flex items-center gap-1">
          <button
            type="button"
            disabled={!canUndo}
            onClick={undo}
            title={t(language, "undo")}
            className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-1 text-[11px] text-[var(--text-primary)] disabled:opacity-40"
          >
            <Undo2 className="w-3.5 h-3.5" />
            {t(language, "undo")}
          </button>
          <button
            type="button"
            disabled={!canRedo}
            onClick={redo}
            title={t(language, "redo")}
            className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-1 text-[11px] text-[var(--text-primary)] disabled:opacity-40"
          >
            <Redo2 className="w-3.5 h-3.5" />
            {t(language, "redo")}
          </button>
          <button
            type="button"
            disabled={!hasEdits}
            onClick={resetSliders}
            title={t(language, "resetAll")}
            className="inline-flex items-center gap-1 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-1 text-[11px] text-amber-300 disabled:opacity-40"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            {t(language, "resetAll")}
          </button>
        </div>
      </div>

      {warnings.length > 0 && (
        <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-[11px] text-amber-200 flex items-start gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
          <span>{warnings[0]}</span>
        </div>
      )}

      <div>
        <h3 className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-primary-bright)] mb-2">
          {t(language, "toolsMandatory")}
        </h3>
        <div className="space-y-2">{mandatoryTools.map(renderToolCard)}</div>
      </div>

      <div className="pt-2 border-t border-[var(--border-subtle)]">
        <h3 className="text-[11px] font-semibold uppercase tracking-wider text-emerald-400 mb-2">
          {t(language, "toolsAdditional")}
        </h3>
        <div className="space-y-2">{additionalTools.map(renderToolCard)}</div>
      </div>
    </div>
  );
};
