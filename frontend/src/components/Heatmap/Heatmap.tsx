import React from "react";
import { Flame } from "lucide-react";
import { useAppStore } from "../../stores/useAppStore";
import { t } from "../../utils/i18n";

interface Props {
  maxDisplacementMm: number;
  meanActiveDisplacementMm: number;
}

export const Heatmap: React.FC<Props> = ({ maxDisplacementMm, meanActiveDisplacementMm }) => {
  const {
    language,
    comparisonMode,
    heatmapPalette,
    heatmapRangeMm,
    setComparisonMode,
    setHeatmapPalette,
    setHeatmapRangeMm,
  } = useAppStore();

  const gradient =
    heatmapPalette === "viridis"
      ? "linear-gradient(90deg, #440154 0%, #31688e 35%, #35b779 70%, #fde725 100%)"
      : "linear-gradient(90deg, #94a3b8 0%, #0ea5e9 30%, #10b981 55%, #f59e0b 80%, #dc2626 100%)";

  return (
    <div className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 p-3 space-y-2.5">
      <div className="flex items-center justify-between gap-2">
        <h3 className="text-xs font-semibold text-[var(--text-primary)] flex items-center gap-1.5">
          <Flame className="w-4 h-4 text-amber-400" />
          {t(language, "heatmapTitle")}
        </h3>
        <button
          type="button"
          onClick={() => setComparisonMode(comparisonMode === "heatmap" ? "modified" : "heatmap")}
          className={`rounded px-2 py-0.5 text-[11px] font-medium border ${
            comparisonMode === "heatmap"
              ? "bg-amber-500/20 text-amber-300 border-amber-500/40"
              : "bg-[var(--bg-surface)] text-[var(--text-secondary)] border-[var(--border-subtle)]"
          }`}
        >
          {comparisonMode === "heatmap"
            ? language === "tr"
              ? "Aktif"
              : "Active"
            : language === "tr"
              ? "Haritayı Aç"
              : "Enable Heatmap"}
        </button>
      </div>

      <div>
        <div className="h-3 w-full rounded-full border border-[var(--border-subtle)]" style={{ background: gradient }} />
        <div className="mt-1 flex justify-between text-[10px] font-mono-tabular text-[var(--text-secondary)]">
          <span>0.0 mm</span>
          <span>{(heatmapRangeMm * 0.5).toFixed(1)} mm</span>
          <span>{heatmapRangeMm.toFixed(1)}+ mm</span>
        </div>
      </div>

      <div className="grid grid-cols-2 gap-2 text-[11px] font-mono-tabular">
        <div className="rounded bg-[var(--bg-canvas)] px-2.5 py-1.5 border border-[var(--border-subtle)]/70">
          <div className="text-[10px] font-sans text-[var(--text-secondary)]">{t(language, "maxDisp")}</div>
          <div className="text-sm font-semibold text-[var(--color-primary-bright)]">
            {maxDisplacementMm.toFixed(2)} mm
          </div>
        </div>
        <div className="rounded bg-[var(--bg-canvas)] px-2.5 py-1.5 border border-[var(--border-subtle)]/70">
          <div className="text-[10px] font-sans text-[var(--text-secondary)]">{t(language, "meanDisp")}</div>
          <div className="text-sm font-semibold text-emerald-400">
            {meanActiveDisplacementMm.toFixed(2)} mm
          </div>
        </div>
      </div>

      <div className="flex items-center justify-between gap-2 text-[11px]">
        <select
          value={heatmapPalette}
          aria-label="Heatmap palette"
          onChange={(e) => setHeatmapPalette(e.target.value as "turbo" | "viridis")}
          className="rounded border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2 py-1 text-[11px] text-[var(--text-primary)]"
        >
          <option value="turbo">Clinical Turbo</option>
          <option value="viridis">Viridis (Colorblind-safe)</option>
        </select>

        <div className="flex items-center gap-1.5">
          <span className="text-[var(--text-secondary)]">Max:</span>
          <input
            type="number"
            min={1}
            max={12}
            step={0.5}
            value={heatmapRangeMm}
            onChange={(e) => setHeatmapRangeMm(Math.max(1, Number(e.target.value) || 4.5))}
            className="w-14 rounded border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-1.5 py-0.5 text-right font-mono-tabular text-[var(--text-primary)]"
          />
        </div>
      </div>
    </div>
  );
};
