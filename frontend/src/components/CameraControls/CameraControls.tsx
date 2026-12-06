import React, { useEffect } from "react";
import {
  Crosshair,
  Eye,
  Grid,
  Maximize2,
  Minimize2,
  RotateCcw,
  Ruler,
  ScanFace,
  Sparkles,
} from "lucide-react";
import { useAppStore } from "../../stores/useAppStore";
import type { CameraPresetId, ComparisonMode } from "../../types";
import { t } from "../../utils/i18n";

const PRESETS: Array<{ id: CameraPresetId; key: string; shortcut: string }> = [
  { id: "front", key: "view_front", shortcut: "1" },
  { id: "right_diagonal", key: "view_right_diagonal", shortcut: "2" },
  { id: "right_profile", key: "view_right_profile", shortcut: "3" },
  { id: "left_diagonal", key: "view_left_diagonal", shortcut: "4" },
  { id: "left_profile", key: "view_left_profile", shortcut: "5" },
  { id: "bottom", key: "view_bottom", shortcut: "6" },
];

const COMPARISON_MODES: Array<{ id: ComparisonMode; key: string }> = [
  { id: "modified", key: "mode_modified" },
  { id: "original", key: "mode_original" },
  { id: "side_by_side", key: "mode_side_by_side" },
  { id: "wipe", key: "mode_wipe" },
  { id: "overlay", key: "mode_overlay" },
  { id: "heatmap", key: "mode_heatmap" },
];

export const CameraControls: React.FC = () => {
  const {
    language,
    cameraPreset,
    comparisonMode,
    showTexture,
    showWireframe,
    showLandmarks,
    showMaskOverlay,
    showCalipers,
    isFullscreen,
    setCameraPreset,
    setComparisonMode,
    toggleFlag,
  } = useAppStore();

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      const idx = Number(e.key) - 1;
      if (idx >= 0 && idx < PRESETS.length) {
        setCameraPreset(PRESETS[idx].id);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [setCameraPreset]);

  return (
    <div className="flex flex-col gap-2 border-b border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3 py-2.5">
      {/* Row 1: 6 Standard Views + Viewport Quick Toggles */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1" role="group" aria-label={t(language, "cameraViews")}>
          {PRESETS.map((p) => {
            const active = cameraPreset === p.id;
            return (
              <button
                key={p.id}
                type="button"
                onClick={() => setCameraPreset(p.id)}
                title={`${t(language, p.key)} [${p.shortcut}]`}
                className={`rounded-lg px-2.5 py-1.5 text-xs font-medium transition border ${
                  active
                    ? "bg-[var(--color-primary)] text-white border-[var(--color-primary-bright)]"
                    : "bg-[var(--bg-elevated)] text-[var(--text-secondary)] border-[var(--border-subtle)] hover:text-[var(--text-primary)]"
                }`}
              >
                <span className="font-mono-tabular opacity-60 mr-1">{p.shortcut}</span>
                {t(language, p.key)}
              </button>
            );
          })}
          <button
            type="button"
            onClick={() => setCameraPreset("front")}
            title="Reset Camera"
            aria-label="Reset Camera"
            className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-1.5 text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
        </div>

        {/* Display overlays */}
        <div className="flex flex-wrap items-center gap-1">
          <button
            type="button"
            onClick={() => toggleFlag("showTexture")}
            aria-pressed={showTexture}
            className={`inline-flex items-center gap-1 rounded-lg px-2 py-1.5 text-[11px] font-medium border transition ${
              showTexture
                ? "bg-cyan-500/15 text-cyan-300 border-cyan-500/40"
                : "bg-[var(--bg-elevated)] text-[var(--text-secondary)] border-[var(--border-subtle)]"
            }`}
          >
            <Eye className="w-3.5 h-3.5" />
            {t(language, "toggleTexture")}
          </button>
          <button
            type="button"
            onClick={() => toggleFlag("showWireframe")}
            aria-pressed={showWireframe}
            className={`inline-flex items-center gap-1 rounded-lg px-2 py-1.5 text-[11px] font-medium border transition ${
              showWireframe
                ? "bg-cyan-500/15 text-cyan-300 border-cyan-500/40"
                : "bg-[var(--bg-elevated)] text-[var(--text-secondary)] border-[var(--border-subtle)]"
            }`}
          >
            <Grid className="w-3.5 h-3.5" />
            {t(language, "toggleWireframe")}
          </button>
          <button
            type="button"
            onClick={() => toggleFlag("showLandmarks")}
            aria-pressed={showLandmarks}
            className={`inline-flex items-center gap-1 rounded-lg px-2 py-1.5 text-[11px] font-medium border transition ${
              showLandmarks
                ? "bg-cyan-500/15 text-cyan-300 border-cyan-500/40"
                : "bg-[var(--bg-elevated)] text-[var(--text-secondary)] border-[var(--border-subtle)]"
            }`}
          >
            <Crosshair className="w-3.5 h-3.5" />
            {t(language, "toggleLandmarks")}
          </button>
          <button
            type="button"
            onClick={() => toggleFlag("showMaskOverlay")}
            aria-pressed={showMaskOverlay}
            className={`inline-flex items-center gap-1 rounded-lg px-2 py-1.5 text-[11px] font-medium border transition ${
              showMaskOverlay
                ? "bg-cyan-500/15 text-cyan-300 border-cyan-500/40"
                : "bg-[var(--bg-elevated)] text-[var(--text-secondary)] border-[var(--border-subtle)]"
            }`}
          >
            <Sparkles className="w-3.5 h-3.5" />
            {t(language, "toggleMask")}
          </button>
          <button
            type="button"
            onClick={() => toggleFlag("showCalipers")}
            aria-pressed={showCalipers}
            className={`inline-flex items-center gap-1 rounded-lg px-2 py-1.5 text-[11px] font-medium border transition ${
              showCalipers
                ? "bg-emerald-500/15 text-emerald-300 border-emerald-500/40"
                : "bg-[var(--bg-elevated)] text-[var(--text-secondary)] border-[var(--border-subtle)]"
            }`}
          >
            <Ruler className="w-3.5 h-3.5" />
            {t(language, "toggleCalipers")}
          </button>
          <button
            type="button"
            onClick={() => toggleFlag("isFullscreen")}
            aria-label={isFullscreen ? "Exit fullscreen" : "Fullscreen"}
            className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-1.5 text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
          >
            {isFullscreen ? <Minimize2 className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
          </button>
        </div>
      </div>

      {/* Row 2: 6 Comparison Modes */}
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="text-[11px] font-medium text-[var(--text-secondary)] mr-1 flex items-center gap-1">
          <ScanFace className="w-3.5 h-3.5 text-[var(--color-primary-bright)]" />
          {t(language, "comparisonMode")}:
        </span>
        {COMPARISON_MODES.map((m) => {
          const active = comparisonMode === m.id;
          return (
            <button
              key={m.id}
              type="button"
              onClick={() => setComparisonMode(m.id)}
              className={`rounded-md px-2.5 py-1 text-xs font-medium transition border ${
                active
                  ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/50"
                  : "bg-[var(--bg-canvas)] text-[var(--text-secondary)] border-[var(--border-subtle)] hover:text-[var(--text-primary)]"
              }`}
            >
              {t(language, m.key)}
            </button>
          );
        })}
      </div>
    </div>
  );
};
