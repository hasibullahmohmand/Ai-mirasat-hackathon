import React, { useRef } from "react";
import { ChevronLeft, ChevronRight } from "lucide-react";
import { useAppStore } from "../../stores/useAppStore";
import type { CameraPresetId, MeshPayload, WeightsPayload } from "../../types";
import { t } from "../../utils/i18n";
import type { LandmarkIndexMap } from "../../utils/measurements";
import { type CaptureHooks, HeadMeshCanvas } from "../Viewer3D/HeadMeshCanvas";

interface Props {
  mesh: MeshPayload;
  weights: WeightsPayload;
  landmarkMap: LandmarkIndexMap | null;
  basePositions: Float32Array;
  editedPositions: Float32Array;
  displacementsMm: Float32Array;
  captureHooksRef: React.MutableRefObject<CaptureHooks | null>;
  originalCaptureHooksRef: React.MutableRefObject<CaptureHooks | null>;
}

export const ComparisonViewer: React.FC<Props> = ({
  mesh,
  weights,
  landmarkMap,
  basePositions,
  editedPositions,
  displacementsMm,
  captureHooksRef,
  originalCaptureHooksRef,
}) => {
  const {
    language,
    comparisonMode,
    wipePercent,
    overlayOpacity,
    heatmapPalette,
    heatmapRangeMm,
    activeToolId,
    cameraPreset,
    cameraRequestNonce,
    showTexture,
    showWireframe,
    showLandmarks,
    showMaskOverlay,
    showCalipers,
    setWipePercent,
    setOverlayOpacity,
  } = useAppStore();

  const containerRef = useRef<HTMLDivElement | null>(null);
  const draggingWipeRef = useRef(false);

  const updateWipeFromClientX = (clientX: number) => {
    const el = containerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const pct = ((clientX - rect.left) / Math.max(1, rect.width)) * 100;
    setWipePercent(pct);
  };

  if (comparisonMode === "side_by_side") {
    return (
      <div className="relative w-full h-full grid grid-cols-1 md:grid-cols-2 gap-1 bg-[var(--border-subtle)]">
        <div className="relative w-full h-full bg-[var(--bg-canvas)]">
          <div className="absolute top-3 left-3 z-10 rounded-md bg-slate-900/85 border border-slate-700 px-2.5 py-1 text-[11px] font-semibold tracking-wider text-slate-200">
            {t(language, "beforeLabel")}
          </div>
          <HeadMeshCanvas
            viewerId="sbs_before"
            mesh={mesh}
            weights={weights}
            landmarkMap={landmarkMap}
            basePositions={basePositions}
            editedPositions={editedPositions}
            displacementsMm={displacementsMm}
            variant="original"
            activeToolId={activeToolId}
            cameraPreset={cameraPreset}
            cameraRequestNonce={cameraRequestNonce}
            showTexture={showTexture}
            showWireframe={showWireframe}
            showLandmarks={showLandmarks}
            showMaskOverlay={false}
            showCalipers={showCalipers}
            overlayOpacity={overlayOpacity}
            heatmapPalette={heatmapPalette}
            heatmapRangeMm={heatmapRangeMm}
            syncGroup
            captureHooksRef={originalCaptureHooksRef}
          />
        </div>

        <div className="relative w-full h-full bg-[var(--bg-canvas)]">
          <div className="absolute top-3 left-3 z-10 rounded-md bg-[var(--color-primary)]/90 border border-cyan-300/40 px-2.5 py-1 text-[11px] font-semibold tracking-wider text-white">
            {t(language, "afterLabel")}
          </div>
          <HeadMeshCanvas
            viewerId="sbs_after"
            mesh={mesh}
            weights={weights}
            landmarkMap={landmarkMap}
            basePositions={basePositions}
            editedPositions={editedPositions}
            displacementsMm={displacementsMm}
            variant="modified"
            activeToolId={activeToolId}
            cameraPreset={cameraPreset}
            cameraRequestNonce={cameraRequestNonce}
            showTexture={showTexture}
            showWireframe={showWireframe}
            showLandmarks={showLandmarks}
            showMaskOverlay={showMaskOverlay}
            showCalipers={showCalipers}
            overlayOpacity={overlayOpacity}
            heatmapPalette={heatmapPalette}
            heatmapRangeMm={heatmapRangeMm}
            syncGroup
            captureHooksRef={captureHooksRef}
          />
        </div>
      </div>
    );
  }

  if (comparisonMode === "wipe") {
    return (
      <div
        ref={containerRef}
        className="relative w-full h-full bg-[var(--bg-canvas)] select-none overflow-hidden"
        onPointerMove={(e) => {
          if (draggingWipeRef.current) {
            updateWipeFromClientX(e.clientX);
          }
        }}
        onPointerUp={() => {
          draggingWipeRef.current = false;
        }}
        onPointerLeave={() => {
          draggingWipeRef.current = false;
        }}
      >
        {/* Right/Bottom layer: Modified (AFTER) */}
        <div className="absolute inset-0">
          <HeadMeshCanvas
            viewerId="wipe_after"
            mesh={mesh}
            weights={weights}
            landmarkMap={landmarkMap}
            basePositions={basePositions}
            editedPositions={editedPositions}
            displacementsMm={displacementsMm}
            variant="modified"
            activeToolId={activeToolId}
            cameraPreset={cameraPreset}
            cameraRequestNonce={cameraRequestNonce}
            showTexture={showTexture}
            showWireframe={showWireframe}
            showLandmarks={showLandmarks}
            showMaskOverlay={showMaskOverlay}
            showCalipers={showCalipers}
            overlayOpacity={overlayOpacity}
            heatmapPalette={heatmapPalette}
            heatmapRangeMm={heatmapRangeMm}
            syncGroup
            captureHooksRef={captureHooksRef}
          />
        </div>

        {/* Left/Top clipped layer: Original (BEFORE) */}
        <div
          className="absolute inset-0 pointer-events-none"
          style={{ clipPath: `inset(0 ${100 - wipePercent}% 0 0)` }}
        >
          <HeadMeshCanvas
            viewerId="wipe_before"
            mesh={mesh}
            weights={weights}
            landmarkMap={landmarkMap}
            basePositions={basePositions}
            editedPositions={editedPositions}
            displacementsMm={displacementsMm}
            variant="original"
            activeToolId={activeToolId}
            cameraPreset={cameraPreset}
            cameraRequestNonce={cameraRequestNonce}
            showTexture={showTexture}
            showWireframe={showWireframe}
            showLandmarks={showLandmarks}
            showMaskOverlay={false}
            showCalipers={showCalipers}
            overlayOpacity={overlayOpacity}
            heatmapPalette={heatmapPalette}
            heatmapRangeMm={heatmapRangeMm}
            syncGroup
            captureHooksRef={originalCaptureHooksRef}
          />
        </div>

        {/* Labels */}
        <div className="absolute top-3 left-3 z-20 rounded-md bg-slate-900/85 border border-slate-700 px-2.5 py-1 text-[11px] font-semibold text-slate-200">
          {t(language, "beforeLabel")}
        </div>
        <div className="absolute top-3 right-3 z-20 rounded-md bg-[var(--color-primary)]/90 border border-cyan-300/40 px-2.5 py-1 text-[11px] font-semibold text-white">
          {t(language, "afterLabel")}
        </div>

        {/* Draggable divider line + accessible single-pointer & keyboard controls */}
        <div
          className="absolute top-0 bottom-0 z-20 w-0.5 bg-[var(--color-primary-bright)] shadow-[0_0_10px_rgba(34,211,238,0.8)]"
          style={{ left: `${wipePercent}%` }}
        >
          <div
            role="slider"
            tabIndex={0}
            aria-label="Before and after wipe divider"
            aria-valuemin={5}
            aria-valuemax={95}
            aria-valuenow={Math.round(wipePercent)}
            onPointerDown={(e) => {
              e.stopPropagation();
              draggingWipeRef.current = true;
            }}
            onKeyDown={(e) => {
              if (e.key === "ArrowLeft") setWipePercent(wipePercent - 4);
              if (e.key === "ArrowRight") setWipePercent(wipePercent + 4);
            }}
            className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 flex items-center gap-0.5 rounded-full bg-[var(--bg-surface)] border-2 border-[var(--color-primary-bright)] px-1.5 py-1 shadow-xl cursor-ew-resize"
          >
            <button
              type="button"
              aria-label="Move wipe left"
              onClick={(e) => {
                e.stopPropagation();
                setWipePercent(wipePercent - 5);
              }}
              className="p-0.5 text-[var(--text-primary)] hover:text-[var(--color-primary-bright)]"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
            </button>
            <span className="text-[10px] font-mono-tabular px-1 text-[var(--color-primary-bright)]">
              {Math.round(wipePercent)}%
            </span>
            <button
              type="button"
              aria-label="Move wipe right"
              onClick={(e) => {
                e.stopPropagation();
                setWipePercent(wipePercent + 5);
              }}
              className="p-0.5 text-[var(--text-primary)] hover:text-[var(--color-primary-bright)]"
            >
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </div>
    );
  }

  // Single-canvas modes: modified | original | overlay | heatmap
  const variant =
    comparisonMode === "original"
      ? "original"
      : comparisonMode === "heatmap"
        ? "heatmap"
        : comparisonMode === "overlay"
          ? "overlay"
          : "modified";

  return (
    <div className="relative w-full h-full bg-[var(--bg-canvas)]">
      <div
        className={`absolute top-3 left-3 z-10 rounded-md px-2.5 py-1 text-[11px] font-semibold tracking-wider border ${
          variant === "original"
            ? "bg-slate-900/85 border-slate-700 text-slate-200"
            : variant === "heatmap"
              ? "bg-amber-950/90 border-amber-500/40 text-amber-200"
              : "bg-[var(--color-primary)]/90 border-cyan-300/40 text-white"
        }`}
      >
        {variant === "original"
          ? t(language, "beforeLabel")
          : variant === "heatmap"
            ? t(language, "mode_heatmap")
            : variant === "overlay"
              ? `${t(language, "beforeLabel")} + ${t(language, "afterLabel")}`
              : t(language, "afterLabel")}
      </div>

      {variant === "overlay" && (
        <div className="absolute bottom-3 left-3 z-10 rounded-lg bg-[var(--bg-surface)]/90 border border-[var(--border-subtle)] px-3 py-2 flex items-center gap-2.5 text-xs">
          <span className="text-[var(--text-secondary)]">
            {language === "tr" ? "Öncesi Opaklık" : "Before Overlay"}
          </span>
          <input
            type="range"
            min={0.1}
            max={0.9}
            step={0.05}
            value={overlayOpacity}
            onChange={(e) => setOverlayOpacity(Number(e.target.value))}
            className="w-24 accent-[var(--color-primary-bright)]"
          />
          <span className="font-mono-tabular text-[var(--text-primary)]">{Math.round(overlayOpacity * 100)}%</span>
        </div>
      )}

      <HeadMeshCanvas
        viewerId="main_single"
        mesh={mesh}
        weights={weights}
        landmarkMap={landmarkMap}
        basePositions={basePositions}
        editedPositions={editedPositions}
        displacementsMm={displacementsMm}
        variant={variant}
        activeToolId={activeToolId}
        cameraPreset={cameraPreset}
        cameraRequestNonce={cameraRequestNonce}
        showTexture={showTexture}
        showWireframe={showWireframe}
        showLandmarks={showLandmarks}
        showMaskOverlay={showMaskOverlay}
        showCalipers={showCalipers}
        overlayOpacity={overlayOpacity}
        heatmapPalette={heatmapPalette}
        heatmapRangeMm={heatmapRangeMm}
        captureHooksRef={variant === "original" ? originalCaptureHooksRef : captureHooksRef}
      />
    </div>
  );
};
