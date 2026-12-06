import React, { useState } from "react";
import { Archive, Download, FileDown, ShieldAlert, Trash2 } from "lucide-react";
import { api } from "../../services/api";
import { useAppStore } from "../../stores/useAppStore";
import type { CameraPresetId, ExportResponse } from "../../types";
import { validCustomIpd } from "../../utils/measurements";
import { t } from "../../utils/i18n";
import type { CaptureHooks } from "../Viewer3D/HeadMeshCanvas";

const ALL_SIX_VIEWS: CameraPresetId[] = [
  "front",
  "right_diagonal",
  "right_profile",
  "left_diagonal",
  "left_profile",
  "bottom",
];

interface Props {
  captureHooksRef: React.MutableRefObject<CaptureHooks | null>;
  originalCaptureHooksRef: React.MutableRefObject<CaptureHooks | null>;
}

export const ExportPanel: React.FC<Props> = ({ captureHooksRef, originalCaptureHooksRef }) => {
  const {
    language,
    activeJobId,
    sliders,
    customIpdMm,
    clearSubjectData,
    setUploadError,
  } = useAppStore();

  const [busy, setBusy] = useState(false);
  const [exportRes, setExportRes] = useState<ExportResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [deleting, setDeleting] = useState(false);

  if (!activeJobId) return null;

  const handleGenerate = async () => {
    setBusy(true);
    setError(null);
    try {
      let snapshots: Record<string, string> = {};
      if (captureHooksRef.current?.captureBeforeAfterPresets) {
        snapshots = await captureHooksRef.current.captureBeforeAfterPresets(ALL_SIX_VIEWS);
      } else {
        if (captureHooksRef.current?.capturePresets) {
          const afterShots = await captureHooksRef.current.capturePresets(ALL_SIX_VIEWS);
          for (const [k, v] of Object.entries(afterShots)) {
            snapshots[`${k}_after`] = v;
          }
        }
        if (originalCaptureHooksRef.current?.capturePresets) {
          const beforeShots = await originalCaptureHooksRef.current.capturePresets(ALL_SIX_VIEWS);
          for (const [k, v] of Object.entries(beforeShots)) {
            snapshots[`${k}_before`] = v;
          }
        }
      }

      const res = await api.exportJob(activeJobId, {
        changes: sliders,
        custom_ipd_mm: validCustomIpd(customIpdMm),
        view_snapshots_base64: Object.keys(snapshots).length > 0 ? snapshots : undefined,
      });
      setExportRes(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleDelete = async () => {
    setDeleting(true);
    try {
      const result = await api.deleteJobData(activeJobId);
      setConfirmOpen(false);
      clearSubjectData();
      if (result.upload_link_known === false) {
        setUploadError(language === "tr"
          ? "Model ve çıktılar silindi. Bu eski işin kaynak fotoğraflarıyla eşleşmesi kayıtlı değildi."
          : "The mesh and exports were deleted. This older job had no saved link to its source photos.");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setDeleting(false);
    }
  };

  return (
    <div className="space-y-3">
      <h3 className="text-xs font-semibold text-[var(--text-primary)] flex items-center gap-1.5">
        <FileDown className="w-4 h-4 text-[var(--color-primary-bright)]" />
        {t(language, "exportTitle")}
      </h3>

      <button
        type="button"
        onClick={() => void handleGenerate()}
        disabled={busy}
        className="w-full inline-flex items-center justify-center gap-2 rounded-xl bg-[var(--color-accent)] px-3.5 py-2.5 text-xs font-semibold text-white hover:opacity-95 transition disabled:opacity-50 shadow-sm"
      >
        <Download className="w-4 h-4" />
        {busy ? (language === "tr" ? "Oluşturuluyor..." : "Generating...") : t(language, "generateExports")}
      </button>

      {error && (
        <p className="text-xs text-red-300 bg-red-500/10 border border-red-500/30 rounded-lg p-2">
          {error}
        </p>
      )}

      {exportRes && (
        <div className="space-y-2 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 p-2.5">
          {exportRes.bundle_zip_url && (
            <a
              href={exportRes.bundle_zip_url}
              download
              className="w-full inline-flex items-center justify-center gap-2 rounded-lg bg-[var(--color-primary)] px-3 py-2 text-xs font-semibold text-white hover:opacity-90"
            >
              <Archive className="w-4 h-4" />
              {t(language, "downloadAllZip")}
            </a>
          )}
          <div className="space-y-1 max-h-52 overflow-y-auto pr-1">
            {exportRes.files.map((f) => (
              <a
                key={f.name}
                href={f.download_url}
                download={f.name}
                className="flex items-center justify-between gap-2 rounded-lg border border-[var(--border-subtle)]/70 bg-[var(--bg-canvas)]/70 px-2.5 py-1.5 text-[11px] hover:border-[var(--color-primary)] transition"
              >
                <span className="truncate text-[var(--text-primary)]">
                  {language === "tr" ? f.label_tr : f.label_en}
                </span>
                <span className="font-mono-tabular text-[10px] text-[var(--color-primary-bright)] shrink-0">
                  {(f.size_bytes / 1024).toFixed(0)} KB
                </span>
              </a>
            ))}
          </div>
        </div>
      )}

      {/* Privacy compliance deletion */}
      <div className="pt-2 border-t border-[var(--border-subtle)]">
        <button
          type="button"
          onClick={() => setConfirmOpen(true)}
          className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg border border-red-500/40 bg-red-500/10 px-3 py-2 text-xs font-medium text-red-300 hover:bg-red-500/20 transition"
        >
          <Trash2 className="w-3.5 h-3.5" />
          {t(language, "deletePersonalData")}
        </button>
      </div>

      {confirmOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4"
          role="dialog"
          aria-modal="true"
          aria-label={t(language, "confirmDeleteTitle")}
        >
          <div className="max-w-md w-full rounded-2xl border border-red-500/40 bg-[var(--bg-surface)] p-5 shadow-2xl space-y-3">
            <div className="flex items-center gap-2 text-red-400">
              <ShieldAlert className="w-5 h-5 shrink-0" />
              <h4 className="text-sm font-semibold">{t(language, "confirmDeleteTitle")}</h4>
            </div>
            <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
              {t(language, "confirmDeleteDesc")}
            </p>
            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setConfirmOpen(false)}
                className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-1.5 text-xs font-medium text-[var(--text-primary)]"
              >
                {t(language, "cancel")}
              </button>
              <button
                type="button"
                disabled={deleting}
                onClick={() => void handleDelete()}
                className="rounded-lg bg-[var(--color-destructive)] px-3 py-1.5 text-xs font-semibold text-white hover:opacity-90 disabled:opacity-50"
              >
                {deleting ? "..." : t(language, "confirmDeleteYes")}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
