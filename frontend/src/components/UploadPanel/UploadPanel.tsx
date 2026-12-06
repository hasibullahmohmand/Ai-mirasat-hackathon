import React from "react";
import { AlertTriangle, CheckCircle2, Film, Sparkles, Upload } from "lucide-react";
import { api } from "../../services/api";
import { useAppStore } from "../../stores/useAppStore";
import { MAX_UPLOAD_PHOTOS } from "../../types";
import { t } from "../../utils/i18n";

export const UploadPanel: React.FC<{ onTrySample: () => void; sampleLoading: boolean }> = ({
  onTrySample,
  sampleLoading,
}) => {
  const { language, uploadSession, uploading, uploadError, setUploadSession, setUploading, setUploadError } = useAppStore();
  const images = uploadSession?.images ?? [];
  const tr = language === "tr";

  const upload = async (files: File[], replacePhoto?: string, video = false) => {
    if (!files.length || useAppStore.getState().uploading) return;
    if (!video && images.length + files.length - (replacePhoto ? 1 : 0) > MAX_UPLOAD_PHOTOS) {
      setUploadError(t(language, "photoLimit"));
      return;
    }
    if (replacePhoto && files.length !== 1) {
      setUploadError(t(language, "onePerSlot"));
      return;
    }
    setUploading(true);
    setUploadError(null);
    try {
      const result = await api.uploadFiles(
        video ? { video: files[0] } : {}, uploadSession?.upload_id,
        video ? [] : files, replacePhoto,
      );
      setUploadSession(result);
    } catch (error) {
      setUploadError(error instanceof Error ? error.message : String(error));
    } finally {
      setUploading(false);
    }
  };

  return (
    <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-5 shadow-sm">
      <div className="mb-4 flex flex-wrap items-start justify-between gap-4">
        <div className="max-w-2xl">
          <h2 className="flex items-center gap-2 text-lg font-semibold">
            <Upload className="size-5 text-[var(--color-primary-bright)]" />
            {tr ? "Fotoğraflar" : "Photos"} ({images.length}/{MAX_UPLOAD_PHOTOS})
          </h2>
          <p className="mt-1 text-sm text-[var(--text-secondary)]">{t(language, "uploadSub")}</p>
          <p className="mt-1 text-xs text-[var(--text-secondary)]">{t(language, "photoGuidelines")}</p>
        </div>
        <button type="button" onClick={onTrySample} disabled={sampleLoading || uploading}
          className="flex items-center gap-2 rounded-lg border border-[var(--border-subtle)] px-3 py-2 text-xs disabled:opacity-50">
          <Sparkles className="size-4" />{t(language, "trySampleHead")}
        </button>
      </div>

      {uploadError && <p role="alert" className="mb-3 rounded-lg border border-red-500/40 p-3 text-sm text-red-300">{uploadError}</p>}
      {uploadSession?.messages.map((message) => (
        <p key={message.code} role="alert" className="mb-3 text-sm text-amber-400">{tr ? message.tr : message.en}</p>
      ))}

      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5" aria-label={tr ? "Fotoğraf galerisi" : "Photo gallery"}>
        {Array.from({ length: MAX_UPLOAD_PHOTOS }, (_, index) => {
          const photo = images[index];
          const label = photo ? `${t(language, "replaceFile")} ${photo.filename}` : (tr ? "Fotoğraf ekle" : "Add photos");
          return (
            <div key={photo?.slot ?? `empty-${index}`}
              className="min-w-0 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-3"
              onDragOver={(event) => event.preventDefault()}
              onDrop={(event) => {
                event.preventDefault();
                void upload(Array.from(event.dataTransfer.files), photo?.slot);
              }}>
              <label className="relative flex aspect-square cursor-pointer items-center justify-center overflow-hidden rounded-lg border border-dashed border-[var(--border-subtle)] focus-within:ring-2 focus-within:ring-cyan-400">
                {photo?.preview_url
                  ? <img src={photo.preview_url} alt={photo.filename} className="size-full object-cover" />
                  : <span className="flex flex-col items-center gap-2 text-xs text-[var(--text-secondary)]"><Upload className="size-6" />{label}</span>}
                <input type="file" accept="image/*" multiple={!photo} disabled={uploading}
                  aria-label={label} className="absolute inset-0 cursor-pointer opacity-0 disabled:cursor-wait"
                  onChange={(event) => {
                    void upload(Array.from(event.currentTarget.files ?? []), photo?.slot);
                    event.currentTarget.value = "";
                  }} />
              </label>
              {photo && (
                <div className="mt-2 text-xs">
                  <p className="flex items-center gap-1">
                    {photo.valid ? <CheckCircle2 className="size-3 shrink-0 text-emerald-400" /> : <AlertTriangle className="size-3 shrink-0 text-amber-400" />}
                    <span className="truncate" title={photo.filename}>{photo.filename}</span>
                  </p>
                  {photo.messages.map((message) => (
                    <p key={message.code} className="mt-1 text-[var(--text-secondary)]">{tr ? message.tr : message.en}</p>
                  ))}
                  <p className="mt-1 text-[var(--color-primary-bright)]">{t(language, "replaceFile")}</p>
                </div>
              )}
            </div>
          );
        })}
      </div>

      <div className="mt-4 rounded-lg border border-[var(--border-subtle)] p-3">
        <label className="flex flex-wrap items-center gap-3 text-sm">
          <Film className="size-5" />
          <span>{t(language, "slotVideo")} · {t(language, "videoAlternative")}</span>
          <input type="file" accept="video/*" disabled={uploading} aria-label={t(language, "slotVideo")} className="max-w-full text-xs"
            onChange={(event) => {
              void upload(Array.from(event.currentTarget.files ?? []), undefined, true);
              event.currentTarget.value = "";
            }} />
        </label>
        <p className="mt-1 text-xs text-[var(--text-secondary)]">{t(language, "slotVideoHint")}</p>
        {uploadSession?.video?.messages.map((message) => <p key={message.code} className="mt-2 text-xs">{tr ? message.tr : message.en}</p>)}
      </div>
      {uploading && <p role="status" className="mt-3 text-sm">{tr ? "Fotoğraflar kontrol ediliyor…" : "Checking uploads…"}</p>}
    </section>
  );
};
