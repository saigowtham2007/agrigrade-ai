import React, { useRef, useState } from "react";
import {
  Camera,
  CircleDot,
  Focus,
  ImagePlus,
  Lightbulb,
  UploadCloud,
  Video,
  X,
} from "lucide-react";
import { useI18n } from "../i18n/LanguageContext";
import LiveCameraModal from "./LiveCameraModal";

function formatFileSize(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 KB";
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export default function UploadZone({
  selectedFile,
  previewUrl,
  isGrading,
  onFileSelected,
  onClear,
}) {
  const { t } = useI18n();
  const [isDragging, setIsDragging] = useState(false);
  const [showGuideOverlay, setShowGuideOverlay] = useState(true);
  const [showCoinMarker, setShowCoinMarker] = useState(true);
  const [isLiveCameraOpen, setIsLiveCameraOpen] = useState(false);

  const galleryInputRef = useRef(null);
  const cameraInputRef = useRef(null);

  const handleFiles = (fileList) => {
    if (!fileList || fileList.length === 0) return;
    onFileSelected(fileList[0]);
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (!isGrading) setIsDragging(true);
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
    if (isGrading) return;
    handleFiles(e.dataTransfer?.files);
  };

  return (
    <div>
      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
        <span className="text-xs font-semibold uppercase tracking-wider text-[#5b665d]">
          {t("grading.step2Title")}
        </span>
        <span className="font-[family-name:var(--font-mono)] text-[11px] text-[#6d786f]">
          {t("grading.fileLimits")}
        </span>
      </div>

      {/* Hidden inputs for gallery upload and native mobile rear camera capture */}
      <input
        ref={galleryInputRef}
        type="file"
        accept="image/jpeg,image/png,image/webp,image/bmp,image/*"
        className="hidden"
        onChange={(e) => {
          handleFiles(e.target.files);
          e.target.value = "";
        }}
      />
      <input
        ref={cameraInputRef}
        type="file"
        accept="image/*"
        capture="environment"
        className="hidden"
        onChange={(e) => {
          handleFiles(e.target.files);
          e.target.value = "";
        }}
      />

      {/* Capture Tips + Alignment Toggle Strip */}
      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-amber-200/80 bg-amber-50/70 px-3 py-2 text-xs text-amber-950">
        <div className="flex items-start gap-2">
          <Lightbulb className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-600" />
          <div>
            <p className="font-semibold">{t("grading.captureTip")}</p>
            <p className="text-[11px] text-amber-900/80">{t("grading.captureTipCoin")}</p>
          </div>
        </div>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setShowGuideOverlay((v) => !v)}
            className={`inline-flex items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-semibold transition cursor-pointer ${
              showGuideOverlay
                ? "border-emerald-600/40 bg-emerald-100/80 text-emerald-900"
                : "border-[#dcd4c4] bg-white text-[#5a665c]"
            }`}
          >
            <Focus className="h-3 w-3" />
            <span>{t("grading.showAlignmentGuide")}</span>
          </button>
          {showGuideOverlay && (
            <button
              type="button"
              onClick={() => setShowCoinMarker((v) => !v)}
              className={`inline-flex items-center gap-1 rounded-lg border px-2 py-1 text-[11px] font-semibold transition cursor-pointer ${
                showCoinMarker
                  ? "border-amber-500/50 bg-amber-100 text-amber-950"
                  : "border-[#dcd4c4] bg-white text-[#5a665c]"
              }`}
            >
              <CircleDot className="h-3 w-3" />
              <span>{t("grading.coinMarker")}</span>
            </button>
          )}
        </div>
      </div>

      {!selectedFile ? (
        <div
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          className={`relative flex flex-col items-center justify-center rounded-2xl border-2 border-dashed px-4 py-7 text-center transition-all duration-200 ${
            isDragging
              ? "scale-[1.01] border-emerald-600 bg-emerald-50/70"
              : "border-[#d8d0c1] bg-[#fcfaf5] hover:border-emerald-500/70 hover:bg-white"
          }`}
        >
          {/* Optional Alignment Framing Guide inside dropzone */}
          {showGuideOverlay && (
            <div className="pointer-events-none absolute inset-3 rounded-xl border border-dashed border-emerald-600/30">
              <span className="absolute top-0 left-0 h-3.5 w-3.5 rounded-tl border-t-2 border-l-2 border-emerald-600/60" />
              <span className="absolute top-0 right-0 h-3.5 w-3.5 rounded-tr border-t-2 border-r-2 border-emerald-600/60" />
              <span className="absolute bottom-0 left-0 h-3.5 w-3.5 rounded-bl border-b-2 border-l-2 border-emerald-600/60" />
              <span className="absolute right-0 bottom-0 h-3.5 w-3.5 rounded-br border-b-2 border-r-2 border-emerald-600/60" />
              {showCoinMarker && (
                <div className="absolute right-2.5 bottom-2.5 flex h-9 w-9 items-center justify-center rounded-full border border-dashed border-amber-600/60 bg-amber-100/50 text-[9px] font-bold text-amber-900">
                  25mm
                </div>
              )}
            </div>
          )}

          <div className="mb-3 flex h-13 w-13 items-center justify-center rounded-2xl bg-gradient-to-br from-emerald-100 to-amber-100 text-emerald-800 shadow-inner">
            <UploadCloud className="h-6 w-6" />
          </div>

          <p className="font-[family-name:var(--font-display)] text-base font-semibold text-[#18221b]">
            {t("grading.dropTitle")}
          </p>

          <div className="mt-4 grid w-full max-w-md grid-cols-1 gap-2 sm:grid-cols-3">
            <button
              type="button"
              disabled={isGrading}
              onClick={() => setIsLiveCameraOpen(true)}
              className="flex items-center justify-center gap-1.5 rounded-xl bg-emerald-700 px-3 py-2.5 text-xs font-semibold text-white shadow-xs transition hover:bg-emerald-800 active:scale-[0.99] disabled:opacity-50 cursor-pointer"
            >
              <Video className="h-4 w-4 shrink-0" />
              <span>{t("grading.liveCamera")}</span>
            </button>

            <button
              type="button"
              disabled={isGrading}
              onClick={() => cameraInputRef.current?.click()}
              className="flex items-center justify-center gap-1.5 rounded-xl border border-emerald-700/30 bg-emerald-50 px-3 py-2.5 text-xs font-semibold text-emerald-900 shadow-xs transition hover:bg-emerald-100 active:scale-[0.99] disabled:opacity-50 cursor-pointer"
            >
              <Camera className="h-4 w-4 shrink-0" />
              <span>{t("grading.takePhoto")}</span>
            </button>

            <button
              type="button"
              disabled={isGrading}
              onClick={() => galleryInputRef.current?.click()}
              className="flex items-center justify-center gap-1.5 rounded-xl border border-[#d6cebf] bg-white px-3 py-2.5 text-xs font-semibold text-[#1f2c23] shadow-xs transition hover:border-emerald-600/50 hover:bg-emerald-50/40 active:scale-[0.99] disabled:opacity-50 cursor-pointer"
            >
              <ImagePlus className="h-4 w-4 shrink-0 text-emerald-700" />
              <span>{t("grading.browseFile")}</span>
            </button>
          </div>
        </div>
      ) : (
        <div className="overflow-hidden rounded-2xl border border-[#dfd8c9] bg-white shadow-xs">
          <div className="relative aspect-[4/3] w-full overflow-hidden bg-[#171d18]">
            {previewUrl && (
              <img
                src={previewUrl}
                alt="Selected produce preview"
                className="h-full w-full object-contain"
              />
            )}

            {/* Alignment overlay on preview card */}
            {showGuideOverlay && !isGrading && (
              <div className="pointer-events-none absolute inset-4 rounded-xl border border-dashed border-emerald-400/60">
                <span className="absolute top-0 left-0 h-4 w-4 rounded-tl border-t-2 border-l-2 border-emerald-400" />
                <span className="absolute top-0 right-0 h-4 w-4 rounded-tr border-t-2 border-r-2 border-emerald-400" />
                <span className="absolute bottom-0 left-0 h-4 w-4 rounded-bl border-b-2 border-l-2 border-emerald-400" />
                <span className="absolute right-0 bottom-0 h-4 w-4 rounded-br border-b-2 border-r-2 border-emerald-400" />
                {showCoinMarker && (
                  <div className="absolute right-2 bottom-2 flex h-10 w-10 items-center justify-center rounded-full border border-dashed border-amber-300/80 bg-black/35 text-[9px] font-bold text-amber-200">
                    25mm
                  </div>
                )}
              </div>
            )}

            {isGrading && (
              <div className="pointer-events-none absolute inset-0 bg-emerald-950/20 backdrop-blur-[1px]">
                <div className="animate-scan-beam h-1/4 w-full border-b-2 border-emerald-300 bg-gradient-to-b from-transparent via-emerald-400/45 to-transparent" />
              </div>
            )}

            {!isGrading && (
              <button
                type="button"
                onClick={onClear}
                aria-label="Remove image"
                className="absolute top-3 right-3 flex h-9 w-9 items-center justify-center rounded-full bg-black/65 text-white backdrop-blur-md transition hover:bg-black/85 cursor-pointer"
              >
                <X className="h-4 w-4" />
              </button>
            )}
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#ece6d9] bg-[#fcfaf5] px-4 py-3">
            <div className="min-w-0">
              <p className="truncate text-sm font-semibold text-[#18221b]">
                {selectedFile.name}
              </p>
              <p className="font-[family-name:var(--font-mono)] text-xs text-[#657268]">
                {formatFileSize(selectedFile.size)} • {t("grading.readyForInspection")}
              </p>
            </div>
            {!isGrading && (
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => setIsLiveCameraOpen(true)}
                  className="inline-flex items-center gap-1 rounded-lg border border-[#d6cebf] bg-white px-2.5 py-1.5 text-xs font-semibold text-[#1f2c23] hover:border-emerald-600 cursor-pointer"
                >
                  <Video className="h-3.5 w-3.5 text-emerald-700" />
                  <span>{t("grading.retake")}</span>
                </button>
                <button
                  type="button"
                  onClick={() => galleryInputRef.current?.click()}
                  className="inline-flex items-center gap-1 rounded-lg border border-[#d6cebf] bg-white px-2.5 py-1.5 text-xs font-semibold text-[#1f2c23] hover:border-emerald-600 cursor-pointer"
                >
                  <ImagePlus className="h-3.5 w-3.5 text-emerald-700" />
                  <span>{t("grading.replace")}</span>
                </button>
              </div>
            )}
          </div>
        </div>
      )}

      <LiveCameraModal
        isOpen={isLiveCameraOpen}
        onClose={() => setIsLiveCameraOpen(false)}
        onCapture={onFileSelected}
        onFallbackPicker={() => cameraInputRef.current?.click()}
      />
    </div>
  );
}
