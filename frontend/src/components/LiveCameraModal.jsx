import React, { useEffect, useRef, useState } from "react";
import { Camera, CircleDot, Lightbulb, X } from "lucide-react";
import { useI18n } from "../i18n/LanguageContext";

export default function LiveCameraModal({ isOpen, onClose, onCapture, onFallbackPicker }) {
  const { t } = useI18n();
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const [showCoinGuide, setShowCoinGuide] = useState(true);
  const [cameraError, setCameraError] = useState("");
  const [isReady, setIsReady] = useState(false);

  useEffect(() => {
    if (!isOpen) return undefined;
    const onKeyDown = (e) => {
      if (e.key === "Escape") onClose?.();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [isOpen, onClose]);

  useEffect(() => {
    if (!isOpen) return undefined;

    let cancelled = false;
    setCameraError("");
    setIsReady(false);

    async function startStream() {
      if (!navigator.mediaDevices?.getUserMedia) {
        setCameraError(t("grading.cameraUnavailable"));
        return;
      }
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: { ideal: "environment" },
            width: { ideal: 1280 },
            height: { ideal: 960 },
          },
          audio: false,
        });
        if (cancelled) {
          stream.getTracks().forEach((tr) => tr.stop());
          return;
        }
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
          setIsReady(true);
        }
      } catch {
        if (!cancelled) {
          setCameraError(t("grading.cameraUnavailable"));
        }
      }
    }

    startStream();

    return () => {
      cancelled = true;
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((tr) => tr.stop());
        streamRef.current = null;
      }
    };
  }, [isOpen, t]);

  if (!isOpen) return null;

  const handleSnapshot = () => {
    const video = videoRef.current;
    if (!video || !video.videoWidth || !video.videoHeight) return;

    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(
      (blob) => {
        if (!blob) return;
        const file = new File([blob], `agrigrade-capture-${Date.now()}.jpg`, {
          type: "image/jpeg",
        });
        onCapture(file);
        onClose();
      },
      "image/jpeg",
      0.92
    );
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-3 backdrop-blur-sm sm:p-6"
      role="dialog"
      aria-modal="true"
      aria-label={t("grading.cameraGuideTitle")}
    >
      <div className="w-full max-w-xl overflow-hidden rounded-3xl border border-white/15 bg-[#121914] text-white shadow-2xl">
        {/* Top bar */}
        <div className="flex items-center justify-between border-b border-white/10 px-4 py-3">
          <div>
            <h3 className="font-[family-name:var(--font-display)] text-sm font-bold sm:text-base">
              {t("grading.cameraGuideTitle")}
            </h3>
            <p className="text-[11px] text-emerald-300/90">
              {t("grading.captureTip")}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close camera"
            className="flex h-9 w-9 items-center justify-center rounded-full bg-white/10 text-white hover:bg-white/20 cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Camera Viewport with Framing + Coin Guide Overlay */}
        <div className="relative aspect-[4/3] w-full overflow-hidden bg-black">
          {!cameraError ? (
            <>
              <video
                ref={videoRef}
                playsInline
                muted
                className="h-full w-full object-cover"
              />

              {/* Live SVG Alignment Guide Overlay */}
              <div className="pointer-events-none absolute inset-0 flex items-center justify-center p-6 sm:p-10">
                <div className="relative h-full w-full rounded-2xl border-2 border-dashed border-emerald-400/75 shadow-[0_0_0_9999px_rgba(0,0,0,0.32)]">
                  {/* Corner Brackets */}
                  <span className="absolute -top-0.5 -left-0.5 h-6 w-6 rounded-tl-xl border-t-4 border-l-4 border-emerald-400" />
                  <span className="absolute -top-0.5 -right-0.5 h-6 w-6 rounded-tr-xl border-t-4 border-r-4 border-emerald-400" />
                  <span className="absolute -bottom-0.5 -left-0.5 h-6 w-6 rounded-bl-xl border-b-4 border-l-4 border-emerald-400" />
                  <span className="absolute -bottom-0.5 -right-0.5 h-6 w-6 rounded-br-xl border-b-4 border-r-4 border-emerald-400" />

                  <div className="absolute top-2.5 left-1/2 -translate-x-1/2 whitespace-nowrap rounded-full bg-black/65 px-3 py-1 text-[11px] font-medium text-emerald-200 backdrop-blur-xs">
                    {t("grading.cameraFrameHint")}
                  </div>

                  {/* Optional Coin Reference Marker Guide */}
                  {showCoinGuide && (
                    <div className="absolute right-3 bottom-3 flex flex-col items-center gap-1">
                      <div className="flex h-12 w-12 items-center justify-center rounded-full border-2 border-dashed border-amber-300 bg-amber-400/15 text-[10px] font-bold text-amber-200">
                        25mm
                      </div>
                      <span className="rounded bg-black/70 px-1.5 py-0.5 text-[10px] font-medium text-amber-200">
                        {t("grading.cameraCoinHint")}
                      </span>
                    </div>
                  )}
                </div>
              </div>
            </>
          ) : (
            <div className="flex h-full flex-col items-center justify-center p-6 text-center">
              <Lightbulb className="mb-3 h-10 w-10 text-amber-400" />
              <p className="max-w-sm text-sm text-white/90">{cameraError}</p>
              <button
                type="button"
                onClick={() => {
                  onClose();
                  onFallbackPicker?.();
                }}
                className="mt-4 rounded-xl bg-emerald-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-emerald-500 cursor-pointer"
              >
                {t("grading.takePhoto")}
              </button>
            </div>
          )}
        </div>

        {/* Footer Controls */}
        <div className="flex flex-wrap items-center justify-between gap-3 bg-[#17201a] px-4 py-3.5">
          <button
            type="button"
            onClick={() => setShowCoinGuide((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-2 text-xs font-semibold transition cursor-pointer ${
              showCoinGuide
                ? "border-amber-400/60 bg-amber-500/20 text-amber-200"
                : "border-white/15 bg-white/5 text-white/75"
            }`}
          >
            <CircleDot className="h-3.5 w-3.5" />
            <span>{t("grading.coinMarker")}</span>
          </button>

          <button
            type="button"
            disabled={!isReady || Boolean(cameraError)}
            onClick={handleSnapshot}
            className="inline-flex items-center gap-2 rounded-xl bg-emerald-600 px-5 py-2.5 text-sm font-bold text-white shadow-sm transition hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-45 cursor-pointer"
          >
            <Camera className="h-4 w-4" />
            <span>{t("grading.captureSnapshot")}</span>
          </button>
        </div>
      </div>
    </div>
  );
}
