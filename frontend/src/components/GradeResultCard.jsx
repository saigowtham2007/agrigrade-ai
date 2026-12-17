import React, { useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  CircleDot,
  Clock,
  Columns2,
  Eye,
  FileText,
  Info,
  Layers,
  Ruler,
  ShieldAlert,
  Sparkles,
} from "lucide-react";
import { useI18n } from "../i18n/LanguageContext";
import BeforeAfterSlider from "./BeforeAfterSlider";
import ConfidenceGauge from "./ConfidenceGauge";
import MetricProgressBar from "./MetricProgressBar";

const GRADE_THEMES = {
  A: {
    badgeBg: "bg-emerald-600 text-white",
    cardBorder: "border-emerald-200/90",
    headerBg: "from-emerald-50/90 via-emerald-50/35 to-white",
    pillText: "text-emerald-800 bg-emerald-100/80 border-emerald-200",
    icon: CheckCircle2,
  },
  B: {
    badgeBg: "bg-amber-500 text-white",
    cardBorder: "border-amber-200/90",
    headerBg: "from-amber-50/90 via-amber-50/35 to-white",
    pillText: "text-amber-900 bg-amber-100/80 border-amber-200",
    icon: Sparkles,
  },
  C: {
    badgeBg: "bg-orange-500 text-white",
    cardBorder: "border-orange-200/90",
    headerBg: "from-orange-50/90 via-orange-50/35 to-white",
    pillText: "text-orange-900 bg-orange-100/80 border-orange-200",
    icon: Info,
  },
  Reject: {
    badgeBg: "bg-red-600 text-white",
    cardBorder: "border-red-200/90",
    headerBg: "from-red-50/90 via-red-50/35 to-white",
    pillText: "text-red-900 bg-red-100/80 border-red-200",
    icon: ShieldAlert,
  },
};

export default function GradeResultCard({
  result,
  previewUrl,
  isGrading,
  onOpenReceipt,
}) {
  const { t } = useI18n();
  const [imageViewMode, setImageViewMode] = useState("compare"); // compare | annotated | original

  if (isGrading) {
    return (
      <div className="agri-card flex h-full min-h-[520px] flex-col justify-between rounded-[24px] p-6">
        <div className="space-y-4">
          <div className="flex items-center justify-between gap-4">
            <div className="flex flex-1 items-center gap-3">
              <div className="h-16 w-16 animate-pulse rounded-2xl bg-emerald-100" />
              <div className="flex-1 space-y-2">
                <div className="h-4 w-40 animate-pulse rounded bg-[#eae4d7]" />
                <div className="h-3 w-52 animate-pulse rounded bg-[#f2ede3]" />
              </div>
            </div>
            <div className="h-20 w-20 animate-pulse rounded-2xl bg-[#f2ede3]" />
          </div>
          <div className="h-56 animate-pulse rounded-2xl bg-[#f5f0e6]" />
          <div className="space-y-3 pt-1">
            <div className="h-16 animate-pulse rounded-2xl bg-[#f5f0e6]" />
            <div className="h-16 animate-pulse rounded-2xl bg-[#f5f0e6]" />
            <div className="h-16 animate-pulse rounded-2xl bg-[#f5f0e6]" />
          </div>
        </div>
        <p className="pt-4 text-center text-xs font-medium text-[#5e6a60]">
          {t("grading.analyzingButton")}
        </p>
      </div>
    );
  }

  if (!result) {
    return (
      <div className="agri-card flex h-full min-h-[520px] flex-col items-center justify-center rounded-[24px] border-dashed border-[#d8d0c1] p-8 text-center">
        <div className="mb-4 flex h-16 w-16 items-center justify-center rounded-2xl border border-[#e7dfd1] bg-gradient-to-br from-emerald-50 to-amber-50 shadow-inner">
          <Sparkles className="h-7 w-7 text-emerald-700" />
        </div>
        <h2 className="font-[family-name:var(--font-display)] text-lg font-bold text-[#162019]">
          {t("results.emptyTitle")}
        </h2>
        <p className="mt-2 max-w-sm text-sm leading-relaxed text-[#5f6b61]">
          {t("results.emptyDesc")}
        </p>
        <div className="mt-6 grid w-full max-w-sm grid-cols-2 gap-3 text-left">
          <div className="agri-subcard rounded-2xl p-3.5">
            <p className="text-[11px] font-semibold uppercase tracking-wider text-emerald-800">
              {t("results.viewCompare")}
            </p>
            <p className="mt-1 text-xs text-[#5d685f]">
              {t("results.legendContour")} • {t("results.legendDarkSpot")}
            </p>
          </div>
          <div className="agri-subcard rounded-2xl p-3.5">
            <p className="text-[11px] font-semibold uppercase tracking-wider text-amber-800">
              {t("receipt.receiptId")}
            </p>
            <p className="mt-1 text-xs text-[#5d685f]">
              {t("receipt.scanVerify")}
            </p>
          </div>
        </div>
      </div>
    );
  }

  const theme = GRADE_THEMES[result.grade] || GRADE_THEMES.C;
  const GradeIcon = theme.icon;
  const confidencePct = Math.round((Number(result.confidence) || 0) * 100);
  const metrics = result.metrics || {};
  const originalSrc = previewUrl || result.original_thumbnail;
  const annotatedSrc = result.annotated_image;
  const calibration = result.calibration || result.defect_summary?.calibration || {};
  const isCoinCalibrated = Boolean(calibration.reference_marker_detected);

  return (
    <div
      className={`agri-card overflow-hidden rounded-[24px] border ${theme.cardBorder}`}
    >
      {/* Grade Hero Header with Circular Confidence Gauge */}
      <div
        className={`bg-gradient-to-br ${theme.headerBg} border-b border-[#ece6d9] p-5 sm:p-6`}
      >
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex min-w-0 flex-1 items-center gap-3.5">
            <div
              className={`flex h-16 min-w-[4rem] shrink-0 items-center justify-center rounded-2xl px-3 font-[family-name:var(--font-display)] text-2xl font-extrabold shadow-sm ${theme.badgeBg}`}
            >
              {result.grade === "Reject" ? "REJ" : result.grade}
            </div>

            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-1.5">
                <span
                  className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs font-semibold ${theme.pillText}`}
                >
                  <GradeIcon className="h-3.5 w-3.5" />
                  <span>{t(`grades.${result.grade}`)}</span>
                </span>
                {result.crop_type && (
                  <span className="rounded-full bg-[#f4efe5] px-2.5 py-0.5 text-xs font-medium text-[#4a564c]">
                    {t(`crops.${result.crop_type}`)}
                  </span>
                )}
              </div>

              <div className="mt-2 flex flex-wrap items-center gap-1.5">
                <span
                  className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-semibold ${
                    isCoinCalibrated
                      ? "border-cyan-200 bg-cyan-50 text-cyan-900"
                      : "border-[#dfd8c9] bg-white/85 text-[#5a665c]"
                  }`}
                >
                  {isCoinCalibrated ? (
                    <>
                      <CircleDot className="h-3 w-3 text-cyan-700" />
                      <span>
                        {t("results.coinCalibrated")}
                        {calibration.estimated_width_mm
                          ? ` (${Math.round(calibration.estimated_width_mm)}×${Math.round(
                              calibration.estimated_height_mm
                            )} mm)`
                          : ""}
                      </span>
                    </>
                  ) : (
                    <>
                      <Ruler className="h-3 w-3 text-[#6d796f]" />
                      <span>{t("results.relativeScale")}</span>
                    </>
                  )}
                </span>

                <span className="inline-flex items-center gap-1 rounded-full border border-[#dfd8c9] bg-white/85 px-2 py-0.5 font-[family-name:var(--font-mono)] text-[11px] font-medium text-[#526055]">
                  <Clock className="h-3 w-3 text-emerald-700" />
                  <span>
                    {Number(result.inference_time_ms).toFixed(1)} ms
                    {result.tta_used ? " • TTA" : ""}
                  </span>
                </span>
              </div>
            </div>
          </div>

          <ConfidenceGauge
            confidence={result.confidence}
            grade={result.grade}
            label={t("results.confidence")}
          />
        </div>
      </div>

      <div className="space-y-5 p-5 sm:p-6">
        {/* Manual Review Warning Banner */}
        {result.needs_manual_review && (
          <div
            role="alert"
            className="flex items-start gap-3 rounded-2xl border border-amber-300 bg-amber-50/95 p-4 text-amber-950"
          >
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-600" />
            <div>
              <p className="text-sm font-bold">{t("results.manualReviewTitle")}</p>
              <p className="mt-0.5 text-xs leading-relaxed text-amber-900/90">
                {t("results.manualReviewDesc")} ({confidencePct}%)
              </p>
            </div>
          </div>
        )}

        {/* Before / After Slider + Toggle Viewer */}
        {(annotatedSrc || originalSrc) && (
          <div className="overflow-hidden rounded-2xl border border-[#e4ddd0] bg-[#fcfaf5]">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#ece6d9] px-3 py-2.5">
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => setImageViewMode("compare")}
                  className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-semibold transition cursor-pointer ${
                    imageViewMode === "compare"
                      ? "bg-emerald-700 text-white shadow-xs"
                      : "border border-[#ddd5c6] bg-white text-[#4a564c] hover:bg-emerald-50"
                  }`}
                >
                  <Columns2 className="h-3.5 w-3.5" />
                  <span>{t("results.viewCompare")}</span>
                </button>
                <button
                  type="button"
                  onClick={() => setImageViewMode("annotated")}
                  className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-semibold transition cursor-pointer ${
                    imageViewMode === "annotated"
                      ? "bg-emerald-700 text-white shadow-xs"
                      : "border border-[#ddd5c6] bg-white text-[#4a564c] hover:bg-emerald-50"
                  }`}
                >
                  <Layers className="h-3.5 w-3.5" />
                  <span>{t("results.viewAnnotated")}</span>
                </button>
                <button
                  type="button"
                  onClick={() => setImageViewMode("original")}
                  className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-semibold transition cursor-pointer ${
                    imageViewMode === "original"
                      ? "bg-emerald-700 text-white shadow-xs"
                      : "border border-[#ddd5c6] bg-white text-[#4a564c] hover:bg-emerald-50"
                  }`}
                >
                  <Eye className="h-3.5 w-3.5" />
                  <span>{t("results.viewOriginal")}</span>
                </button>
              </div>
              <span className="font-[family-name:var(--font-mono)] text-[11px] text-[#6a756c]">
                {result.receipt_id}
              </span>
            </div>

            <div className="bg-[#151c17] p-2">
              {imageViewMode === "compare" && originalSrc && annotatedSrc ? (
                <BeforeAfterSlider
                  originalSrc={originalSrc}
                  annotatedSrc={annotatedSrc}
                  originalLabel={t("results.viewOriginal")}
                  annotatedLabel={t("results.viewAnnotated")}
                />
              ) : (
                <img
                  src={
                    imageViewMode === "annotated"
                      ? annotatedSrc || originalSrc
                      : originalSrc || annotatedSrc
                  }
                  alt={
                    imageViewMode === "annotated"
                      ? t("results.viewAnnotated")
                      : t("results.viewOriginal")
                  }
                  className="mx-auto max-h-72 w-full object-contain"
                />
              )}
            </div>

            {imageViewMode !== "original" && (
              <div className="flex flex-wrap items-center gap-3 border-t border-[#ece6d9] bg-white px-3 py-2 text-[11px] text-[#4c584e]">
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-xs bg-emerald-600" />
                  {t("results.legendContour")}
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-xs bg-red-600" />
                  {t("results.legendDarkSpot")}
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-xs bg-amber-500" />
                  {t("results.legendDiscolor")}
                </span>
                {isCoinCalibrated && (
                  <span className="inline-flex items-center gap-1.5">
                    <span className="h-2.5 w-2.5 rounded-full bg-cyan-500" />
                    {t("results.legendCoin")}
                  </span>
                )}
              </div>
            )}
          </div>
        )}

        {/* Quantitative Metrics Progress Bars with Grade A Threshold Ticks */}
        <div className="space-y-3">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-[#5b665d]">
            {t("results.metricsTitle")}
          </h3>
          <MetricProgressBar
            label={t("results.sizeScore")}
            helperText={t("results.sizeHelper")}
            value={metrics.size_score}
            gradeAThresholdPct={78}
          />
          <MetricProgressBar
            label={t("results.colorScore")}
            helperText={t("results.colorHelper")}
            value={metrics.color_score}
            gradeAThresholdPct={78}
          />
          <MetricProgressBar
            label={t("results.defectScore")}
            helperText={t("results.defectHelper")}
            value={metrics.defect_score}
            invertColors
            gradeAThresholdPct={20}
          />
        </div>

        {/* Diagnostic Explanation & Digital Receipt Action */}
        <div className="rounded-2xl border border-[#ece6d9] bg-[#faf7f0] p-4">
          <p className="text-xs font-semibold uppercase tracking-wider text-[#5b665d]">
            {t("results.explanationTitle")}
          </p>
          <p className="mt-1.5 text-sm leading-relaxed text-[#1f2c23]">
            {result.explanation}
          </p>
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-[#e5decb] pt-3">
            <span className="font-[family-name:var(--font-mono)] text-[11px] text-[#5d695f]">
              {t("results.automatedAssessment")}
            </span>

            {onOpenReceipt && (
              <button
                type="button"
                onClick={() => onOpenReceipt(result)}
                className="inline-flex items-center gap-1.5 rounded-xl bg-[#162019] px-4 py-2 text-xs font-bold text-white shadow-xs transition hover:bg-emerald-800 cursor-pointer"
              >
                <FileText className="h-3.5 w-3.5" />
                <span>{t("results.viewReceipt")}</span>
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
