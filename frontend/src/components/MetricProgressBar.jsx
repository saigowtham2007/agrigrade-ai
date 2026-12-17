import React, { useState } from "react";
import { Info } from "lucide-react";
import { useI18n } from "../i18n/LanguageContext";

function getBarColorClass(value, invertColors) {
  if (invertColors) {
    if (value <= 0.2) return "bg-emerald-500";
    if (value <= 0.45) return "bg-amber-500";
    if (value <= 0.65) return "bg-orange-500";
    return "bg-red-600";
  }
  if (value >= 0.78) return "bg-emerald-500";
  if (value >= 0.58) return "bg-amber-500";
  if (value >= 0.38) return "bg-orange-500";
  return "bg-red-600";
}

function getStatusKey(value, invertColors) {
  if (invertColors) {
    if (value <= 0.15) return "metricsStatus.clean";
    if (value <= 0.35) return "metricsStatus.minorSpots";
    if (value <= 0.6) return "metricsStatus.moderateDefects";
    return "metricsStatus.severeDefects";
  }
  if (value >= 0.8) return "metricsStatus.optimal";
  if (value >= 0.6) return "metricsStatus.good";
  if (value >= 0.4) return "metricsStatus.fair";
  return "metricsStatus.low";
}

export default function MetricProgressBar({
  label,
  helperText,
  value = 0,
  invertColors = false,
  gradeAThresholdPct = null,
}) {
  const { t } = useI18n();
  const [showTip, setShowTip] = useState(false);

  const clamped = Math.max(0, Math.min(1, Number(value) || 0));
  const pct = Math.round(clamped * 100);
  const barColor = getBarColorClass(clamped, invertColors);
  const statusTag = t(getStatusKey(clamped, invertColors));
  const tickPct = gradeAThresholdPct ?? (invertColors ? 20 : 78);

  return (
    <div className="rounded-2xl border border-[#ece6d9] bg-[#fcfaf5] p-3.5 transition hover:border-[#dcd4c4]">
      <div className="flex items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-1.5">
          <span className="truncate text-sm font-semibold text-[#162019]">{label}</span>
          {helperText && (
            <button
              type="button"
              onClick={() => setShowTip((s) => !s)}
              onMouseEnter={() => setShowTip(true)}
              onMouseLeave={() => setShowTip(false)}
              aria-label={`${label}: ${helperText}`}
              aria-expanded={showTip}
              className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-[#707d73] hover:bg-[#ece6d9] hover:text-[#162019] focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-600 cursor-pointer"
            >
              <Info className="h-3.5 w-3.5" />
            </button>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-2">
          <span className="rounded-lg border border-[#e3dccf] bg-white px-2 py-0.5 text-[11px] font-semibold text-[#47534a]">
            {statusTag}
          </span>
          <span className="font-[family-name:var(--font-mono)] text-sm font-bold text-[#162019]">
            {pct}%
          </span>
        </div>
      </div>

      {showTip && helperText && (
        <p className="mt-1.5 rounded-lg bg-white/90 px-2.5 py-1.5 text-[11px] text-[#536056] border border-[#eae3d6]">
          {helperText}
        </p>
      )}

      {/* Progress Bar + Grade A Target Tick Marker */}
      <div className="relative mt-2.5">
        <div
          className="h-2.5 w-full overflow-hidden rounded-full bg-[#e8e1d3]"
          role="progressbar"
          aria-valuenow={pct}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-label={label}
        >
          <div
            className={`h-full rounded-full transition-all duration-500 ease-out ${barColor}`}
            style={{ width: `${Math.max(pct, 3)}%` }}
          />
        </div>

        {/* Grade A threshold tick */}
        <div
          className="pointer-events-none absolute -top-0.5 bottom-0 w-0.5 bg-[#162019]/55"
          style={{ left: `${tickPct}%` }}
          title={
            invertColors
              ? `${t("results.gradeATargetMax")} ${tickPct}%`
              : `${t("results.gradeATargetMin")} ${tickPct}%`
          }
        />
      </div>

      <div className="mt-1 flex items-center justify-between text-[10px] text-[#6d796f]">
        <span>0%</span>
        <span className="font-[family-name:var(--font-mono)]">
          {invertColors
            ? `${t("results.gradeATargetMax")} ${tickPct}%`
            : `${t("results.gradeATargetMin")} ${tickPct}%`}
        </span>
      </div>
    </div>
  );
}
