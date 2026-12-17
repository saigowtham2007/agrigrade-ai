import React from "react";

const STROKE_COLORS = {
  A: "#16a34a",
  B: "#d97706",
  C: "#ea580c",
  Reject: "#dc2626",
};

export default function ConfidenceGauge({ confidence = 0, grade = "A", label = "Confidence" }) {
  const clamped = Math.max(0, Math.min(1, Number(confidence) || 0));
  const pct = Math.round(clamped * 100);
  const size = 84;
  const stroke = 7;
  const radius = (size - stroke) / 2;
  const circumference = 2 * Math.PI * radius;
  const dashOffset = circumference * (1 - clamped);
  const strokeColor = STROKE_COLORS[grade] || "#15803d";

  return (
    <div
      className="relative flex flex-col items-center justify-center rounded-2xl border border-[#e7dfd1] bg-white/95 px-3 py-2 shadow-xs"
      aria-label={`${label}: ${pct}%`}
    >
      <div className="relative h-[74px] w-[74px] sm:h-[84px] sm:w-[84px]">
        <svg viewBox={`0 0 ${size} ${size}`} className="h-full w-full -rotate-90">
          <circle
            cx={size / 2}
            cy={size / 2}
            r={radius}
            fill="none"
            stroke="#ece6d9"
            strokeWidth={stroke}
          />
          <circle
            cx={size / 2}
            cy={size / 2}
            r={radius}
            fill="none"
            stroke={strokeColor}
            strokeWidth={stroke}
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={dashOffset}
            className="transition-all duration-700 ease-out"
          />
        </svg>
        <div className="absolute inset-0 flex flex-col items-center justify-center">
          <span className="font-[family-name:var(--font-mono)] text-base font-bold text-[#162019] sm:text-lg">
            {pct}%
          </span>
        </div>
      </div>
      <span className="mt-0.5 text-[10px] font-semibold uppercase tracking-wider text-[#5b665d]">
        {label}
      </span>
    </div>
  );
}
