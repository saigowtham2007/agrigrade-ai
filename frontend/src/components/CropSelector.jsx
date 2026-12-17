import React from "react";
import { Check } from "lucide-react";
import { useI18n } from "../i18n/LanguageContext";

const CROP_OPTIONS = [
  { id: "onion", emoji: "🧅" },
  { id: "wheat", emoji: "🌾" },
  { id: "rice", emoji: "🍚" },
];

export default function CropSelector({ selectedCrop, onSelect, disabled = false }) {
  const { t } = useI18n();

  return (
    <div>
      <div className="mb-2.5 flex items-center justify-between gap-2">
        <span className="text-xs font-semibold uppercase tracking-wider text-[#5b665d]">
          {t("grading.step1Title")}
        </span>
        <span className="rounded-full border border-emerald-200/80 bg-emerald-50/90 px-2.5 py-0.5 text-[11px] font-medium text-emerald-800">
          {t("grading.standardBadge")}
        </span>
      </div>

      <div
        className="grid grid-cols-3 gap-2.5 rounded-2xl bg-[#f5f0e6] p-1.5"
        role="radiogroup"
        aria-label="Crop type selector"
      >
        {CROP_OPTIONS.map((crop) => {
          const isSelected = selectedCrop === crop.id;
          return (
            <button
              key={crop.id}
              type="button"
              role="radio"
              aria-checked={isSelected}
              disabled={disabled}
              onClick={() => onSelect(crop.id)}
              className={`group relative flex flex-col items-start rounded-xl border p-2.5 text-left transition-all duration-200 focus:outline-none focus-visible:ring-2 focus-visible:ring-emerald-600 sm:p-3 ${
                isSelected
                  ? "border-emerald-600/70 bg-white shadow-sm shadow-emerald-950/10"
                  : "border-transparent bg-transparent hover:bg-white/60"
              } ${disabled ? "cursor-not-allowed opacity-60" : "cursor-pointer"}`}
            >
              <div className="flex w-full items-center justify-between">
                <span className="text-xl leading-none" aria-hidden="true">
                  {crop.emoji}
                </span>
                <span
                  className={`flex h-4 w-4 items-center justify-center rounded-full transition-all ${
                    isSelected
                      ? "bg-emerald-600 text-white scale-100"
                      : "border border-[#d2c9b8] bg-white/80 text-transparent scale-90"
                  }`}
                >
                  <Check className="h-2.5 w-2.5 stroke-[3]" />
                </span>
              </div>
              <span className="mt-1.5 font-[family-name:var(--font-display)] text-sm font-bold text-[#162019]">
                {t(`crops.${crop.id}`)}
              </span>
              <span className="mt-0.5 hidden text-[11px] leading-tight text-[#667268] sm:block">
                {t(`crops.${crop.id}Desc`)}
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
