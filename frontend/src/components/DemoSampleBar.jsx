import React from "react";
import { Sparkles } from "lucide-react";
import { useI18n } from "../i18n/LanguageContext";

const DEMO_SAMPLES = [
  {
    id: "onion_a",
    crop: "onion",
    gradePreview: "A",
    pillCls: "bg-emerald-100 text-emerald-800 border-emerald-200",
    labelKey: "demo.onionA",
    src: "/samples/onion_grade_a.png",
    filename: "demo_onion_grade_a.png",
    farmerName: "Ramesh Patil",
    lotId: "SIH-ONN-01",
    centerName: "Lasalgaon APMC",
    weightKg: "250",
  },
  {
    id: "onion_reject",
    crop: "onion",
    gradePreview: "Reject",
    pillCls: "bg-red-100 text-red-800 border-red-200",
    labelKey: "demo.onionReject",
    src: "/samples/onion_reject.png",
    filename: "demo_onion_reject.png",
    farmerName: "Suresh Jadhav",
    lotId: "SIH-ONN-02",
    centerName: "Lasalgaon APMC",
    weightKg: "140",
  },
  {
    id: "wheat_a",
    crop: "wheat",
    gradePreview: "A",
    pillCls: "bg-emerald-100 text-emerald-800 border-emerald-200",
    labelKey: "demo.wheatA",
    src: "/samples/wheat_grade_a.png",
    filename: "demo_wheat_grade_a.png",
    farmerName: "Harpreet Singh",
    lotId: "SIH-WHT-03",
    centerName: "Khanna Mandi",
    weightKg: "400",
  },
  {
    id: "rice_c",
    crop: "rice",
    gradePreview: "C",
    pillCls: "bg-orange-100 text-orange-800 border-orange-200",
    labelKey: "demo.riceC",
    src: "/samples/rice_grade_c.png",
    filename: "demo_rice_grade_c.png",
    farmerName: "Karthik Raja",
    lotId: "SIH-RIC-04",
    centerName: "Erode APMC",
    weightKg: "320",
  },
];

export default function DemoSampleBar({ disabled = false, onSelectDemo }) {
  const { t } = useI18n();

  return (
    <div className="rounded-2xl border border-[#e6dfd1] bg-[#fcfaf5] p-3.5">
      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
        <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#3f4c42]">
          <Sparkles className="h-3.5 w-3.5 text-amber-600" />
          <span>{t("demo.title")}</span>
        </span>
        <span className="rounded-full border border-amber-200 bg-amber-50 px-2 py-0.5 text-[10px] font-bold uppercase tracking-wider text-amber-900">
          {t("demo.badge")}
        </span>
      </div>

      <div className="flex gap-2 overflow-x-auto pb-1 sm:grid sm:grid-cols-4 sm:overflow-visible sm:pb-0">
        {DEMO_SAMPLES.map((sample) => (
          <button
            key={sample.id}
            type="button"
            disabled={disabled}
            onClick={() => onSelectDemo(sample)}
            className="group flex min-w-[140px] shrink-0 items-center gap-2 rounded-xl border border-[#dfd8c9] bg-white p-2 text-left transition-all duration-150 hover:-translate-y-0.5 hover:border-emerald-600/60 hover:shadow-xs active:translate-y-0 disabled:cursor-not-allowed disabled:opacity-50 sm:min-w-0 sm:flex-col sm:items-stretch cursor-pointer"
          >
            <div className="flex items-center justify-between gap-2">
              <img
                src={sample.src}
                alt={t(sample.labelKey)}
                className="h-9 w-9 shrink-0 rounded-lg border border-[#ebe5d8] bg-[#171d18] object-cover"
              />
              <span
                className={`rounded-md border px-1.5 py-0.5 font-[family-name:var(--font-mono)] text-[10px] font-bold ${sample.pillCls}`}
              >
                {sample.gradePreview}
              </span>
            </div>
            <span className="min-w-0 truncate text-[11px] font-semibold leading-tight text-[#1f2c23]">
              {t(sample.labelKey)}
            </span>
          </button>
        ))}
      </div>
    </div>
  );
}
