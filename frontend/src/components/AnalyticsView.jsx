import React, { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  Award,
  BarChart3,
  CheckCircle2,
  PackageCheck,
  RefreshCw,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { fetchStats } from "../api/gradeApi";
import { useI18n } from "../i18n/LanguageContext";

const GRADE_COLORS = {
  A: "#16a34a",
  B: "#d97706",
  C: "#ea580c",
  Reject: "#dc2626",
};

export default function AnalyticsView({ refreshTrigger }) {
  const { t } = useI18n();
  const [stats, setStats] = useState(null);
  const [cropFilter, setCropFilter] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState("");

  const loadStats = useCallback(async () => {
    setIsLoading(true);
    setError("");
    try {
      const data = await fetchStats({ cropType: cropFilter });
      setStats(data);
    } catch (err) {
      setError(err?.message || t("analytics.loadError"));
    } finally {
      setIsLoading(false);
    }
  }, [cropFilter, t]);

  useEffect(() => {
    loadStats();
  }, [loadStats, refreshTrigger]);

  const chartData = stats
    ? ["A", "B", "C", "Reject"].map((gradeKey) => ({
        grade: t(`grades.short${gradeKey}`),
        key: gradeKey,
        count: stats.grade_counts?.[gradeKey] || 0,
      }))
    : [];

  return (
    <div className="space-y-5">
      {/* Header + Crop Filter Pills */}
      <div className="agri-card flex flex-wrap items-center justify-between gap-3 rounded-[24px] p-5 sm:p-6">
        <div>
          <h2 className="font-[family-name:var(--font-display)] text-lg font-bold text-[#18221b] sm:text-xl">
            {t("analytics.title")}
          </h2>
          <p className="text-xs text-[#5d695f]">{t("analytics.subtitle")}</p>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {[
            { id: "", label: t("history.allCrops") },
            { id: "onion", label: t("crops.onion") },
            { id: "wheat", label: t("crops.wheat") },
            { id: "rice", label: t("crops.rice") },
          ].map((opt) => (
            <button
              key={opt.id || "all"}
              type="button"
              onClick={() => setCropFilter(opt.id)}
              className={`rounded-xl border px-3 py-1.5 text-xs font-semibold transition cursor-pointer ${
                cropFilter === opt.id
                  ? "border-emerald-700 bg-emerald-700 text-white"
                  : "border-[#dcd4c4] bg-[#fcfaf5] text-[#47534a] hover:bg-emerald-50"
              }`}
            >
              {opt.label}
            </button>
          ))}
          <button
            type="button"
            onClick={loadStats}
            aria-label="Refresh analytics"
            className="flex h-8 w-8 items-center justify-center rounded-xl border border-[#dcd4c4] bg-white text-[#47534a] hover:bg-emerald-50 cursor-pointer"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${isLoading ? "animate-spin" : ""}`} />
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-2xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-900">
          {error}
        </div>
      )}

      {isLoading && !stats ? (
        <div className="space-y-4" aria-label={t("analytics.loading")}>
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            {[0, 1, 2, 3].map((idx) => (
              <div key={idx} className="agri-card h-24 animate-pulse rounded-2xl p-4" />
            ))}
          </div>
          <div className="agri-card h-72 animate-pulse rounded-3xl p-5" />
        </div>
      ) : stats ? (
        <>
          {/* Summary KPI Cards */}
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <div className="rounded-2xl border border-[#e3dccf] bg-white p-4 shadow-xs">
              <div className="flex items-center justify-between text-[#5d695f]">
                <span className="text-xs font-semibold">{t("analytics.totalLots")}</span>
                <PackageCheck className="h-4 w-4 text-emerald-700" />
              </div>
              <p className="mt-2 font-[family-name:var(--font-display)] text-2xl font-extrabold text-[#18221b]">
                {stats.total_graded}
              </p>
            </div>

            <div className="rounded-2xl border border-emerald-200 bg-emerald-50/50 p-4 shadow-xs">
              <div className="flex items-center justify-between text-emerald-900">
                <span className="text-xs font-semibold">{t("analytics.gradeARate")}</span>
                <Award className="h-4 w-4 text-emerald-600" />
              </div>
              <p className="mt-2 font-[family-name:var(--font-display)] text-2xl font-extrabold text-emerald-800">
                {Math.round((stats.grade_a_rate || 0) * 100)}%
              </p>
            </div>

            <div className="rounded-2xl border border-amber-200 bg-amber-50/50 p-4 shadow-xs">
              <div className="flex items-center justify-between text-amber-900">
                <span className="text-xs font-semibold">
                  {t("analytics.manualReviewRate")}
                </span>
                <AlertTriangle className="h-4 w-4 text-amber-600" />
              </div>
              <p className="mt-2 font-[family-name:var(--font-display)] text-2xl font-extrabold text-amber-900">
                {Math.round((stats.manual_review_rate || 0) * 100)}%
              </p>
            </div>

            <div className="rounded-2xl border border-[#e3dccf] bg-white p-4 shadow-xs">
              <div className="flex items-center justify-between text-[#5d695f]">
                <span className="text-xs font-semibold">
                  {t("analytics.avgConfidence")}
                </span>
                <CheckCircle2 className="h-4 w-4 text-emerald-700" />
              </div>
              <p className="mt-2 font-[family-name:var(--font-display)] text-2xl font-extrabold text-[#18221b]">
                {Math.round((stats.average_confidence || 0) * 100)}%
              </p>
            </div>
          </div>

          {/* Charts & Commodity Breakdown */}
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
            <div className="min-w-0 rounded-3xl border border-[#e3dccf] bg-white p-5 shadow-xs lg:col-span-8">
              <div className="mb-4 flex items-center gap-2">
                <BarChart3 className="h-4 w-4 text-emerald-700" />
                <h3 className="font-[family-name:var(--font-display)] text-sm font-bold text-[#18221b]">
                  {t("analytics.distributionTitle")}
                </h3>
              </div>

              {stats.total_graded === 0 ? (
                <div className="flex h-60 items-center justify-center rounded-2xl border border-dashed border-[#e5decb] bg-[#fcfaf5] p-6 text-center text-sm text-[#5d695f]">
                  {t("analytics.noData")}
                </div>
              ) : (
                <div className="h-64 w-full min-w-0">
                  <ResponsiveContainer width="100%" height="100%" minWidth={0}>
                    <BarChart
                      data={chartData}
                      margin={{ top: 10, right: 16, left: -12, bottom: 0 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#ece6d9" />
                      <XAxis
                        dataKey="grade"
                        tick={{ fill: "#47534a", fontSize: 12 }}
                        axisLine={{ stroke: "#dcd4c4" }}
                      />
                      <YAxis
                        allowDecimals={false}
                        tick={{ fill: "#47534a", fontSize: 12 }}
                        axisLine={{ stroke: "#dcd4c4" }}
                      />
                      <Tooltip
                        contentStyle={{
                          borderRadius: "12px",
                          borderColor: "#dcd4c4",
                          fontSize: "12px",
                        }}
                      />
                      <Bar dataKey="count" radius={[10, 10, 0, 0]} maxBarSize={64}>
                        {chartData.map((entry) => (
                          <Cell
                            key={entry.key}
                            fill={GRADE_COLORS[entry.key] || "#16a34a"}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>

            <div className="rounded-3xl border border-[#e3dccf] bg-white p-5 shadow-xs lg:col-span-4">
              <h3 className="font-[family-name:var(--font-display)] text-sm font-bold text-[#18221b]">
                {t("analytics.cropBreakdownTitle")}
              </h3>
              <div className="mt-4 space-y-3">
                {[
                  { id: "onion", emoji: "🧅" },
                  { id: "wheat", emoji: "🌾" },
                  { id: "rice", emoji: "🍚" },
                ].map((crop) => {
                  const count = stats.crop_counts?.[crop.id] || 0;
                  const totalAll = Object.values(stats.crop_counts || {}).reduce(
                    (a, b) => a + b,
                    0
                  );
                  const pct = totalAll > 0 ? Math.round((count / totalAll) * 100) : 0;
                  return (
                    <div
                      key={crop.id}
                      className="rounded-2xl border border-[#ece6d9] bg-[#fcfaf5] p-3.5"
                    >
                      <div className="flex items-center justify-between text-sm font-semibold text-[#18221b]">
                        <span className="flex items-center gap-2">
                          <span>{crop.emoji}</span>
                          <span>{t(`crops.${crop.id}`)}</span>
                        </span>
                        <span className="font-[family-name:var(--font-mono)] text-xs">
                          {count} ({pct}%)
                        </span>
                      </div>
                      <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-[#e8e1d3]">
                        <div
                          className="h-full rounded-full bg-emerald-600 transition-all duration-500"
                          style={{ width: `${Math.max(pct, count > 0 ? 4 : 0)}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        </>
      ) : null}
    </div>
  );
}
