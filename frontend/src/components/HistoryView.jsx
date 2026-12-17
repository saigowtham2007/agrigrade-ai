import React, { useCallback, useEffect, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  FileText,
  History as HistoryIcon,
  RefreshCw,
  Search,
} from "lucide-react";
import { fetchHistory, fetchHistoryRecord } from "../api/gradeApi";
import { useI18n } from "../i18n/LanguageContext";

const GRADE_PILL_CLASSES = {
  A: "bg-emerald-600 text-white",
  B: "bg-amber-500 text-white",
  C: "bg-orange-500 text-white",
  Reject: "bg-red-600 text-white",
};

function formatDate(iso) {
  try {
    return new Date(iso).toLocaleString(undefined, {
      month: "short",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return iso;
  }
}

export default function HistoryView({ onOpenReceipt, refreshTrigger }) {
  const { t } = useI18n();
  const [items, setItems] = useState([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(1);
  const [totalPages, setTotalPages] = useState(1);
  const [cropFilter, setCropFilter] = useState("");
  const [gradeFilter, setGradeFilter] = useState("");
  const [searchInput, setSearchInput] = useState("");
  const [debouncedSearch, setDebouncedSearch] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    const timer = setTimeout(() => {
      setDebouncedSearch(searchInput);
      setPage(1);
    }, 250);
    return () => clearTimeout(timer);
  }, [searchInput]);

  const loadHistory = useCallback(async () => {
    setIsLoading(true);
    setError("");
    try {
      const data = await fetchHistory({
        page,
        pageSize: 10,
        cropType: cropFilter,
        grade: gradeFilter,
        search: debouncedSearch,
      });
      setItems(data.items || []);
      setTotal(data.total || 0);
      setTotalPages(data.total_pages || 1);
    } catch (err) {
      setError(err?.message || t("history.loadError"));
    } finally {
      setIsLoading(false);
    }
  }, [page, cropFilter, gradeFilter, debouncedSearch, t]);

  useEffect(() => {
    loadHistory();
  }, [loadHistory, refreshTrigger]);

  const handleOpen = async (item) => {
    try {
      const fresh = await fetchHistoryRecord(item.receipt_id);
      onOpenReceipt(fresh);
    } catch {
      onOpenReceipt(item);
    }
  };

  return (
    <div className="space-y-5">
      {/* Header + Filters Card */}
      <div className="agri-card rounded-[24px] p-5 sm:p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="font-[family-name:var(--font-display)] text-lg font-bold text-[#18221b] sm:text-xl">
              {t("history.title")}
            </h2>
            <p className="text-xs text-[#5d695f]">{t("history.subtitle")}</p>
          </div>
          <button
            type="button"
            onClick={loadHistory}
            disabled={isLoading}
            className="inline-flex items-center gap-1.5 rounded-xl border border-[#d6cebf] bg-white px-3 py-2 text-xs font-semibold text-[#1f2c23] hover:bg-emerald-50 cursor-pointer"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${isLoading ? "animate-spin" : ""}`} />
            <span>{total}</span>
          </button>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-2.5 sm:grid-cols-12">
          <div className="relative sm:col-span-6">
            <Search className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-[#6b776d]" />
            <input
              type="text"
              value={searchInput}
              onChange={(e) => setSearchInput(e.target.value)}
              placeholder={t("history.searchPlaceholder")}
              className="w-full rounded-xl border border-[#dcd4c4] bg-[#fcfaf5] py-2.5 pr-3 pl-9 text-sm text-[#18221b] placeholder:text-[#7c877d] focus:border-emerald-600 focus:bg-white focus:outline-none"
            />
          </div>

          <select
            value={cropFilter}
            onChange={(e) => {
              setCropFilter(e.target.value);
              setPage(1);
            }}
            aria-label="Filter by crop"
            className="rounded-xl border border-[#dcd4c4] bg-[#fcfaf5] px-3 py-2.5 text-sm font-medium text-[#18221b] focus:border-emerald-600 focus:bg-white focus:outline-none sm:col-span-3"
          >
            <option value="">{t("history.allCrops")}</option>
            <option value="onion">{t("crops.onion")}</option>
            <option value="wheat">{t("crops.wheat")}</option>
            <option value="rice">{t("crops.rice")}</option>
          </select>

          <select
            value={gradeFilter}
            onChange={(e) => {
              setGradeFilter(e.target.value);
              setPage(1);
            }}
            aria-label="Filter by grade"
            className="rounded-xl border border-[#dcd4c4] bg-[#fcfaf5] px-3 py-2.5 text-sm font-medium text-[#18221b] focus:border-emerald-600 focus:bg-white focus:outline-none sm:col-span-3"
          >
            <option value="">{t("history.allGrades")}</option>
            <option value="A">{t("grades.shortA")}</option>
            <option value="B">{t("grades.shortB")}</option>
            <option value="C">{t("grades.shortC")}</option>
            <option value="Reject">{t("grades.shortReject")}</option>
          </select>
        </div>
      </div>

      {error && (
        <div className="rounded-2xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-900">
          {error}
        </div>
      )}

      {/* Records List */}
      {isLoading ? (
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2" aria-label={t("history.loading")}>
          {[0, 1, 2, 3].map((idx) => (
            <div
              key={idx}
              className="agri-card flex items-center gap-3.5 rounded-2xl p-3.5"
            >
              <div className="h-20 w-20 shrink-0 animate-pulse rounded-xl bg-[#ede7da]" />
              <div className="flex-1 space-y-2">
                <div className="h-4 w-28 animate-pulse rounded bg-[#ede7da]" />
                <div className="h-3 w-40 animate-pulse rounded bg-[#f4efe5]" />
                <div className="h-3 w-24 animate-pulse rounded bg-[#f4efe5]" />
              </div>
            </div>
          ))}
        </div>
      ) : items.length === 0 ? (
        <div className="flex flex-col items-center justify-center rounded-3xl border border-dashed border-[#d9d1c2] bg-white/75 p-10 text-center">
          <HistoryIcon className="mb-3 h-8 w-8 text-[#7d897f]" />
          <p className="text-sm font-medium text-[#5d695f]">{t("history.empty")}</p>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          {items.map((item) => {
            const badgeCls =
              GRADE_PILL_CLASSES[item.grade] || GRADE_PILL_CLASSES.C;
            const confPct = Math.round((Number(item.confidence) || 0) * 100);
            return (
              <div
                key={item.receipt_id}
                className="flex items-center gap-3.5 rounded-2xl border border-[#e3dccf] bg-white p-3.5 shadow-xs transition hover:border-emerald-300"
              >
                <img
                  src={item.annotated_image || item.original_thumbnail}
                  alt={item.receipt_id}
                  className="h-20 w-20 shrink-0 rounded-xl border border-[#ece6d9] bg-[#161c17] object-cover"
                />

                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span
                      className={`rounded-lg px-2 py-0.5 font-[family-name:var(--font-display)] text-xs font-bold ${badgeCls}`}
                    >
                      {item.grade}
                    </span>
                    <span className="rounded-md bg-[#f4efe5] px-2 py-0.5 text-[11px] font-semibold capitalize text-[#4a564c]">
                      {t(`crops.${item.crop_type}`)}
                    </span>
                    <span className="font-[family-name:var(--font-mono)] text-xs font-semibold text-[#18221b]">
                      {confPct}%
                    </span>
                  </div>

                  <p className="mt-1 truncate font-[family-name:var(--font-mono)] text-xs font-bold text-[#18221b]">
                    {item.receipt_id}
                  </p>
                  <p className="truncate text-xs text-[#5d695f]">
                    {[
                      item.farmer_name,
                      item.lot_id,
                      item.center_name,
                      item.weight_kg ? `${item.weight_kg} kg` : null,
                    ]
                      .filter(Boolean)
                      .join(" • ") || formatDate(item.timestamp)}
                  </p>
                  <p className="mt-0.5 text-[11px] text-[#7a857b]">
                    {formatDate(item.timestamp)}
                  </p>
                </div>

                <button
                  type="button"
                  onClick={() => handleOpen(item)}
                  className="inline-flex shrink-0 items-center gap-1 rounded-xl border border-[#d6cebf] bg-[#faf7f0] px-3 py-2 text-xs font-bold text-[#18221b] transition hover:border-emerald-600 hover:bg-emerald-50 cursor-pointer"
                >
                  <FileText className="h-3.5 w-3.5 text-emerald-700" />
                  <span className="hidden sm:inline">{t("history.openReceipt")}</span>
                </button>
              </div>
            );
          })}
        </div>
      )}

      {/* Pagination */}
      {total > 0 && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-[#e3dccf] bg-white/85 px-4 py-3 text-xs text-[#4f5b51]">
          <span>
            {t("history.pageInfo", { page, totalPages, total })}
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="inline-flex items-center gap-1 rounded-lg border border-[#d6cebf] bg-white px-2.5 py-1.5 font-semibold disabled:opacity-45 cursor-pointer"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
              <span>{t("history.prev")}</span>
            </button>
            <button
              type="button"
              disabled={page >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              className="inline-flex items-center gap-1 rounded-lg border border-[#d6cebf] bg-white px-2.5 py-1.5 font-semibold disabled:opacity-45 cursor-pointer"
            >
              <span>{t("history.next")}</span>
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
