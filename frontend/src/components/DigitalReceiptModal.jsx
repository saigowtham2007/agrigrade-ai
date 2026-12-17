import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Check,
  Download,
  Printer,
  Share2,
  ShieldCheck,
  Sprout,
  X,
} from "lucide-react";
import { QRCodeSVG } from "qrcode.react";
import { useI18n } from "../i18n/LanguageContext";

const GRADE_BADGE_STYLES = {
  A: { bg: "#16a34a", text: "#ffffff", light: "#ecfdf5", border: "#a7f3d0" },
  B: { bg: "#d97706", text: "#ffffff", light: "#fffbeb", border: "#fde68a" },
  C: { bg: "#ea580c", text: "#ffffff", light: "#fff7ed", border: "#fed7aa" },
  Reject: { bg: "#dc2626", text: "#ffffff", light: "#fef2f2", border: "#fecaca" },
};

function formatTimestamp(isoString) {
  try {
    const dt = new Date(isoString);
    return dt.toLocaleString(undefined, {
      year: "numeric",
      month: "short",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return isoString;
  }
}

export default function DigitalReceiptModal({ record, onClose }) {
  const { t } = useI18n();
  const receiptRef = useRef(null);
  const [isExportingPdf, setIsExportingPdf] = useState(false);
  const [shareCopied, setShareCopied] = useState(false);

  useEffect(() => {
    if (!record) return undefined;
    const onKeyDown = (e) => {
      if (e.key === "Escape") onClose?.();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [record, onClose]);

  const qrPayload = useMemo(() => {
    if (!record) return "";
    return JSON.stringify({
      id: record.receipt_id,
      ts: record.timestamp,
      crop: record.crop_type,
      grade: record.grade,
      conf: record.confidence,
      lot: record.lot_id || null,
      hash: record.verification_hash,
    });
  }, [record]);

  if (!record) return null;

  const badgeStyle = GRADE_BADGE_STYLES[record.grade] || GRADE_BADGE_STYLES.C;
  const confPct = Math.round((Number(record.confidence) || 0) * 100);
  const metrics = record.metrics || {};

  const handleDownloadPdf = async () => {
    if (!receiptRef.current || isExportingPdf) return;
    setIsExportingPdf(true);
    try {
      const [{ default: html2canvas }, { jsPDF }] = await Promise.all([
        import("html2canvas-pro"),
        import("jspdf"),
      ]);
      const canvas = await html2canvas(receiptRef.current, {
        scale: 2,
        useCORS: true,
        backgroundColor: "#ffffff",
      });
      const imgData = canvas.toDataURL("image/png");
      const pdf = new jsPDF({ orientation: "portrait", unit: "mm", format: "a4" });
      const pageWidth = pdf.internal.pageSize.getWidth();
      const pageHeight = pdf.internal.pageSize.getHeight();
      const margin = 10;
      const usableWidth = pageWidth - margin * 2;
      const imgHeight = (canvas.height * usableWidth) / canvas.width;
      const finalHeight = Math.min(imgHeight, pageHeight - margin * 2);
      const finalWidth = (canvas.width * finalHeight) / canvas.height;
      const xOffset = (pageWidth - finalWidth) / 2;

      pdf.addImage(imgData, "PNG", xOffset, margin, finalWidth, finalHeight);
      pdf.save(`AgriGrade-Receipt-${record.receipt_id}.pdf`);
    } finally {
      setIsExportingPdf(false);
    }
  };

  const handleShare = async () => {
    const shareText = [
      `AgriGrade AI Quality Receipt: ${record.receipt_id}`,
      `Crop: ${record.crop_type.toUpperCase()} | Grade: ${record.grade} (${confPct}% confidence)`,
      record.lot_id ? `Lot ID: ${record.lot_id}` : null,
      record.farmer_name ? `Farmer: ${record.farmer_name}` : null,
      record.center_name ? `Center: ${record.center_name}` : null,
      record.weight_kg ? `Weight: ${record.weight_kg} kg` : null,
      `Size: ${Math.round((metrics.size_score || 0) * 100)}% | Color: ${Math.round((metrics.color_score || 0) * 100)}% | Defect: ${Math.round((metrics.defect_score || 0) * 100)}%`,
      `Hash: ${record.verification_hash}`,
      `Note: ${record.explanation}`,
    ]
      .filter(Boolean)
      .join("\n");

    if (navigator.share) {
      try {
        await navigator.share({
          title: `AgriGrade Receipt ${record.receipt_id}`,
          text: shareText,
        });
        return;
      } catch {
        // User cancelled or share unsupported; fall back to clipboard
      }
    }

    try {
      await navigator.clipboard.writeText(shareText);
      setShareCopied(true);
      setTimeout(() => setShareCopied(false), 2600);
    } catch {
      // Ignore clipboard failures
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center overflow-y-auto bg-black/65 p-3 backdrop-blur-xs sm:items-center sm:p-6"
      role="dialog"
      aria-modal="true"
      aria-label={t("receipt.title")}
    >
      <div className="print-receipt-root w-full max-w-2xl overflow-hidden rounded-3xl border border-[#dfd7c8] bg-white shadow-2xl">
        {/* Action Toolbar (Hidden in print) */}
        <div className="no-print flex flex-wrap items-center justify-between gap-2 border-b border-[#ece6d9] bg-[#faf7f0] px-4 py-3 sm:px-6">
          <span className="font-[family-name:var(--font-mono)] text-xs font-bold text-[#18221b]">
            {record.receipt_id}
          </span>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleShare}
              className="inline-flex items-center gap-1.5 rounded-xl border border-[#d6cebf] bg-white px-3 py-1.5 text-xs font-semibold text-[#18221b] hover:bg-emerald-50 cursor-pointer"
            >
              {shareCopied ? (
                <>
                  <Check className="h-3.5 w-3.5 text-emerald-600" />
                  <span className="text-emerald-700">{t("receipt.copiedShare")}</span>
                </>
              ) : (
                <>
                  <Share2 className="h-3.5 w-3.5 text-emerald-700" />
                  <span>{t("receipt.shareReceipt")}</span>
                </>
              )}
            </button>

            <button
              type="button"
              onClick={() => window.print()}
              className="inline-flex items-center gap-1.5 rounded-xl border border-[#d6cebf] bg-white px-3 py-1.5 text-xs font-semibold text-[#18221b] hover:bg-emerald-50 cursor-pointer"
            >
              <Printer className="h-3.5 w-3.5 text-emerald-700" />
              <span>{t("receipt.printReceipt")}</span>
            </button>

            <button
              type="button"
              disabled={isExportingPdf}
              onClick={handleDownloadPdf}
              className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-700 px-3.5 py-1.5 text-xs font-bold text-white hover:bg-emerald-800 disabled:opacity-50 cursor-pointer"
            >
              <Download className="h-3.5 w-3.5" />
              <span>
                {isExportingPdf ? t("receipt.generatingPdf") : t("receipt.downloadPdf")}
              </span>
            </button>

            <button
              type="button"
              onClick={onClose}
              aria-label="Close receipt"
              className="flex h-8 w-8 items-center justify-center rounded-full border border-[#d6cebf] bg-white text-[#47534a] hover:bg-[#f2ede2] cursor-pointer"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Printable / PDF Capturable Receipt Body */}
        <div
          ref={receiptRef}
          className="space-y-5 bg-white p-5 text-[#18221b] sm:p-7"
        >
          {/* Receipt Brand Header */}
          <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[#e8e1d3] pb-4">
            <div className="flex items-center gap-3">
              <div className="flex h-11 w-11 items-center justify-center rounded-2xl bg-[#15803d] text-white">
                <Sprout className="h-6 w-6" />
              </div>
              <div>
                <h2 className="font-[family-name:var(--font-display)] text-lg font-bold text-[#152018]">
                  {t("receipt.title")}
                </h2>
                <p className="text-xs text-[#5d695f]">{t("receipt.subtitle")}</p>
              </div>
            </div>

            <div
              className="flex items-center gap-3 rounded-2xl border px-4 py-2.5"
              style={{
                backgroundColor: badgeStyle.light,
                borderColor: badgeStyle.border,
              }}
            >
              <span
                className="flex h-11 min-w-[2.75rem] items-center justify-center rounded-xl px-2 font-[family-name:var(--font-display)] text-xl font-extrabold"
                style={{ backgroundColor: badgeStyle.bg, color: badgeStyle.text }}
              >
                {record.grade}
              </span>
              <div>
                <p className="text-xs font-bold text-[#18221b]">
                  {t(`grades.${record.grade}`)}
                </p>
                <p className="font-[family-name:var(--font-mono)] text-xs font-semibold text-[#48544b]">
                  {t("results.confidence")}: {confPct}%
                </p>
              </div>
            </div>
          </div>

          {/* Lot & Farmer Metadata Grid */}
          <div className="grid grid-cols-2 gap-3 rounded-2xl border border-[#ece6d9] bg-[#fcfaf5] p-4 sm:grid-cols-3">
            <div>
              <p className="text-[10px] font-semibold uppercase tracking-wider text-[#68746a]">
                {t("receipt.receiptId")}
              </p>
              <p className="mt-0.5 font-[family-name:var(--font-mono)] text-xs font-bold">
                {record.receipt_id}
              </p>
            </div>
            <div>
              <p className="text-[10px] font-semibold uppercase tracking-wider text-[#68746a]">
                {t("receipt.timestamp")}
              </p>
              <p className="mt-0.5 text-xs font-semibold">
                {formatTimestamp(record.timestamp)}
              </p>
            </div>
            <div>
              <p className="text-[10px] font-semibold uppercase tracking-wider text-[#68746a]">
                {t("receipt.cropType")}
              </p>
              <p className="mt-0.5 text-xs font-bold capitalize">
                {t(`crops.${record.crop_type}`)}
              </p>
            </div>
            <div>
              <p className="text-[10px] font-semibold uppercase tracking-wider text-[#68746a]">
                {t("receipt.lotId")}
              </p>
              <p className="mt-0.5 font-[family-name:var(--font-mono)] text-xs font-semibold">
                {record.lot_id || t("receipt.notProvided")}
              </p>
            </div>
            <div>
              <p className="text-[10px] font-semibold uppercase tracking-wider text-[#68746a]">
                {t("receipt.farmerName")}
              </p>
              <p className="mt-0.5 text-xs font-semibold">
                {record.farmer_name || t("receipt.notProvided")}
              </p>
            </div>
            <div>
              <p className="text-[10px] font-semibold uppercase tracking-wider text-[#68746a]">
                {t("receipt.centerName")}
              </p>
              <p className="mt-0.5 text-xs font-semibold">
                {record.center_name || t("receipt.notProvided")}
              </p>
            </div>
            <div>
              <p className="text-[10px] font-semibold uppercase tracking-wider text-[#68746a]">
                {t("receipt.weightKg")}
              </p>
              <p className="mt-0.5 font-[family-name:var(--font-mono)] text-xs font-semibold">
                {record.weight_kg ? `${record.weight_kg} kg` : t("receipt.notProvided")}
              </p>
            </div>
          </div>

          {/* Metrics Breakdown Strip */}
          <div className="grid grid-cols-3 gap-2">
            <div className="min-w-0 rounded-xl border border-[#ece6d9] bg-[#fcfaf5] p-2 text-center sm:p-3">
              <p className="truncate text-[10px] font-semibold text-[#5b665d] sm:text-[11px]">
                {t("results.sizeScore")}
              </p>
              <p className="mt-1 font-[family-name:var(--font-mono)] text-base font-bold text-[#18221b] sm:text-lg">
                {Math.round((metrics.size_score || 0) * 100)}%
              </p>
            </div>
            <div className="min-w-0 rounded-xl border border-[#ece6d9] bg-[#fcfaf5] p-2 text-center sm:p-3">
              <p className="truncate text-[10px] font-semibold text-[#5b665d] sm:text-[11px]">
                {t("results.colorScore")}
              </p>
              <p className="mt-1 font-[family-name:var(--font-mono)] text-base font-bold text-[#18221b] sm:text-lg">
                {Math.round((metrics.color_score || 0) * 100)}%
              </p>
            </div>
            <div className="min-w-0 rounded-xl border border-[#ece6d9] bg-[#fcfaf5] p-2 text-center sm:p-3">
              <p className="truncate text-[10px] font-semibold text-[#5b665d] sm:text-[11px]">
                {t("results.defectScore")}
              </p>
              <p className="mt-1 font-[family-name:var(--font-mono)] text-base font-bold text-[#18221b] sm:text-lg">
                {Math.round((metrics.defect_score || 0) * 100)}%
              </p>
            </div>
          </div>

          {/* Original + Annotated Thumbnails */}
          <div className="grid grid-cols-2 gap-3">
            <div className="overflow-hidden rounded-2xl border border-[#e6dfd1] bg-[#161c17]">
              <img
                src={record.original_thumbnail}
                alt={t("receipt.originalImage")}
                className="aspect-[4/3] w-full object-contain"
              />
              <p className="bg-[#faf7f0] py-1.5 text-center text-[11px] font-semibold text-[#47534a]">
                {t("receipt.originalImage")}
              </p>
            </div>
            <div className="overflow-hidden rounded-2xl border border-[#e6dfd1] bg-[#161c17]">
              <img
                src={record.annotated_image}
                alt={t("receipt.annotatedImage")}
                className="aspect-[4/3] w-full object-contain"
              />
              <p className="bg-[#faf7f0] py-1.5 text-center text-[11px] font-semibold text-emerald-800">
                {t("receipt.annotatedImage")}
              </p>
            </div>
          </div>

          {/* Explanation + QR Verification Footer */}
          <div className="flex flex-col justify-between gap-4 rounded-2xl border border-[#e8e1d3] bg-[#faf7f0] p-4 sm:flex-row sm:items-center">
            <div className="flex-1 space-y-2">
              <p className="text-xs font-semibold uppercase tracking-wider text-[#5b665d]">
                {t("results.explanationTitle")}
              </p>
              <p className="text-xs leading-relaxed text-[#1f2c23]">
                {record.explanation}
              </p>
              <div className="flex items-center gap-1.5 pt-1 text-[11px] font-semibold text-emerald-800">
                <ShieldCheck className="h-4 w-4 shrink-0" />
                <span className="font-[family-name:var(--font-mono)]">
                  {t("receipt.verificationHash")}: {record.verification_hash}
                </span>
              </div>
            </div>

            <div className="flex shrink-0 flex-col items-center rounded-xl border border-[#e5decb] bg-white p-2.5">
              <QRCodeSVG value={qrPayload} size={84} level="M" />
              <span className="mt-1 max-w-[96px] text-center text-[9px] leading-tight text-[#5d695f]">
                {t("receipt.scanVerify")}
              </span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
