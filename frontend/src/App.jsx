import React, { useCallback, useEffect, useState } from "react";
import {
  AlertCircle,
  BarChart3,
  ChevronDown,
  ChevronUp,
  History,
  Languages,
  Loader2,
  RefreshCw,
  ScanLine,
  Sprout,
} from "lucide-react";
import AnalyticsView from "./components/AnalyticsView";
import CropSelector from "./components/CropSelector";
import DemoSampleBar from "./components/DemoSampleBar";
import DigitalReceiptModal from "./components/DigitalReceiptModal";
import GradeResultCard from "./components/GradeResultCard";
import HistoryView from "./components/HistoryView";
import UploadZone from "./components/UploadZone";
import {
  API_BASE_URL,
  checkBackendHealth,
  gradeProduceImage,
} from "./api/gradeApi";
import { LANGUAGES, useI18n } from "./i18n/LanguageContext";

const MAX_CLIENT_BYTES = 10 * 1024 * 1024;

export default function App() {
  const { lang, setLang, t } = useI18n();
  const [activeTab, setActiveTab] = useState("grade"); // grade | history | analytics
  const [selectedCrop, setSelectedCrop] = useState("onion");
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [isGrading, setIsGrading] = useState(false);
  const [result, setResult] = useState(null);
  const [errorMessage, setErrorMessage] = useState("");
  const [backendStatus, setBackendStatus] = useState("checking");
  const [receiptRecord, setReceiptRecord] = useState(null);
  const [refreshTrigger, setRefreshTrigger] = useState(0);

  // Batch metadata form state
  const [showLotForm, setShowLotForm] = useState(false);
  const [farmerName, setFarmerName] = useState("");
  const [lotId, setLotId] = useState("");
  const [centerName, setCenterName] = useState("");
  const [weightKg, setWeightKg] = useState("");

  const verifyHealth = useCallback(async () => {
    setBackendStatus("checking");
    try {
      const health = await checkBackendHealth();
      setBackendStatus(health?.model_loaded ? "online" : "degraded");
    } catch {
      setBackendStatus("offline");
    }
  }, []);

  useEffect(() => {
    verifyHealth();
  }, [verifyHealth]);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const handleFileSelected = (file) => {
    setErrorMessage("");
    setResult(null);

    if (!file) return;
    if (file.size > MAX_CLIENT_BYTES) {
      setErrorMessage(t("grading.fileTooLarge"));
      return;
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
  };

  const handleClearImage = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(null);
    setPreviewUrl(null);
    setResult(null);
    setErrorMessage("");
  };

  const submitForGrading = async (fileToGrade, cropToGrade, metadataOverride = null) => {
    if (!fileToGrade || isGrading) return;
    setIsGrading(true);
    setErrorMessage("");

    try {
      const meta = metadataOverride || {
        farmerName,
        lotId,
        centerName,
        weightKg,
      };
      const data = await gradeProduceImage(fileToGrade, cropToGrade, meta);
      setResult(data);
      setBackendStatus("online");
      setRefreshTrigger((n) => n + 1);
    } catch (err) {
      setErrorMessage(err?.message || t("grading.genericError"));
      if (err?.isNetworkError) {
        setBackendStatus("offline");
      }
    } finally {
      setIsGrading(false);
    }
  };

  const handleGradeSubmit = () => submitForGrading(selectedFile, selectedCrop);

  const handleSelectDemo = async (sample) => {
    if (isGrading) return;
    setErrorMessage("");
    setResult(null);
    setSelectedCrop(sample.crop);

    const demoMeta = {
      farmerName: farmerName.trim() || sample.farmerName,
      lotId: lotId.trim() || sample.lotId,
      centerName: centerName.trim() || sample.centerName,
      weightKg: weightKg.trim() || sample.weightKg,
    };
    setFarmerName(demoMeta.farmerName);
    setLotId(demoMeta.lotId);
    setCenterName(demoMeta.centerName);
    setWeightKg(demoMeta.weightKg);

    try {
      const response = await fetch(sample.src);
      if (!response.ok) throw new Error("fetch failed");
      const blob = await response.blob();
      const file = new File([blob], sample.filename, {
        type: blob.type || "image/png",
      });
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(file));
      await submitForGrading(file, sample.crop, demoMeta);
    } catch {
      setErrorMessage(t("demo.loadError"));
    }
  };

  const navItems = [
    { id: "grade", label: t("nav.grade"), icon: ScanLine },
    { id: "history", label: t("nav.history"), icon: History },
    { id: "analytics", label: t("nav.analytics"), icon: BarChart3 },
  ];

  return (
    <div className="min-h-screen flex flex-col overflow-x-hidden">
      {/* Top Navigation Bar */}
      <header className="no-print sticky top-0 z-20 border-b border-[#e5decf]/90 bg-[#faf7f0]/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-6xl items-center justify-between gap-2 px-3 py-3 sm:px-6">
          <div className="flex min-w-0 items-center gap-2 sm:gap-3">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-2xl bg-gradient-to-br from-emerald-700 to-emerald-900 text-white shadow-sm sm:h-10 sm:w-10">
              <Sprout className="h-5 w-5" />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <h1 className="truncate font-[family-name:var(--font-display)] text-sm font-bold tracking-tight text-[#152018] sm:text-xl">
                  {t("appName")}
                </h1>
                <span className="hidden shrink-0 rounded-full border border-amber-300/80 bg-amber-50 px-2 py-0.5 text-[10px] font-bold uppercase tracking-wider text-amber-900 sm:inline-block">
                  SIH 2026
                </span>
              </div>
              <p className="hidden truncate text-xs text-[#5d695f] sm:block">
                {t("appTagline")}
              </p>
            </div>
          </div>

          {/* Desktop Center Navigation */}
          <nav
            aria-label="Primary navigation"
            className="hidden items-center gap-1 rounded-2xl border border-[#dfd7c8] bg-white/80 p-1 md:flex"
          >
            {navItems.map((item) => {
              const Icon = item.icon;
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`inline-flex items-center gap-1.5 rounded-xl px-3.5 py-1.5 text-xs font-bold transition cursor-pointer ${
                    isActive
                      ? "bg-emerald-700 text-white shadow-xs"
                      : "text-[#4a564c] hover:bg-emerald-50"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>

          {/* Right Controls: Language Switcher + API Status */}
          <div className="flex shrink-0 items-center gap-1.5 sm:gap-2">
            <div
              className="flex items-center rounded-xl border border-[#dfd8c9] bg-white p-0.5"
              role="group"
              aria-label="Language switcher"
            >
              <Languages className="mx-1.5 hidden h-3.5 w-3.5 text-[#5d695f] sm:block" />
              {LANGUAGES.map((l) => (
                <button
                  key={l.code}
                  type="button"
                  onClick={() => setLang(l.code)}
                  title={l.nativeName}
                  aria-label={`Switch language to ${l.nativeName}`}
                  className={`rounded-lg px-1.5 py-1 text-[11px] font-bold transition sm:px-2 cursor-pointer ${
                    lang === l.code
                      ? "bg-emerald-700 text-white"
                      : "text-[#4a564c] hover:bg-[#f4efe5]"
                  }`}
                >
                  {l.label}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={verifyHealth}
              title={`Backend API: ${API_BASE_URL}`}
              aria-label={`Backend API status: ${backendStatus}`}
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1.5 text-xs font-semibold transition sm:px-3 cursor-pointer ${
                backendStatus === "online"
                  ? "border-emerald-200 bg-emerald-50/90 text-emerald-800"
                  : backendStatus === "degraded"
                    ? "border-amber-200 bg-amber-50 text-amber-900"
                    : backendStatus === "offline"
                      ? "border-red-200 bg-red-50 text-red-800"
                      : "border-[#dfd8c9] bg-white text-[#5d695f]"
              }`}
            >
              {backendStatus === "online" ? (
                <>
                  <span className="relative flex h-2 w-2">
                    <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-75" />
                    <span className="relative inline-flex h-2 w-2 rounded-full bg-emerald-600" />
                  </span>
                  <span className="hidden sm:inline">{t("status.apiReady")}</span>
                </>
              ) : backendStatus === "offline" ? (
                <>
                  <span className="h-2 w-2 rounded-full bg-red-600" />
                  <span className="hidden sm:inline">{t("status.apiOffline")}</span>
                </>
              ) : backendStatus === "degraded" ? (
                <>
                  <span className="h-2 w-2 rounded-full bg-amber-500" />
                  <span className="hidden sm:inline">{t("status.modelUnloaded")}</span>
                </>
              ) : (
                <>
                  <RefreshCw className="h-3 w-3 animate-spin" />
                  <span className="hidden sm:inline">{t("status.connecting")}</span>
                </>
              )}
            </button>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="no-print mx-auto w-full max-w-6xl flex-1 px-3 pt-4 pb-24 sm:px-6 sm:pt-8 md:pb-10">
        {activeTab === "grade" && (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 lg:items-start">
            {/* Left Panel: Commodity + Lot Details + Capture + Demo + Submit */}
            <section className="agri-card min-w-0 space-y-5 rounded-[24px] p-4 sm:p-6 lg:col-span-6">
              <CropSelector
                selectedCrop={selectedCrop}
                onSelect={(crop) => {
                  setSelectedCrop(crop);
                  setResult(null);
                }}
                disabled={isGrading}
              />

              {/* Collapsible Optional Batch Metadata */}
              <div className="rounded-2xl border border-[#e6dfd1] bg-[#fcfaf5]">
                <button
                  type="button"
                  aria-expanded={showLotForm}
                  onClick={() => setShowLotForm((v) => !v)}
                  className="flex w-full items-center justify-between px-4 py-2.5 text-left text-xs font-semibold text-[#47534a] cursor-pointer"
                >
                  <span>{t("grading.lotDetailsToggle")}</span>
                  {showLotForm ? (
                    <ChevronUp className="h-4 w-4 text-[#647066]" />
                  ) : (
                    <ChevronDown className="h-4 w-4 text-[#647066]" />
                  )}
                </button>
                {showLotForm && (
                  <div className="grid grid-cols-1 gap-2.5 border-t border-[#ece6d9] p-3.5 sm:grid-cols-2">
                    <div>
                      <label
                        htmlFor="lot-farmer-name"
                        className="mb-1 block text-[11px] font-semibold text-[#5b665d]"
                      >
                        {t("grading.farmerName")}
                      </label>
                      <input
                        id="lot-farmer-name"
                        type="text"
                        maxLength={120}
                        value={farmerName}
                        onChange={(e) => setFarmerName(e.target.value)}
                        placeholder={t("grading.farmerPlaceholder")}
                        disabled={isGrading}
                        className="w-full rounded-xl border border-[#dcd4c4] bg-white px-3 py-2 text-xs text-[#18221b] focus:border-emerald-600 focus:outline-none"
                      />
                    </div>
                    <div>
                      <label
                        htmlFor="lot-id-input"
                        className="mb-1 block text-[11px] font-semibold text-[#5b665d]"
                      >
                        {t("grading.lotId")}
                      </label>
                      <input
                        id="lot-id-input"
                        type="text"
                        maxLength={120}
                        value={lotId}
                        onChange={(e) => setLotId(e.target.value)}
                        placeholder={t("grading.lotPlaceholder")}
                        disabled={isGrading}
                        className="w-full rounded-xl border border-[#dcd4c4] bg-white px-3 py-2 text-xs text-[#18221b] focus:border-emerald-600 focus:outline-none"
                      />
                    </div>
                    <div>
                      <label
                        htmlFor="lot-center-name"
                        className="mb-1 block text-[11px] font-semibold text-[#5b665d]"
                      >
                        {t("grading.centerName")}
                      </label>
                      <input
                        id="lot-center-name"
                        type="text"
                        maxLength={120}
                        value={centerName}
                        onChange={(e) => setCenterName(e.target.value)}
                        placeholder={t("grading.centerPlaceholder")}
                        disabled={isGrading}
                        className="w-full rounded-xl border border-[#dcd4c4] bg-white px-3 py-2 text-xs text-[#18221b] focus:border-emerald-600 focus:outline-none"
                      />
                    </div>
                    <div>
                      <label
                        htmlFor="lot-weight-kg"
                        className="mb-1 block text-[11px] font-semibold text-[#5b665d]"
                      >
                        {t("grading.weightKg")}
                      </label>
                      <input
                        id="lot-weight-kg"
                        type="number"
                        min="0.1"
                        step="0.1"
                        value={weightKg}
                        onChange={(e) => setWeightKg(e.target.value)}
                        placeholder={t("grading.weightPlaceholder")}
                        disabled={isGrading}
                        className="w-full rounded-xl border border-[#dcd4c4] bg-white px-3 py-2 text-xs text-[#18221b] focus:border-emerald-600 focus:outline-none"
                      />
                    </div>
                  </div>
                )}
              </div>

              <UploadZone
                selectedFile={selectedFile}
                previewUrl={previewUrl}
                isGrading={isGrading}
                onFileSelected={handleFileSelected}
                onClear={handleClearImage}
              />

              {/* One-tap SIH Demo Samples */}
              <DemoSampleBar
                disabled={isGrading}
                onSelectDemo={handleSelectDemo}
              />

              {errorMessage && (
                <div
                  role="alert"
                  className="flex items-start gap-2.5 rounded-2xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-900"
                >
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
                  <div className="min-w-0 flex-1">
                    <p className="font-semibold">{t("grading.gradingIssue")}</p>
                    <p className="mt-0.5 break-words text-xs leading-relaxed text-red-800">
                      {errorMessage}
                    </p>
                  </div>
                </div>
              )}

              <button
                type="button"
                disabled={!selectedFile || isGrading}
                onClick={handleGradeSubmit}
                className={`flex w-full items-center justify-center gap-2.5 rounded-2xl px-6 py-4 font-[family-name:var(--font-display)] text-base font-bold text-white shadow-sm transition-all duration-200 ${
                  !selectedFile || isGrading
                    ? "cursor-not-allowed bg-[#b8c2ba] text-white/90"
                    : "cursor-pointer bg-gradient-to-r from-emerald-700 via-emerald-600 to-teal-700 shadow-emerald-900/15 hover:brightness-105 active:scale-[0.99]"
                }`}
              >
                {isGrading ? (
                  <>
                    <Loader2 className="h-5 w-5 animate-spin" />
                    <span>{t("grading.analyzingButton")}</span>
                  </>
                ) : (
                  <>
                    <ScanLine className="h-5 w-5" />
                    <span>{t("grading.gradeButton")}</span>
                  </>
                )}
              </button>
            </section>

            {/* Right Panel: Results */}
            <section className="min-w-0 lg:col-span-6">
              <GradeResultCard
                result={result}
                previewUrl={previewUrl}
                isGrading={isGrading}
                onOpenReceipt={(rec) => setReceiptRecord(rec)}
              />
            </section>
          </div>
        )}

        {activeTab === "history" && (
          <HistoryView
            refreshTrigger={refreshTrigger}
            onOpenReceipt={(rec) => setReceiptRecord(rec)}
          />
        )}

        {activeTab === "analytics" && (
          <AnalyticsView refreshTrigger={refreshTrigger} />
        )}
      </main>

      {/* Mobile Bottom Tab Bar */}
      <nav
        aria-label="Mobile navigation"
        className="no-print fixed right-0 bottom-0 left-0 z-30 grid grid-cols-3 border-t border-[#dfd7c8] bg-[#faf7f0]/95 backdrop-blur-md md:hidden"
      >
        {navItems.map((item) => {
          const Icon = item.icon;
          const isActive = activeTab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => setActiveTab(item.id)}
              className={`flex flex-col items-center justify-center gap-1 py-2.5 text-[11px] font-bold transition cursor-pointer ${
                isActive ? "text-emerald-700" : "text-[#5f6b61]"
              }`}
            >
              <Icon className="h-5 w-5" />
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>

      {/* Digital Grading Receipt Modal */}
      <DigitalReceiptModal
        record={receiptRecord}
        onClose={() => setReceiptRecord(null)}
      />
    </div>
  );
}
