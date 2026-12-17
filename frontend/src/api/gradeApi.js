const DEFAULT_API_BASE = "http://localhost:8000";

export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || DEFAULT_API_BASE
).replace(/\/+$/, "");

export class ApiError extends Error {
  constructor(message, { status = null, isNetworkError = false } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.isNetworkError = isNetworkError;
  }
}

async function parseJsonResponse(response) {
  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }
  if (!response.ok) {
    const detail =
      payload?.detail ||
      payload?.message ||
      `Request failed with HTTP ${response.status}.`;
    throw new ApiError(detail, { status: response.status });
  }
  return payload;
}

export async function checkBackendHealth(signal) {
  try {
    const res = await fetch(`${API_BASE_URL}/health`, {
      method: "GET",
      signal,
    });
    return await parseJsonResponse(res);
  } catch (err) {
    if (err?.name === "AbortError") throw err;
    if (err instanceof ApiError) throw err;
    throw new ApiError(
      `Unable to reach AgriGrade backend at ${API_BASE_URL}. Please ensure the FastAPI server is running.`,
      { isNetworkError: true }
    );
  }
}

export async function gradeProduceImage(
  file,
  cropType = "onion",
  metadata = {},
  signal
) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("crop_type", cropType);

  if (metadata.farmerName?.trim()) {
    formData.append("farmer_name", metadata.farmerName.trim());
  }
  if (metadata.lotId?.trim()) {
    formData.append("lot_id", metadata.lotId.trim());
  }
  if (metadata.centerName?.trim()) {
    formData.append("center_name", metadata.centerName.trim());
  }
  if (metadata.weightKg !== undefined && metadata.weightKg !== null && String(metadata.weightKg).trim() !== "") {
    formData.append("weight_kg", String(metadata.weightKg).trim());
  }

  let response;
  try {
    response = await fetch(`${API_BASE_URL}/api/v1/grade`, {
      method: "POST",
      body: formData,
      signal,
    });
  } catch (err) {
    if (err?.name === "AbortError") throw err;
    throw new ApiError(
      `Cannot connect to inference server (${API_BASE_URL}). Verify FastAPI is running and CORS is enabled.`,
      { isNetworkError: true }
    );
  }

  return await parseJsonResponse(response);
}

export async function fetchHistory(
  { page = 1, pageSize = 12, cropType = "", grade = "", search = "" } = {},
  signal
) {
  const params = new URLSearchParams();
  params.set("page", String(page));
  params.set("page_size", String(pageSize));
  if (cropType) params.set("crop_type", cropType);
  if (grade) params.set("grade", grade);
  if (search?.trim()) params.set("search", search.trim());

  try {
    const res = await fetch(`${API_BASE_URL}/api/v1/history?${params.toString()}`, {
      method: "GET",
      signal,
    });
    return await parseJsonResponse(res);
  } catch (err) {
    if (err?.name === "AbortError") throw err;
    if (err instanceof ApiError) throw err;
    throw new ApiError(
      `Cannot reach backend history service at ${API_BASE_URL}.`,
      { isNetworkError: true }
    );
  }
}

export async function fetchHistoryRecord(receiptId, signal) {
  try {
    const res = await fetch(
      `${API_BASE_URL}/api/v1/history/${encodeURIComponent(receiptId)}`,
      { method: "GET", signal }
    );
    return await parseJsonResponse(res);
  } catch (err) {
    if (err?.name === "AbortError") throw err;
    if (err instanceof ApiError) throw err;
    throw new ApiError(
      `Cannot fetch grading receipt ${receiptId} from ${API_BASE_URL}.`,
      { isNetworkError: true }
    );
  }
}

export async function fetchStats({ cropType = "" } = {}, signal) {
  const params = new URLSearchParams();
  if (cropType) params.set("crop_type", cropType);
  const query = params.toString() ? `?${params.toString()}` : "";

  try {
    const res = await fetch(`${API_BASE_URL}/api/v1/stats${query}`, {
      method: "GET",
      signal,
    });
    return await parseJsonResponse(res);
  } catch (err) {
    if (err?.name === "AbortError") throw err;
    if (err instanceof ApiError) throw err;
    throw new ApiError(
      `Cannot fetch center analytics from ${API_BASE_URL}.`,
      { isNetworkError: true }
    );
  }
}
