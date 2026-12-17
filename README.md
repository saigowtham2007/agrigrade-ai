# AgriGrade AI — Automated Agricultural Produce Quality Grading

> **Smart India Hackathon 2026** | Objective, transparent, and offline-capable produce quality grading (`Grade A`, `Grade B`, `Grade C`, or `Reject`) with visual defect overlays, QR-verified digital receipts, and procurement-center analytics.

---

## Problem Statement & Solution

At Indian agricultural procurement centers (APMC mandis), produce inspection for commodities like **onions, wheat, and rice** still relies heavily on subjective manual visual checks. This leads to inconsistent grading, pricing disputes with farmers, slow intake queues, and zero visual audit trails.

**AgriGrade AI** replaces subjective visual guesswork with a fast, deterministic edge-ready computer vision pipeline:
1. Captures a sample photo from any smartphone or desktop camera with an **alignment & 25mm coin scale guide**.
2. Normalizes ambient mandi lighting, segments the produce, and extracts quantitative **size**, **color uniformity**, and **surface defect** metrics.
3. Combines **MobileNetV3-Small ONNX** predictions (with 3-view Test-Time Augmentation) and crop-specific OpenCV rubrics to assign an objective grade (`A`, `B`, `C`, `Reject`), highlight detected blemishes visually, and issue a tamper-evident **Digital Grading Receipt**.

---

## Key Features

- **Lighting & Exposure Normalization**: Gray-World white balance + LAB-space CLAHE (`L` channel only) paired with pre-CLAHE blur, highlight washout (`is_overexposed`), and low-light (`is_underexposed`) guards.
- **Crop-Specific Grading (`onion`, `wheat`, `rice`)**: Commodity-tailored OpenCV weighted fusion rubrics (e.g., rot/discoloration weighted heavier for onions; damaged/discolored kernel ratios weighted heavier for grains), fast 3-view TTA, and automatic crop-color/coverage sanity checks.
- **Visual Defect Overlay & Explainability**: Semi-transparent red (dark spots/rot) and amber (discoloration) overlays rendered over the detected crop contour ROI, viewable via an interactive **Compare (Before/After) Slider**, **AI Defect Overlay**, or **Original** view.
- **Automated Coin Scale Detection**: Corner Hough-Circle 25mm reference-coin detector estimating physical dimensions (`mm`), with graceful fallback to relative pixel scaling.
- **Confidence Calibration & Manual Review Flag**: Automatically sets `needs_manual_review = true` whenever fused confidence falls below `0.70` or image quality/crop sanity checks fail.
- **Digital PDF Receipts**: Printable/downloadable PDF receipts (`html2canvas-pro` + `jspdf`) containing Receipt ID, timestamp, batch metadata (`farmer_name`, `lot_id`, `center_name`, `weight_kg`), grade & metric breakdown, original + annotated thumbnails, scannable QR code (`qrcode.react`), SHA-256 verification hash, and Web Share / clipboard fallback.
- **SQLite WAL History & Analytics Dashboard**: Persistent audit log searchable/filterable by Receipt ID, farmer, lot, center, crop, and grade, plus live center KPI cards and a Recharts grade distribution chart.
- **Multilingual PWA & One-Tap SIH Demo Mode**: Full localization across **English (`en`)**, **Hindi (`hi`)**, and **Tamil (`ta`)** (`142 / 142` keys in parity; `136 / 136` at Phase 3 sign-off), installable PWA manifest & service worker (`sw.js`), and bundled demo samples for instant judging.

---

## System Architecture & Tech Stack

```text
┌─────────────────────────────────────┐
│   React 19 + Vite + Tailwind PWA    │
│  Camera Guide • Demo Mode • i18n    │
│  Before/After Slider • PDF Receipt  │
└──────────────────┬──────────────────┘
                   │ HTTP / Multipart + JSON
                   ▼
┌─────────────────────────────────────┐
│      FastAPI + Uvicorn Backend      │
│  Strict Validation • CORS • Guards  │
└──────────┬───────────────┬──────────┘
           │               │
           ▼               ▼
┌───────────────────┐  ┌────────────────────────────┐
│ OpenCV Pipeline   │  │ MobileNetV3-Small ONNX CPU │
│ WB + LAB CLAHE    │─▶│ 3-View TTA + Temp Scaling  │
│ Coin + ROI + Spot │  │ Crop-Specific Fusion Rubric│
└───────────────────┘  └──────────────┬─────────────┘
                                      │
                                      ▼
                       ┌────────────────────────────┐
                       │    SQLite (WAL Mode)       │
                       │ Receipts • Thumbnails • KPI│
                       └────────────────────────────┘
```

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **ML & Vision** | PyTorch, TorchVision (`MobileNetV3-Small`), OpenCV, ONNX, ONNX Runtime | Preprocessing, defect overlays, coin calibration, training, CPU inference |
| **Backend API** | FastAPI, Uvicorn, Pydantic v2, Python `sqlite3` (WAL) | REST endpoints, validation, TTA/CV fusion, receipt hashing, persistence |
| **Frontend PWA** | React 19, Vite 6, Tailwind CSS v4, Recharts, `qrcode.react`, `jspdf`, `html2canvas-pro` | Mobile camera UX, charts, PDF receipts, offline shell, EN/HI/TA UI |
| **Quality & Ops** | Pytest, HTTPX `TestClient`, Docker, Nginx | Robustness/security/concurrency QA and containerized deployment |

---

## Repository Structure

```text
agrigrade-ai/
├── ml_pipeline/
│   ├── config.py                 # Classes, thresholds, normalization stats, artifact paths
│   ├── preprocessing.py          # WB, CLAHE, segmentation, HSV/size/defect metrics, coin detector, overlays
│   ├── dataset.py                # Multi-crop synthetic dataset generator & procurement augmentations
│   ├── model.py                  # MobileNetV3-Small classifier & ONNX parity exporter
│   ├── train.py                  # Class-weighted training, cosine LR, temperature scaling, ONNX export
│   ├── evaluate.py               # Precision/Recall/F1, Confusion Matrix, ECE & Brier calibration evaluation
│   └── artifacts/                # Exported ONNX model, checkpoint, metadata, evaluation report
├── backend/
│   ├── main.py                   # FastAPI app, CORS, security headers, sanitized error handlers, routes
│   ├── service.py                # Crop-specific fusion rubrics, 3-view TTA, sanity guards, receipt hashing
│   ├── database.py               # Thread-safe SQLite WAL persistence & LIKE-escaped search/analytics
│   └── schemas.py                # Pydantic request/response contracts
├── frontend/
│   ├── public/                   # PWA manifest.webmanifest, sw.js, icons/, bundled demo samples/
│   ├── src/
│   │   ├── api/gradeApi.js       # Fetch client for health, grade, history, and stats
│   │   ├── i18n/                 # English (en.json), Hindi (hi.json), Tamil (ta.json) dictionaries
│   │   └── components/           # LiveCameraModal, UploadZone, DemoSampleBar, GradeResultCard, DigitalReceiptModal, HistoryView, AnalyticsView
│   ├── Dockerfile                # Multi-stage Node 22 build -> Nginx Alpine
│   └── nginx.conf                # SPA routing, gzip, and .webmanifest MIME config
├── tests/
│   ├── qa_model_report.md        # Detailed Phase 3 ML QA evaluation & stress-test findings
│   ├── test_preprocessing.py     # OpenCV decoding, normalization, segmentation, calibration, overlays
│   ├── test_ml_pipeline.py       # Dataset, dataloader, MobileNetV3 forward pass, ONNX parity
│   ├── test_ml_qa.py             # Lighting, blur, JPEG compression, noise, framing & determinism QA
│   ├── test_database.py          # SQLite persistence, filters, search, and analytics
│   ├── test_api.py               # Core endpoint integration & CORS verification
│   ├── test_api_qa.py            # MIME/spoof/size guards, SQLi/wildcard safety, 500 sanitization, 20-req concurrency
│   └── test_phase4.py            # Crop-specific rubrics, TTA stability, mismatch guards, coin calibration
├── Dockerfile                    # Lean Python 3.12 FastAPI + ONNX Runtime inference container
├── docker-compose.yml            # One-command backend + frontend Nginx deployment
├── requirements.txt              # Full ML training, evaluation, backend & QA dependencies
└── requirements-backend.txt      # Lean CPU inference dependencies for Docker
```

---

## API Reference

| Method | Endpoint | Description | Key Parameters |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | Service & ONNX readiness check | — |
| `POST` | `/api/v1/grade` | Grade produce image, generate defect overlay & save receipt | `file` (max 10 MB), `crop_type` (`onion` \| `wheat` \| `rice`, default `onion`), optional `farmer_name`, `lot_id`, `center_name`, `weight_kg`, `use_tta` (`true` \| `false`) |
| `GET` | `/api/v1/history` | Paginated, filterable grading history | `page`, `page_size`, `crop_type`, `grade` (`A` \| `B` \| `C` \| `Reject`), `search` |
| `GET` | `/api/v1/history/{receipt_id}` | Fetch single persisted receipt | `receipt_id` (path) |
| `GET` | `/api/v1/stats` | Aggregate grade counts, Grade A rate, review rate & avg confidence | Optional `crop_type` |

### Sample `POST /api/v1/grade` Response

```json
{
  "receipt_id": "AG-20261217-A3F9B2",
  "timestamp": "2026-12-17T08:30:12.148201+00:00",
  "verification_hash": "9C4E18B20F7A11D3",
  "grade": "A",
  "confidence": 0.9142,
  "needs_manual_review": false,
  "metrics": {
    "size_score": 0.8912,
    "color_score": 0.8745,
    "defect_score": 0.048
  },
  "explanation": "Onion sample shows strong size fullness (89%), high color uniformity (87%), and minimal surface defects (2.2% spot area).",
  "inference_time_ms": 58.26,
  "crop_type": "onion",
  "quality_warnings": [],
  "farmer_name": "Ramesh Patil",
  "lot_id": "SIH-ONN-01",
  "center_name": "Lasalgaon APMC",
  "weight_kg": 250.0,
  "calibration": {
    "mode": "relative",
    "reference_marker_detected": false,
    "mm_per_px": null,
    "estimated_width_mm": null,
    "estimated_height_mm": null
  },
  "tta_used": true,
  "annotated_image": "data:image/png;base64,...",
  "original_thumbnail": "data:image/jpeg;base64,..."
}
```

### Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `AGRIGRADE_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173,...` | Comma-separated allowed CORS origins for the frontend |
| `AGRIGRADE_DB_PATH` | `backend/agrigrade_history.db` | SQLite database file path |
| `AGRIGRADE_ONNX_PATH` | `ml_pipeline/artifacts/agrigrade_mobilenetv3.onnx` | Path to exported ONNX classifier |
| `VITE_API_BASE_URL` | `http://localhost:8000` | Frontend build/runtime backend URL |

---

## QA & Benchmark Summary

### Phase 3 QA Baseline (Single-View ONNX + Core Hardening — see [tests/qa_model_report.md](tests/qa_model_report.md))

- **Pytest Suite:** `30 / 30` tests passing across preprocessing, ML/ONNX export, SQLite persistence, API validation, SQLi/wildcard safety, and 20-request concurrency.
- **i18n Parity:** `136 / 136` keys matched across English, Hindi, and Tamil.
- **CPU Inference Latency:** `3.38 ms` mean raw ONNX CPU inference (`3.91 ms` p95); `58.26 ms` mean full end-to-end grading + defect overlay + encoding (`61.96 ms` p95).
- **Model Accuracy (Synthetic Baseline Split, `n = 60`):** `90.0%` test accuracy / `0.8988` macro F1 (`100%` Reject recall). *Real APMC mandi dataset fine-tuning is the next step.*

### Phase 4 Upgraded Verification (Harder Clustered Multi-Crop Dataset + 3-View TTA + UI Redesign)

- **Pytest Suite:** `34 / 34` tests passing (adds crop-specific fusion rubric, TTA stability, mismatch/low-coverage guards, and 25mm coin calibration tests).
- **i18n Parity:** `142 / 142` keys matched across English, Hindi, and Tamil with zero missing keys.
- **Calibration & Fused TTA Metrics (`n = 72` harder clustered/textured test split):** `90.28%` best validation accuracy (`val_loss = 0.3252`); `88.89%` test accuracy (`0.9077` macro precision, `0.8867` macro F1) with **ECE `0.0507`** and **Brier Score `0.1701`**; `5.25 ms` mean raw ONNX / `85.05 ms` mean full end-to-end 3-view TTA + overlay.

---

## Local Setup & Docker Deployment

### Local Development

**1. Python Environment & ML Pipeline**

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Optional: re-generate synthetic data, retrain, export ONNX, and evaluate
python -m ml_pipeline.train --epochs 12
python -m ml_pipeline.evaluate
```

**2. Run FastAPI Backend (Port 8000)**

```powershell
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

**3. Run Frontend Dev Server & Production Build**

```powershell
cd frontend
npm install
npm run dev       # http://localhost:5173
npm run build     # Verifies production bundle in frontend/dist/
```

**4. Run Full Pytest Suite**

```powershell
pytest -v
```

### One-Command Docker Deployment

```bash
docker compose up --build -d
```

- Frontend PWA (Nginx): `http://localhost:3000`
- FastAPI Backend & Swagger UI: `http://localhost:8000/docs`
- SQLite receipt data persists in the `agrigrade_data` Docker volume.

---

## Known Limitations & Roadmap

1. **Real APMC Mandi Dataset Fine-Tuning**: Current classifier weights are trained on synthetic produce renders; fine-tuning on labeled real-world procurement center photographs across regional onion, wheat, and rice varieties is the primary next milestone.
2. **Multi-Reference & ArUco Millimeter Calibration**: Extend the corner 25mm coin detector to support standardized ArUco calibration mats placed on mandi grading trays for exact AGMARK diameter grading.
3. **Field Device Verification**: Run multi-device Android camera and offline PWA sync validation under live APMC procurement-center lighting conditions.
