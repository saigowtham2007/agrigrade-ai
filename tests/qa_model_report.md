# AgriGrade AI — Phase 3 Model & Pipeline QA Evaluation Report

**Date:** 2026-12-17  
**Model Backbone:** `mobilenet_v3_small` (ImageNet pretrained, fine-tuned 4-class head exported to ONNX opset 17)  
**Inference Runtime:** `onnxruntime` (`CPUExecutionProvider`) + OpenCV preprocessing/overlay pipeline

---

## 1. Accuracy, Precision, Recall & F1-Score

Evaluated on the held-out synthetic multi-crop `test` split (`60` samples balanced across `onion`, `wheat`, `rice`; `15` per class; `best_val_accuracy = 0.8833` at epoch `5`):

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Grade_A** | 0.8750 | 0.9333 | 0.9032 | 15 |
| **Grade_B** | 0.8571 | 0.8000 | 0.8276 | 15 |
| **Grade_C** | 0.9286 | 0.8667 | 0.8966 | 15 |
| **Reject** | 0.9375 | **1.0000** | 0.9677 | 15 |
| **Overall / Macro Avg** | **0.8996** | **0.9000** | **0.8988** | **60** |

**Overall Test Accuracy:** `90.00%`

### Confusion Matrix (`rows = true`, `cols = predicted`)

| True \ Pred | Grade_A | Grade_B | Grade_C | Reject |
| :--- | :---: | :---: | :---: | :---: |
| **Grade_A** | 14 | 1 | 0 | 0 |
| **Grade_B** | 2 | 12 | 1 | 0 |
| **Grade_C** | 0 | 1 | 13 | 1 |
| **Reject** | 0 | 0 | 0 | 15 |

---

## 2. CPU Latency Benchmarks

- **Raw ONNX Runtime CPU Inference** (`ml_pipeline.evaluate`, `n = 60`):
  - Mean: **`3.383 ms`** | p95: **`3.907 ms`**
- **Full End-to-End Service Pipeline** (decode + Gray-World WB + LAB CLAHE + Otsu segmentation + HSV/size/defect metrics + ONNX inference + PNG/JPEG preview encoding, `n = 12`):
  - Mean: **`58.26 ms`** | p95: **`61.96 ms`** | Max: **`62.06 ms`** (target budget `< 1500 ms`)

---

## 3. Stress-Test & Edge-Case Audit (`tests/test_ml_qa.py`)

| Stress Condition | Behavior Verified | Confidence / Review Outcome |
| :--- | :--- | :--- |
| **Underexposed (dark)** | Safely normalized, bounded scores `[0, 1]` | `needs_manual_review = True` + low-light warning |
| **Overexposed (washed out)** | Highlight-clipping detector (`is_overexposed`) catches blown-out white pixels before CLAHE | `needs_manual_review = True` + washout warning |
| **Uneven directional shadow** | Gray-World + CLAHE stabilizes lighting; bounded scores | Handled cleanly without crashes |
| **Motion blur (21px kernel)** | Pre-CLAHE Laplacian sharpness check (`blur_var = 15.8 < 18.0`) | `needs_manual_review = True` + blur warning |
| **Low-res JPEG (48px, q=15)** | Bounded metrics; reduced confidence below `0.70` | `needs_manual_review = True` |
| **Sensor noise ($\sigma = 9$)** | Bounded metrics; stable classification | Handled smoothly |
| **Off-center & extreme zoom** | Border-Otsu + fallback ROI keep scores bounded | Handled smoothly |
| **Blank / solid frames (12, 135, 245)** | `uniform_frame` flag caps confidence (`<= 0.35`) | `needs_manual_review = True` |
| **Repeated-run determinism** | 3x identical-byte runs across onion/wheat/rice | Exact match on grade, confidence, metrics, explanation, overlay |

---

## 4. Failure-Mode Observations & Mitigations Applied

1. **Severe Overexposure Masking Defects (Fixed in Phase 3):** During QA probing, an artificially overexposed onion (`78%` pixels clipped `> 248`) yielded sharp clipping edges (`blur_var = 336.8`) while washing out surface defects (`defect_score` dropped from `0.23` to `0.08`), causing high false confidence (`0.784`). Added pre-CLAHE RGB channel clipping detection (`is_overexposed`, `is_underexposed`) in `ml_pipeline/preprocessing.py` and confidence capping in `backend/service.py` so blown-out or dark images reliably trigger `needs_manual_review = True`.
2. **Dark/Spotted Produce on Kraft Cardboard (Fixed in Phase 1/2):** Outliers from dark mold spots previously skewed raw `max_delta` Otsu scaling. Clamping Delta-E at the 92nd percentile with border-noise floor calibration eliminated false fallback boxes.
3. **Synthetic vs. Real Mandi Domain Gap (Known Limitation):** Current weights are trained on synthetic produce renders (`192` train / `60` val / `60` test). Before live APMC mandi rollout, fine-tuning on labeled smartphone photos across real Indian onion varieties, wheat, and rice under varied trays/lighting is required.
