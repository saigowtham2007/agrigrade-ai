"""Evaluate the trained AgriGrade ONNX classifier with F1, Confusion Matrix, ECE, and Brier Score."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from ml_pipeline.config import (
    CLASS_NAMES,
    DEFAULT_EVAL_REPORT_PATH,
    DEFAULT_METADATA_PATH,
    DEFAULT_ONNX_PATH,
    IMAGE_SIZE,
    SYNTHETIC_DATA_DIR,
)
from ml_pipeline.dataset import ProduceGradeDataset, generate_synthetic_dataset


def _softmax_batch(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(float(temperature), 1e-4)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over top-class confidences."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float32)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_true))
    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)
        prop = float(np.sum(in_bin)) / n
        if prop > 0:
            acc_in_bin = float(np.mean(accuracies[in_bin]))
            conf_in_bin = float(np.mean(confidences[in_bin]))
            ece += abs(acc_in_bin - conf_in_bin) * prop
    return float(ece)


def compute_multiclass_brier(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Compute multiclass Brier score (mean squared error between probs and one-hot labels)."""
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def evaluate_onnx_model(
    data_dir: Path = SYNTHETIC_DATA_DIR,
    split: str = "test",
    onnx_path: Path = DEFAULT_ONNX_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    report_path: Path = DEFAULT_EVAL_REPORT_PATH,
) -> dict:
    """Run CPU ONNX Runtime evaluation including accuracy, F1, confusion matrix, ECE, and Brier score."""
    if not Path(onnx_path).exists():
        raise FileNotFoundError(
            f"ONNX model not found at {onnx_path}. Run `python -m ml_pipeline.train` first."
        )

    temperature = 1.0
    if Path(metadata_path).exists():
        meta = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        temperature = float(meta.get("temperature", 1.0))

    data_root = generate_synthetic_dataset(output_dir=data_dir, overwrite=False)
    eval_ds = ProduceGradeDataset(data_root / split, is_train=False, image_size=IMAGE_SIZE)
    loader = DataLoader(eval_ds, batch_size=1, shuffle=False, num_workers=0)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    y_true: list[int] = []
    raw_logits_list: list[np.ndarray] = []
    latencies_ms: list[float] = []

    for tensor, label in loader:
        arr = tensor.numpy().astype(np.float32)
        t0 = time.perf_counter()
        logits = session.run(["logits"], {input_name: arr})[0]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        y_true.append(int(label.item()))
        raw_logits_list.append(logits[0])

    logits_mat = np.vstack(raw_logits_list).astype(np.float32)
    y_true_arr = np.array(y_true, dtype=np.int64)
    y_pred_arr = np.argmax(logits_mat, axis=1)

    uncalibrated_probs = _softmax_batch(logits_mat, temperature=1.0)
    calibrated_probs = _softmax_batch(logits_mat, temperature=temperature)

    ece_uncal = compute_ece(uncalibrated_probs, y_true_arr)
    ece_cal = compute_ece(calibrated_probs, y_true_arr)
    brier_uncal = compute_multiclass_brier(uncalibrated_probs, y_true_arr)
    brier_cal = compute_multiclass_brier(calibrated_probs, y_true_arr)

    labels = list(range(len(CLASS_NAMES)))
    accuracy = float(accuracy_score(y_true_arr, y_pred_arr))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average=None, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
    report_text = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        target_names=list(CLASS_NAMES),
        digits=4,
        zero_division=0,
    )

    per_class = {}
    for idx, cls_name in enumerate(CLASS_NAMES):
        per_class[cls_name] = {
            "precision": round(float(precision[idx]), 4),
            "recall": round(float(recall[idx]), 4),
            "f1_score": round(float(f1[idx]), 4),
            "support": int(support[idx]),
        }

    report = {
        "split": split,
        "num_samples": len(y_true),
        "accuracy": round(accuracy, 4),
        "macro_avg": {
            "precision": round(float(macro_p), 4),
            "recall": round(float(macro_r), 4),
            "f1_score": round(float(macro_f1), 4),
        },
        "weighted_avg": {
            "precision": round(float(weighted_p), 4),
            "recall": round(float(weighted_r), 4),
            "f1_score": round(float(weighted_f1), 4),
        },
        "calibration": {
            "temperature": round(temperature, 4),
            "ece_uncalibrated": round(ece_uncal, 4),
            "ece_calibrated": round(ece_cal, 4),
            "brier_uncalibrated": round(brier_uncal, 4),
            "brier_calibrated": round(brier_cal, 4),
        },
        "per_class": per_class,
        "confusion_matrix": {
            "labels": list(CLASS_NAMES),
            "matrix": cm.tolist(),
        },
        "mean_inference_ms": round(float(np.mean(latencies_ms)), 3),
        "p95_inference_ms": round(float(np.percentile(latencies_ms, 95)), 3),
        "onnx_path": str(onnx_path),
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== AgriGrade AI Evaluation Report (ONNX Runtime CPU) ===")
    print(f"Split: {split} | Samples: {len(y_true)} | Accuracy: {accuracy:.4f}")
    print(
        f"Calibration (T={temperature:.3f}): ECE {ece_uncal:.4f} -> {ece_cal:.4f} | "
        f"Brier {brier_uncal:.4f} -> {brier_cal:.4f}"
    )
    print(
        f"Mean Inference Time: {report['mean_inference_ms']:.2f} ms "
        f"(p95: {report['p95_inference_ms']:.2f} ms)"
    )
    print("\nClassification Report:")
    print(report_text)
    print("Confusion Matrix (rows=true, cols=pred):")
    header = "          " + " ".join(f"{name:>8}" for name in CLASS_NAMES)
    print(header)
    for idx, cls_name in enumerate(CLASS_NAMES):
        row_vals = " ".join(f"{int(v):>8d}" for v in cm[idx])
        print(f"{cls_name:<9} {row_vals}")

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate AgriGrade ONNX model.")
    parser.add_argument("--data-dir", type=Path, default=SYNTHETIC_DATA_DIR)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--onnx-path", type=Path, default=DEFAULT_ONNX_PATH)
    parser.add_argument("--metadata-path", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_EVAL_REPORT_PATH)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_onnx_model(
        data_dir=args.data_dir,
        split=args.split,
        onnx_path=args.onnx_path,
        metadata_path=args.metadata_path,
        report_path=args.report_path,
    )
