"""Train MobileNetV3-Small produce quality classifier with class weighting, temperature calibration, and ONNX export."""

from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar
from torch.utils.data import DataLoader

from ml_pipeline.config import (
    CLASS_NAMES,
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_METADATA_PATH,
    DEFAULT_ONNX_PATH,
    IMAGE_SIZE,
    SYNTHETIC_DATA_DIR,
)
from ml_pipeline.dataset import ProduceGradeDataset, generate_synthetic_dataset
from ml_pipeline.model import build_mobilenetv3_classifier, export_model_to_onnx


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_class_weights(dataset: ProduceGradeDataset, num_classes: int) -> torch.Tensor:
    """Compute inverse-frequency class weights normalized around 1.0."""
    counts = np.zeros(num_classes, dtype=np.float32)
    for _, label, _ in dataset.samples:
        counts[label] += 1.0
    counts = np.maximum(counts, 1.0)
    inv = float(counts.sum()) / (float(num_classes) * counts)
    inv = inv / float(np.mean(inv))
    return torch.tensor(inv, dtype=torch.float32)


def fit_temperature_scaling(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> float:
    """Fit scalar temperature T > 0 on validation logits to minimize NLL."""
    model.eval()
    all_logits: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    with torch.no_grad():
        for inputs, targets in val_loader:
            logits = model(inputs.to(device)).cpu()
            all_logits.append(logits)
            all_targets.append(targets.cpu())

    if not all_logits:
        return 1.0

    logits_cat = torch.cat(all_logits, dim=0)
    targets_cat = torch.cat(all_targets, dim=0)
    nll_criterion = nn.CrossEntropyLoss()

    def objective(temp: float) -> float:
        scaled = logits_cat / float(temp)
        return float(nll_criterion(scaled, targets_cat).item())

    res = minimize_scalar(objective, bounds=(1.0, 3.5), method="bounded")
    return float(np.clip(res.x, 1.0, 3.5)) if res.success else 1.0


def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits = model(inputs)
            loss = criterion(logits, targets)
            total_loss += float(loss.item()) * inputs.size(0)
            preds = logits.argmax(dim=1)
            correct += int((preds == targets).sum().item())
            total += int(targets.size(0))
    if total == 0:
        return 0.0, 0.0
    return total_loss / total, correct / total


def train_pipeline(
    data_dir: Path = SYNTHETIC_DATA_DIR,
    epochs: int = 12,
    batch_size: int = 16,
    lr: float = 8e-4,
    seed: int = 42,
    pretrained: bool = True,
    regenerate_data: bool = False,
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    onnx_path: Path = DEFAULT_ONNX_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
) -> dict:
    """Run dataset preparation, class-weighted MobileNetV3 training, temperature calibration, and ONNX export."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_root = generate_synthetic_dataset(
        output_dir=data_dir,
        seed=seed,
        overwrite=regenerate_data,
    )

    train_ds = ProduceGradeDataset(data_root / "train", is_train=True, image_size=IMAGE_SIZE)
    val_ds = ProduceGradeDataset(data_root / "val", is_train=False, image_size=IMAGE_SIZE)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_mobilenetv3_classifier(
        num_classes=len(CLASS_NAMES),
        pretrained=pretrained,
    ).to(device)

    class_weights = compute_class_weights(train_ds, len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.06)
    val_criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    history: list[dict] = []

    start_time = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        train_correct = 0
        train_total = 0

        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            running_loss += float(loss.item()) * inputs.size(0)
            train_correct += int((logits.argmax(dim=1) == targets).sum().item())
            train_total += int(targets.size(0))

        scheduler.step()
        train_loss = running_loss / max(1, train_total)
        train_acc = train_correct / max(1, train_total)
        val_loss, val_acc = evaluate_epoch(model, val_loader, val_criterion, device)

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                "val_loss": round(val_loss, 4),
                "val_acc": round(val_acc, 4),
            }
        )
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}",
            flush=True,
        )

        improved = (val_acc > best_val_acc) or (
            abs(val_acc - best_val_acc) < 1e-6 and val_loss < best_val_loss
        )
        if improved:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": list(CLASS_NAMES),
                    "image_size": IMAGE_SIZE,
                    "best_val_acc": best_val_acc,
                    "best_val_loss": best_val_loss,
                    "epoch": epoch,
                },
                checkpoint_path,
            )

    elapsed_sec = time.perf_counter() - start_time

    # Reload best weights, fit temperature scaling on val split, and export ONNX
    best_ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    export_model = build_mobilenetv3_classifier(
        num_classes=len(CLASS_NAMES), pretrained=False
    )
    export_model.load_state_dict(best_ckpt["model_state_dict"])
    temperature = fit_temperature_scaling(export_model, val_loader, torch.device("cpu"))

    exported_onnx = export_model_to_onnx(
        export_model, onnx_path=onnx_path, image_size=IMAGE_SIZE, verify_parity=True
    )

    metadata = {
        "backbone": "mobilenet_v3_small",
        "class_names": list(CLASS_NAMES),
        "image_size": IMAGE_SIZE,
        "best_epoch": best_epoch,
        "best_val_accuracy": round(best_val_acc, 4),
        "best_val_loss": round(best_val_loss, 4),
        "temperature": round(temperature, 4),
        "class_weights": [round(float(w), 4) for w in class_weights.cpu().tolist()],
        "label_smoothing": 0.06,
        "training_seconds": round(elapsed_sec, 2),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "onnx_path": str(exported_onnx),
        "checkpoint_path": str(checkpoint_path),
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(
        f"Training finished in {elapsed_sec:.2f}s. Best val_acc={best_val_acc:.4f} "
        f"(epoch {best_epoch}), T={temperature:.3f}. Exported ONNX -> {exported_onnx}",
        flush=True,
    )
    return {"metadata": metadata, "history": history}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AgriGrade MobileNetV3-Small classifier.")
    parser.add_argument("--data-dir", type=Path, default=SYNTHETIC_DATA_DIR)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--regenerate-data", action="store_true")
    parser.add_argument("--checkpoint-path", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--onnx-path", type=Path, default=DEFAULT_ONNX_PATH)
    parser.add_argument("--metadata-path", type=Path, default=DEFAULT_METADATA_PATH)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_pipeline(
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        pretrained=not args.no_pretrained,
        regenerate_data=args.regenerate_data,
        checkpoint_path=args.checkpoint_path,
        onnx_path=args.onnx_path,
        metadata_path=args.metadata_path,
    )
