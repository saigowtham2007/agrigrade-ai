"""Tests for synthetic dataset generation, MobileNetV3 model, and ONNX export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from ml_pipeline.config import CLASS_NAMES, IMAGE_SIZE
from ml_pipeline.dataset import ProduceGradeDataset, generate_synthetic_dataset
from ml_pipeline.model import build_mobilenetv3_classifier, export_model_to_onnx


def test_synthetic_dataset_and_dataloader(tmp_path: Path) -> None:
    data_dir = generate_synthetic_dataset(
        output_dir=tmp_path / "synth",
        samples_per_class_per_split={"train": 3, "val": 2, "test": 2},
        seed=7,
        overwrite=True,
    )
    for split, expected_per_cls in [("train", 3), ("val", 2), ("test", 2)]:
        for cls_name in CLASS_NAMES:
            files = list((data_dir / split / cls_name).glob("*.png"))
            assert len(files) == expected_per_cls

    ds = ProduceGradeDataset(data_dir / "train", is_train=True, image_size=IMAGE_SIZE)
    assert len(ds) == 12
    tensor, label = ds[0]
    assert tensor.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert tensor.dtype == torch.float32
    assert 0 <= label < len(CLASS_NAMES)


def test_mobilenetv3_forward_and_onnx_export(tmp_path: Path) -> None:
    model = build_mobilenetv3_classifier(num_classes=len(CLASS_NAMES), pretrained=False)
    model.eval()
    x = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (2, len(CLASS_NAMES))

    onnx_file = tmp_path / "test_agrigrade.onnx"
    exported = export_model_to_onnx(model, onnx_path=onnx_file, verify_parity=True)
    assert exported.exists()

    session = ort.InferenceSession(str(exported), providers=["CPUExecutionProvider"])
    ort_out = session.run(["logits"], {"input": x.numpy().astype(np.float32)})[0]
    assert ort_out.shape == (2, len(CLASS_NAMES))
    assert np.allclose(logits.numpy(), ort_out, atol=1e-3)
