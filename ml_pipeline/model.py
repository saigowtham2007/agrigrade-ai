"""Lightweight MobileNetV3-Small produce quality classifier and ONNX exporter."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from ml_pipeline.config import CLASS_NAMES, IMAGE_SIZE

logger = logging.getLogger(__name__)


def build_mobilenetv3_classifier(
    num_classes: int = len(CLASS_NAMES),
    pretrained: bool = True,
    dropout: float = 0.2,
) -> nn.Module:
    """Create a MobileNetV3-Small backbone with a fine-tuned classification head."""
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    try:
        model = mobilenet_v3_small(weights=weights)
    except Exception as exc:
        logger.warning(
            "Could not load pretrained MobileNetV3-Small weights (%s); falling back to random init.",
            exc,
        )
        model = mobilenet_v3_small(weights=None)

    in_features = model.classifier[-1].in_features
    if hasattr(model.classifier, "__setitem__") and len(model.classifier) >= 2:
        if isinstance(model.classifier[-2], nn.Dropout):
            model.classifier[-2] = nn.Dropout(p=dropout, inplace=True)
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    else:
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    return model


def export_model_to_onnx(
    model: nn.Module,
    onnx_path: Path | str,
    image_size: int = IMAGE_SIZE,
    verify_parity: bool = True,
) -> Path:
    """Export a trained PyTorch classifier to ONNX and validate CPU ONNX Runtime parity."""
    output_path = Path(onnx_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cpu_model = model.to("cpu").eval()
    dummy_input = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)

    torch.onnx.export(
        cpu_model,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        dynamo=False,
    )

    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)

    if verify_parity:
        with torch.no_grad():
            pt_logits = cpu_model(dummy_input).numpy()
        session = ort.InferenceSession(
            str(output_path), providers=["CPUExecutionProvider"]
        )
        ort_logits = session.run(["logits"], {"input": dummy_input.numpy()})[0]
        max_diff = float(np.max(np.abs(pt_logits - ort_logits)))
        if max_diff > 1e-3:
            raise RuntimeError(
                f"ONNX export parity check failed (max_diff={max_diff:.6f} > 1e-3)."
            )
    return output_path
