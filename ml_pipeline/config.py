"""Shared configuration constants for the AgriGrade AI ML pipeline."""

from pathlib import Path

ML_PIPELINE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ML_PIPELINE_DIR.parent
ARTIFACTS_DIR = ML_PIPELINE_DIR / "artifacts"
SYNTHETIC_DATA_DIR = ML_PIPELINE_DIR / "data" / "synthetic"

CLASS_NAMES: tuple[str, ...] = ("Grade_A", "Grade_B", "Grade_C", "Reject")
GRADE_DISPLAY_MAP: dict[str, str] = {
    "Grade_A": "A",
    "Grade_B": "B",
    "Grade_C": "C",
    "Reject": "Reject",
}

SUPPORTED_CROPS: tuple[str, ...] = ("onion", "wheat", "rice")
DEFAULT_CROP: str = "onion"

IMAGE_SIZE: int = 224
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

DEFAULT_CHECKPOINT_PATH = ARTIFACTS_DIR / "agrigrade_mobilenetv3.pt"
DEFAULT_ONNX_PATH = ARTIFACTS_DIR / "agrigrade_mobilenetv3.onnx"
DEFAULT_METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"
DEFAULT_EVAL_REPORT_PATH = ARTIFACTS_DIR / "evaluation_report.json"

CONFIDENCE_REVIEW_THRESHOLD: float = 0.70
MAX_UPLOAD_BYTES: int = 10 * 1024 * 1024  # 10 MB
BLUR_LAPLACIAN_THRESHOLD: float = 18.0
MIN_IMAGE_DIMENSION: int = 32
