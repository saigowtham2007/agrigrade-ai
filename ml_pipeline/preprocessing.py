"""OpenCV preprocessing, crop segmentation, and quantitative feature extraction."""

from __future__ import annotations

import base64
import io
import math
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from ml_pipeline.config import (
    BLUR_LAPLACIAN_THRESHOLD,
    DEFAULT_CROP,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MIN_IMAGE_DIMENSION,
    SUPPORTED_CROPS,
)


REFERENCE_COIN_DIAMETER_MM = 25.0


class InvalidImageError(ValueError):
    """Raised when uploaded bytes cannot be decoded into a valid produce image."""


@dataclass(slots=True)
class ColorMetrics:
    mean_h: float
    mean_s: float
    mean_v: float
    color_uniformity: float
    color_score: float


@dataclass(slots=True)
class SizeMetrics:
    relative_area: float
    contour_area_px: float
    bounding_box: dict[str, int]
    estimated_diameter_px: float
    aspect_ratio: float
    circularity: float
    contour_count: int
    size_score: float
    calibration: dict[str, Any]


@dataclass(slots=True)
class DefectMetrics:
    spot_ratio: float
    dark_spot_ratio: float
    discoloration_ratio: float
    defect_score: float


@dataclass(slots=True)
class PreprocessingResult:
    original_bgr: np.ndarray
    normalized_bgr: np.ndarray
    annotated_bgr: np.ndarray
    model_input: np.ndarray
    foreground_mask: np.ndarray
    segmentation_mode: str
    color_metrics: ColorMetrics
    size_metrics: SizeMetrics
    defect_metrics: DefectMetrics
    blur_variance: float
    is_blurry: bool
    is_overexposed: bool
    is_underexposed: bool
    is_uniform_frame: bool
    low_foreground_coverage: bool
    is_crop_mismatch: bool
    sanity_warning: str | None
    coin_circle: tuple[int, int, int] | None
    original_shape: tuple[int, int]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "segmentation_mode": self.segmentation_mode,
            "blur_variance": round(self.blur_variance, 2),
            "is_blurry": self.is_blurry,
            "is_overexposed": self.is_overexposed,
            "is_underexposed": self.is_underexposed,
            "is_uniform_frame": self.is_uniform_frame,
            "low_foreground_coverage": self.low_foreground_coverage,
            "is_crop_mismatch": self.is_crop_mismatch,
            "sanity_warning": self.sanity_warning,
            "calibration_mode": self.size_metrics.calibration.get("mode", "relative"),
            "original_shape": {
                "height": self.original_shape[0],
                "width": self.original_shape[1],
            },
            "color_metrics": asdict(self.color_metrics),
            "size_metrics": asdict(self.size_metrics),
            "defect_metrics": asdict(self.defect_metrics),
        }


def decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    """Decode raw bytes into an upright BGR uint8 numpy array, validating integrity."""
    if not image_bytes:
        raise InvalidImageError("Uploaded file is empty.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as pil_img:
            pil_img.load()
            pil_img = ImageOps.exif_transpose(pil_img)
            rgb_img = pil_img.convert("RGB")
            rgb_arr = np.asarray(rgb_img, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError("Corrupted or unsupported image file.") from exc

    if rgb_arr.ndim != 3 or rgb_arr.shape[2] != 3:
        raise InvalidImageError("Image must have 3 color channels.")

    height, width = rgb_arr.shape[:2]
    if height < MIN_IMAGE_DIMENSION or width < MIN_IMAGE_DIMENSION:
        raise InvalidImageError(
            f"Image dimensions ({width}x{height}) are too small; "
            f"minimum required is {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION}."
        )

    return cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)


def apply_white_balance(bgr_image: np.ndarray) -> np.ndarray:
    """Apply Gray-World white balance with bounded gains to resist color-cast collapse."""
    img_float = bgr_image.astype(np.float32)
    channel_means = img_float.mean(axis=(0, 1))
    gray_target = float(channel_means.mean())
    if gray_target < 1.0:
        return bgr_image.copy()

    gains = np.clip(gray_target / (channel_means + 1e-6), 0.65, 1.65)
    balanced = img_float * gains[np.newaxis, np.newaxis, :]
    return np.clip(balanced, 0.0, 255.0).astype(np.uint8)


def apply_clahe(
    bgr_image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Normalize local contrast in LAB space (L channel only) to preserve hue."""
    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_norm = clahe.apply(l_chan)
    merged = cv2.merge((l_norm, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def normalize_lighting(bgr_image: np.ndarray) -> np.ndarray:
    """Run white balance followed by CLAHE lighting normalization."""
    balanced = apply_white_balance(bgr_image)
    return apply_clahe(balanced)


def _resize_for_analysis(
    bgr_image: np.ndarray, max_side: int = 384
) -> tuple[np.ndarray, float]:
    height, width = bgr_image.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return bgr_image, 1.0
    scale = max_side / float(longest)
    new_w = max(MIN_IMAGE_DIMENSION, int(round(width * scale)))
    new_h = max(MIN_IMAGE_DIMENSION, int(round(height * scale)))
    resized = cv2.resize(bgr_image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def _compute_blur_variance(bgr_image: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """Compute raw and block-suppressed Laplacian variance inside the active ROI."""
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(mask > 0)
    if len(ys) > 100:
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        roi = gray[y0:y1, x0:x1]
        if roi.size >= 64:
            gray = roi
    raw_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    smoothed = cv2.GaussianBlur(gray, (3, 3), 0.9)
    smoothed_var = float(cv2.Laplacian(smoothed, cv2.CV_64F).var())
    return raw_var, smoothed_var


def segment_produce(
    normalized_bgr: np.ndarray,
    crop_type: str = DEFAULT_CROP,
) -> tuple[np.ndarray, list[np.ndarray], str, bool]:
    """Segment produce from background using border-LAB distance + Otsu + dense-bed fallback.

    Returns (mask_uint8, contours, segmentation_mode, is_uniform_frame).
    """
    h, w = normalized_bgr.shape[:2]
    total_pixels = h * w
    gray = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2GRAY)
    if float(gray.std()) < 4.5:
        mask = np.ones((h, w), dtype=np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return mask, list(contours), "uniform_frame", True

    # Smooth LAB slightly before border estimation so fine background texture
    # (e.g. wood grain or jute weave) does not inflate background noise floor.
    lab_raw = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2LAB)
    lab = cv2.GaussianBlur(lab_raw, (7, 7), 0).astype(np.float32)
    border_y = max(4, int(round(h * 0.06)))
    border_x = max(4, int(round(w * 0.06)))

    border_samples = np.concatenate(
        [
            lab[:border_y, :, :].reshape(-1, 3),
            lab[-border_y:, :, :].reshape(-1, 3),
            lab[:, :border_x, :].reshape(-1, 3),
            lab[:, -border_x:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_median = np.median(border_samples, axis=0)
    border_delta_e = np.linalg.norm(
        border_samples - bg_median[np.newaxis, :], axis=1
    )
    bg_p95 = float(np.percentile(border_delta_e, 95))
    bg_p98 = float(np.percentile(border_delta_e, 98))

    delta_e = np.linalg.norm(lab - bg_median[np.newaxis, np.newaxis, :], axis=2)

    p95 = float(np.percentile(delta_e, 95))
    if p95 < 10.0 and crop_type in ("wheat", "rice"):
        # Frame likely filled edge-to-edge with grains; isolate textured kernels / central bed.
        edges = cv2.Canny(gray, 35, 110)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        if float(np.count_nonzero(closed)) / total_pixels > 0.15:
            contours, _ = cv2.findContours(
                closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            return closed, list(contours), "dense_bed", False

    # Clamp extreme outlier spots before Otsu so dark blemishes do not split the histogram
    # between produce skin and spots instead of background and produce.
    scale_cap = max(float(np.percentile(delta_e, 92)), bg_p98 * 1.8, 35.0)
    scaled_delta = np.clip((delta_e / scale_cap) * 255.0, 0, 255).astype(np.uint8)
    otsu_level, _ = cv2.threshold(
        scaled_delta, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    otsu_de = (float(otsu_level) / 255.0) * scale_cap
    fg_thresh = max(otsu_de, bg_p95 + 4.0)
    otsu_mask = np.where(delta_e > fg_thresh, 255, 0).astype(np.uint8)

    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    refined = cv2.morphologyEx(otsu_mask, cv2.MORPH_CLOSE, close_k)
    refined = cv2.morphologyEx(refined, cv2.MORPH_OPEN, open_k)

    raw_contours, _ = cv2.findContours(
        refined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    min_contour_area = max(24.0, total_pixels * 0.004)
    kept_contours = [c for c in raw_contours if cv2.contourArea(c) >= min_contour_area]

    clean_mask = np.zeros((h, w), dtype=np.uint8)
    if kept_contours:
        cv2.drawContours(clean_mask, kept_contours, -1, 255, thickness=cv2.FILLED)

    fg_ratio = float(np.count_nonzero(clean_mask)) / float(total_pixels)
    if fg_ratio < 0.03 or fg_ratio > 0.96:
        # Fallback to central ellipsoid ROI when background matches produce closely
        fallback = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(
            fallback,
            (w // 2, h // 2),
            (max(8, int(w * 0.4)), max(8, int(h * 0.4))),
            0,
            0,
            360,
            255,
            -1,
        )
        fb_contours, _ = cv2.findContours(
            fallback, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        mode = "dense_bed" if fg_ratio > 0.96 else "central_fallback"
        return fallback, list(fb_contours), mode, False

    return clean_mask, kept_contours, "border_otsu", False


def extract_color_metrics(
    normalized_bgr: np.ndarray,
    mask: np.ndarray,
    crop_type: str = DEFAULT_CROP,
) -> ColorMetrics:
    """Compute circular mean HSV values and color uniformity score within mask."""
    hsv = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2HSV)
    fg = hsv[mask > 0]
    if fg.size == 0:
        return ColorMetrics(0.0, 0.0, 0.0, 0.0, 0.0)

    h_vals = fg[:, 0].astype(np.float32)
    s_vals = fg[:, 1].astype(np.float32)
    v_vals = fg[:, 2].astype(np.float32)

    # OpenCV Hue is [0, 179]; map to [0, 2*pi) for circular statistics.
    angles = h_vals * (2.0 * math.pi / 180.0)
    weights = np.clip(s_vals / 255.0, 0.15, 1.0)
    sin_mean = float(np.average(np.sin(angles), weights=weights))
    cos_mean = float(np.average(np.cos(angles), weights=weights))
    mean_angle = math.atan2(sin_mean, cos_mean)
    if mean_angle < 0:
        mean_angle += 2.0 * math.pi
    mean_h = mean_angle * (180.0 / (2.0 * math.pi))

    resultant_len = min(1.0, math.hypot(sin_mean, cos_mean))
    # Circular variance is (1 - R), bounded [0, 1].
    hue_uniformity = resultant_len
    sat_std_norm = float(np.std(s_vals)) / 128.0
    val_std_norm = float(np.std(v_vals)) / 128.0

    # Rice is naturally low-saturation, so weight hue variance less when saturation is low.
    mean_s = float(np.mean(s_vals))
    mean_v = float(np.mean(v_vals))
    sat_factor = min(1.0, mean_s / 60.0)
    weighted_hue_term = (1.0 - sat_factor) * 0.92 + sat_factor * hue_uniformity

    color_uniformity = float(
        np.clip(
            0.50 * weighted_hue_term
            + 0.25 * max(0.0, 1.0 - sat_std_norm)
            + 0.25 * max(0.0, 1.0 - val_std_norm),
            0.0,
            1.0,
        )
    )

    # Crop-specific color appropriateness heuristic combined with uniformity
    crop_key = crop_type.lower() if crop_type.lower() in SUPPORTED_CROPS else DEFAULT_CROP
    if crop_key == "onion":
        # Healthy red/purple onions (H near 0/160-179) or yellow/golden onions (H ~12-28)
        is_red = mean_h >= 145 or mean_h <= 12
        is_yellow = 12 < mean_h <= 32
        hue_fit = 0.95 if is_red else (0.90 if is_yellow else 0.60)
        sat_fit = float(np.clip(mean_s / 95.0, 0.25, 1.0))
        val_fit = float(np.clip(mean_v / 95.0, 0.30, 1.0))
        crop_fit = 0.45 * hue_fit + 0.30 * sat_fit + 0.25 * val_fit
    elif crop_key == "wheat":
        # Golden-amber hue around 14-30
        hue_dist = min(abs(mean_h - 21.0), 180.0 - abs(mean_h - 21.0))
        hue_fit = max(0.35, 1.0 - hue_dist / 35.0)
        sat_fit = float(np.clip(mean_s / 85.0, 0.30, 1.0))
        val_fit = float(np.clip(mean_v / 115.0, 0.35, 1.0))
        crop_fit = 0.45 * hue_fit + 0.30 * sat_fit + 0.25 * val_fit
    else:  # rice
        # Clean bright ivory/white: high Value, low-to-moderate Saturation
        val_fit = float(np.clip(mean_v / 165.0, 0.25, 1.0))
        cleanliness = float(np.clip(1.0 - max(0.0, mean_s - 65.0) / 140.0, 0.35, 1.0))
        crop_fit = 0.55 * val_fit + 0.45 * cleanliness

    color_score = float(np.clip(0.65 * color_uniformity + 0.35 * crop_fit, 0.0, 1.0))
    return ColorMetrics(
        mean_h=round(mean_h, 2),
        mean_s=round(mean_s, 2),
        mean_v=round(mean_v, 2),
        color_uniformity=round(color_uniformity, 4),
        color_score=round(color_score, 4),
    )


def extract_size_metrics(
    mask: np.ndarray,
    contours: list[np.ndarray],
    crop_type: str = DEFAULT_CROP,
    scale_to_original: float = 1.0,
    reference_mm_per_px: float | None = None,
    segmentation_mode: str = "border_otsu",
) -> SizeMetrics:
    """Estimate produce size, contour geometry, and normalized size score.

    Includes a calibration hook (`reference_mm_per_px`) for coin/marker scaling.
    """
    h, w = mask.shape[:2]
    total_area = float(max(1, h * w))
    fg_area = float(np.count_nonzero(mask))
    relative_area = float(np.clip(fg_area / total_area, 0.0, 1.0))

    if contours:
        largest = max(contours, key=cv2.contourArea)
        largest_area = float(cv2.contourArea(largest))
        perimeter = float(cv2.arcLength(largest, True))
        bx, by, bw, bh = cv2.boundingRect(mask)
        circularity = (
            min(1.0, (4.0 * math.pi * largest_area) / (perimeter * perimeter))
            if perimeter > 1e-3
            else 0.0
        )
    else:
        largest_area = fg_area
        bx, by, bw, bh = 0, 0, w, h
        circularity = 0.0

    inv_scale = 1.0 / max(scale_to_original, 1e-6)
    orig_bx = int(round(bx * inv_scale))
    orig_by = int(round(by * inv_scale))
    orig_bw = int(round(bw * inv_scale))
    orig_bh = int(round(bh * inv_scale))
    orig_contour_area = largest_area * (inv_scale * inv_scale)

    eq_diameter_analysis = 2.0 * math.sqrt(max(0.0, largest_area) / math.pi)
    eq_diameter_orig = eq_diameter_analysis * inv_scale
    aspect_ratio = float(min(bw, bh) / max(1, max(bw, bh)))

    # Size score calculation calibrated by produce type
    crop_key = crop_type.lower() if crop_type.lower() in SUPPORTED_CROPS else DEFAULT_CROP
    if crop_key == "onion":
        # Larger, rounder bulbs within frame bounds score highest; tiny shriveled bulbs score low.
        area_score = float(np.clip((relative_area - 0.03) / 0.28, 0.05, 1.0))
        shape_score = float(np.clip(0.55 * circularity + 0.45 * aspect_ratio, 0.1, 1.0))
        size_score = float(np.clip(0.72 * area_score + 0.28 * shape_score, 0.0, 1.0))
    else:
        # Wheat / rice grains: evaluate grain cluster coverage & contour uniformity
        area_score = float(np.clip((relative_area - 0.05) / 0.40, 0.10, 1.0))
        shape_score = float(np.clip(0.5 * aspect_ratio + 0.5 * min(1.0, circularity + 0.2), 0.2, 1.0))
        size_score = float(np.clip(0.75 * area_score + 0.25 * shape_score, 0.0, 1.0))

    if segmentation_mode in ("central_fallback", "uniform_frame"):
        size_score = min(size_score, 0.52)

    calibration = {
        "mode": "coin_calibrated" if reference_mm_per_px is not None else "relative",
        "reference_marker_detected": reference_mm_per_px is not None,
        "mm_per_px": round(float(reference_mm_per_px), 4) if reference_mm_per_px is not None else None,
        "estimated_width_mm": (
            round(orig_bw * reference_mm_per_px, 2)
            if reference_mm_per_px is not None
            else None
        ),
        "estimated_height_mm": (
            round(orig_bh * reference_mm_per_px, 2)
            if reference_mm_per_px is not None
            else None
        ),
    }

    return SizeMetrics(
        relative_area=round(relative_area, 4),
        contour_area_px=round(orig_contour_area, 1),
        bounding_box={"x": orig_bx, "y": orig_by, "width": orig_bw, "height": orig_bh},
        estimated_diameter_px=round(eq_diameter_orig, 2),
        aspect_ratio=round(aspect_ratio, 4),
        circularity=round(circularity, 4),
        contour_count=len(contours),
        size_score=round(size_score, 4),
        calibration=calibration,
    )


def extract_defect_details(
    normalized_bgr: np.ndarray,
    mask: np.ndarray,
    crop_type: str = DEFAULT_CROP,
) -> tuple[DefectMetrics, np.ndarray, np.ndarray]:
    """Detect surface spots, bruises, and discoloration and return metrics + masks."""
    empty_mask = np.zeros(normalized_bgr.shape[:2], dtype=np.uint8)
    fg_pixels = int(np.count_nonzero(mask))
    if fg_pixels < 25:
        return DefectMetrics(0.0, 0.0, 0.0, 0.0), empty_mask, empty_mask

    # Erode slightly to ignore boundary shadows along produce edges
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    eroded = cv2.erode(mask, erode_k, iterations=1)
    active_mask = eroded if int(np.count_nonzero(eroded)) >= max(25, fg_pixels // 3) else mask
    active_count = int(np.count_nonzero(active_mask))

    lab = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)

    fg_lab = lab[active_mask > 0].astype(np.float32)
    median_lab = np.median(fg_lab, axis=0)

    # Neutralize background L-values before adaptive thresholding so produce borders
    # do not suffer edge-halo false positives against bright/dark trays.
    l_filled = l_chan.copy()
    l_filled[mask == 0] = int(np.clip(round(float(median_lab[0])), 0, 255))

    # Adaptive thresholding on inverted L-channel highlights local dark spots/rot/mold
    inv_l = cv2.bitwise_not(l_filled)
    adaptive_spots = cv2.adaptiveThreshold(
        inv_l,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=25,
        C=-24,
    )
    adaptive_spots = cv2.bitwise_and(adaptive_spots, active_mask)

    # Also capture gross dark necrosis / discoloration relative to median surface LAB
    lab_float = lab.astype(np.float32)
    chroma_dist = np.linalg.norm(
        lab_float[:, :, 1:3] - median_lab[np.newaxis, np.newaxis, 1:3], axis=2
    )
    dark_drop = median_lab[0] - lab_float[:, :, 0]

    discolor_mask = np.zeros_like(active_mask)
    discolor_cond = ((chroma_dist > 34.0) | (dark_drop > 52.0)) & (active_mask > 0)
    discolor_mask[discolor_cond] = 255

    # Remove single-pixel speckle noise
    clean_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    adaptive_clean = cv2.morphologyEx(adaptive_spots, cv2.MORPH_OPEN, clean_k)
    discolor_clean = cv2.morphologyEx(discolor_mask, cv2.MORPH_OPEN, clean_k)
    combined = cv2.bitwise_or(adaptive_clean, discolor_clean)

    dark_spot_ratio = float(np.count_nonzero(adaptive_clean)) / float(active_count)
    discoloration_ratio = float(np.count_nonzero(discolor_clean)) / float(active_count)
    spot_ratio = float(np.count_nonzero(combined)) / float(active_count)

    # Map spot_ratio smoothly to [0.0, 1.0] defect severity score;
    # grain beds have ~5% natural inter-kernel shadow crevices.
    if crop_type.strip().lower() in ("wheat", "rice"):
        defect_score = float(np.clip((spot_ratio - 0.05) * 2.1, 0.0, 1.0))
    else:
        defect_score = float(np.clip(spot_ratio * 2.2, 0.0, 1.0))

    metrics = DefectMetrics(
        spot_ratio=round(spot_ratio, 4),
        dark_spot_ratio=round(dark_spot_ratio, 4),
        discoloration_ratio=round(discoloration_ratio, 4),
        defect_score=round(defect_score, 4),
    )
    return metrics, adaptive_clean, discolor_clean


def extract_defect_metrics(
    normalized_bgr: np.ndarray,
    mask: np.ndarray,
) -> DefectMetrics:
    """Detect surface spots, bruises, and discoloration using adaptive thresholding."""
    metrics, _, _ = extract_defect_details(normalized_bgr, mask)
    return metrics


def detect_reference_coin(
    analysis_bgr: np.ndarray,
    diameter_mm: float = REFERENCE_COIN_DIAMETER_MM,
) -> tuple[tuple[int, int, int] | None, float | None]:
    """Detect a circular metallic reference coin placed in an outer corner guide.

    Returns ((cx, cy, radius_px), mm_per_px_analysis) or (None, None) when absent.
    """
    h, w = analysis_bgr.shape[:2]
    min_side = min(h, w)
    if min_side < 80:
        return None, None

    gray = cv2.cvtColor(analysis_bgr, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (5, 5), 1.2)
    hsv = cv2.cvtColor(analysis_bgr, cv2.COLOR_BGR2HSV)

    min_r = max(7, int(round(min_side * 0.035)))
    max_r = max(min_r + 4, int(round(min_side * 0.13)))

    circles = cv2.HoughCircles(
        gray_blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max_r * 2,
        param1=105,
        param2=28,
        minRadius=min_r,
        maxRadius=max_r,
    )
    if circles is None:
        return None, None

    corner_x = int(round(w * 0.36))
    corner_y = int(round(h * 0.36))
    grad_x = cv2.Sobel(gray_blur, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray_blur, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(grad_x, grad_y)

    best_candidate: tuple[float, tuple[int, int, int]] | None = None
    for raw_c in circles[0]:
        cx, cy, r = int(round(raw_c[0])), int(round(raw_c[1])), int(round(raw_c[2]))
        if r < min_r or r > max_r:
            continue
        if cx - r < 2 or cy - r < 2 or cx + r >= w - 2 or cy + r >= h - 2:
            continue
        # Must sit inside an outer corner quadrant (away from central produce zone)
        in_corner = (cx <= corner_x or cx >= w - corner_x) and (
            cy <= corner_y or cy >= h - corner_y
        )
        if not in_corner:
            continue

        yy, xx = np.ogrid[:h, :w]
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        inner_mask = dist <= max(2.0, r * 0.72)
        rim_mask = (dist >= max(2.0, r - 2.0)) & (dist <= r + 2.0)

        mean_sat = float(np.mean(hsv[:, :, 1][inner_mask]))
        inner_std = float(np.std(gray[inner_mask]))
        rim_strength = float(np.mean(grad_mag[rim_mask])) if np.any(rim_mask) else 0.0

        # Metallic/neutral coin disc with strong circular border contrast
        if mean_sat <= 115.0 and inner_std <= 42.0 and rim_strength >= 22.0:
            score = rim_strength - 0.3 * inner_std
            if best_candidate is None or score > best_candidate[0]:
                best_candidate = (score, (cx, cy, r))

    if best_candidate is None:
        return None, None

    cx, cy, r = best_candidate[1]
    mm_per_px = diameter_mm / (2.0 * float(r))
    return (cx, cy, r), mm_per_px


def check_crop_sanity(
    color_metrics: ColorMetrics,
    size_metrics: SizeMetrics,
    segmentation_mode: str,
    is_uniform_frame: bool,
    crop_type: str,
) -> tuple[bool, bool, str | None]:
    """Detect insufficient foreground coverage or extreme crop-color mismatch."""
    low_coverage = (
        is_uniform_frame
        or segmentation_mode == "central_fallback"
        or size_metrics.relative_area < 0.035
    )

    h = color_metrics.mean_h
    s = color_metrics.mean_s
    v = color_metrics.mean_v
    crop_key = crop_type.strip().lower()

    is_mismatch = False
    mismatch_reason: str | None = None

    # Vibrant blue / cyan / indigo background does not match onion, wheat, or rice
    if 88.0 <= h <= 138.0 and s >= 85.0:
        is_mismatch = True
        mismatch_reason = (
            f"Foreground hue/saturation does not match '{crop_key}' produce; check sample or crop selection."
        )
    elif crop_key == "rice" and s >= 110.0 and (h >= 145.0 or h <= 10.0):
        is_mismatch = True
        mismatch_reason = (
            "Saturated red/purple color profile mismatches 'rice'; verify selected crop type."
        )
    elif crop_key == "wheat" and s >= 105.0 and (h >= 140.0 or h <= 8.0):
        is_mismatch = True
        mismatch_reason = (
            "Crimson/purple color profile mismatches golden 'wheat'; verify selected crop type."
        )
    elif crop_key == "onion" and s < 26.0 and v > 185.0 and not is_uniform_frame:
        is_mismatch = True
        mismatch_reason = (
            "Bright white low-saturation sample mismatches 'onion'; verify if grain crop was intended."
        )

    warning = mismatch_reason
    if warning is None and low_coverage and not is_uniform_frame:
        warning = (
            "Foreground produce occupies too little frame area (<3.5%); move camera closer or retake."
        )

    return low_coverage, is_mismatch, warning


def render_annotated_preview(
    base_bgr: np.ndarray,
    mask: np.ndarray,
    contours: list[np.ndarray],
    dark_spot_mask: np.ndarray,
    discolor_mask: np.ndarray,
    segmentation_mode: str = "border_otsu",
    is_uniform_frame: bool = False,
    coin_circle: tuple[int, int, int] | None = None,
) -> np.ndarray:
    """Render crop contour bounding box and semi-transparent defect/discoloration overlays."""
    canvas = base_bgr.copy()
    h, w = canvas.shape[:2]

    # 1. Semi-transparent red overlay for dark spots/rot & amber for discoloration
    amber_only = cv2.bitwise_and(discolor_mask, cv2.bitwise_not(dark_spot_mask))
    if np.any(amber_only > 0):
        amber_layer = canvas.copy()
        amber_layer[amber_only > 0] = (14, 158, 245)  # BGR amber
        canvas = cv2.addWeighted(amber_layer, 0.42, canvas, 0.58, 0)
        amber_contours, _ = cv2.findContours(
            amber_only, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(canvas, amber_contours, -1, (10, 130, 230), 1, lineType=cv2.LINE_AA)

    if np.any(dark_spot_mask > 0):
        red_layer = canvas.copy()
        red_layer[dark_spot_mask > 0] = (40, 40, 235)  # BGR red
        canvas = cv2.addWeighted(red_layer, 0.48, canvas, 0.52, 0)
        red_contours, _ = cv2.findContours(
            dark_spot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(canvas, red_contours, -1, (30, 30, 220), 1, lineType=cv2.LINE_AA)

    # 2. Crop contour and bounding box
    if not is_uniform_frame and contours:
        cv2.drawContours(canvas, contours, -1, (74, 212, 102), 1, lineType=cv2.LINE_AA)

    bx, by, bw, bh = cv2.boundingRect(mask) if np.any(mask > 0) else (0, 0, w, h)
    box_color = (16, 163, 74) if not is_uniform_frame else (11, 158, 245)
    # Clamp bounding box slightly inside frame so border strokes stay fully visible
    x0 = max(1, bx)
    y0 = max(1, by)
    x1 = min(w - 2, bx + bw)
    y1 = min(h - 2, by + bh)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), box_color, 2, lineType=cv2.LINE_AA)

    # Corner accents on bounding box
    corner = max(8, min(bw, bh) // 7)
    for cx, cy, dx, dy in [
        (x0, y0, 1, 1),
        (x1, y0, -1, 1),
        (x0, y1, 1, -1),
        (x1, y1, -1, -1),
    ]:
        cv2.line(canvas, (cx, cy), (cx + dx * corner, cy), (255, 255, 255), 2, lineType=cv2.LINE_AA)
        cv2.line(canvas, (cx, cy), (cx, cy + dy * corner), (255, 255, 255), 2, lineType=cv2.LINE_AA)

    label = "CROP ROI" if not is_uniform_frame else "LOW CONTRAST"
    if segmentation_mode == "dense_bed":
        label = "GRAIN BED"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
    tag_y0 = max(2, y0 - th - 8) if y0 > th + 10 else min(h - th - 10, y0 + 2)
    cv2.rectangle(canvas, (x0, tag_y0), (min(w - 2, x0 + tw + 10), tag_y0 + th + 6), box_color, -1)
    cv2.putText(
        canvas,
        label,
        (x0 + 5, tag_y0 + th + 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    # 3. Highlight detected 25mm reference coin if present
    if coin_circle is not None:
        ccx, ccy, cr = coin_circle
        cv2.circle(canvas, (ccx, ccy), cr, (235, 206, 54), 2, lineType=cv2.LINE_AA)
        cv2.putText(
            canvas,
            "25mm REF",
            (max(2, ccx - cr), max(12, ccy - cr - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (235, 206, 54),
            1,
            cv2.LINE_AA,
        )
    return canvas


def encode_image_data_url(
    bgr_image: np.ndarray,
    fmt: str = "png",
    max_side: int | None = None,
    jpeg_quality: int = 85,
) -> str:
    """Encode a BGR image into a base64 data URL (PNG or JPEG)."""
    img = bgr_image
    if max_side is not None:
        h, w = img.shape[:2]
        longest = max(h, w)
        if longest > max_side:
            scale = max_side / float(longest)
            img = cv2.resize(
                img,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )

    fmt_clean = fmt.lower().lstrip(".")
    if fmt_clean in ("jpg", "jpeg"):
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        mime = "image/jpeg"
    else:
        ok, buf = cv2.imencode(".png", img)
        mime = "image/png"

    if not ok:
        raise ValueError(f"Failed to encode preview image as {fmt_clean}.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def prepare_model_input(
    normalized_bgr: np.ndarray,
    image_size: int = IMAGE_SIZE,
) -> np.ndarray:
    """Convert normalized BGR image into (1, 3, H, W) float32 NCHW tensor for ONNX/PyTorch."""
    rgb = cv2.cvtColor(normalized_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
    arr = resized.astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    norm = (arr - mean) / std
    chw = np.transpose(norm, (2, 0, 1))
    return np.expand_dims(chw, axis=0).astype(np.float32)


def run_preprocessing(
    image_input: bytes | np.ndarray,
    crop_type: str = DEFAULT_CROP,
    reference_mm_per_px: float | None = None,
) -> PreprocessingResult:
    """Execute full OpenCV preprocessing + segmentation + feature extraction pipeline."""
    if isinstance(image_input, (bytes, bytearray)):
        bgr = decode_image_bytes(bytes(image_input))
    elif isinstance(image_input, np.ndarray):
        if image_input.ndim != 3 or image_input.shape[2] != 3:
            raise InvalidImageError("Input numpy image must have shape (H, W, 3).")
        if (
            image_input.shape[0] < MIN_IMAGE_DIMENSION
            or image_input.shape[1] < MIN_IMAGE_DIMENSION
        ):
            raise InvalidImageError("Input image dimensions are too small.")
        bgr = image_input.copy()
    else:
        raise InvalidImageError("Expected bytes or numpy.ndarray image input.")

    orig_shape = (int(bgr.shape[0]), int(bgr.shape[1]))
    analysis_bgr, scale = _resize_for_analysis(bgr, max_side=384)
    normalized_bgr = normalize_lighting(analysis_bgr)

    coin_circle, coin_mm_per_px_analysis = detect_reference_coin(analysis_bgr)
    effective_mm_per_px = reference_mm_per_px
    if effective_mm_per_px is None and coin_mm_per_px_analysis is not None:
        effective_mm_per_px = coin_mm_per_px_analysis * scale

    mask, contours, seg_mode, is_uniform = segment_produce(
        normalized_bgr, crop_type=crop_type
    )
    if coin_circle is not None and not is_uniform:
        ccx, ccy, cr = coin_circle
        cv2.circle(mask, (ccx, ccy), cr + 3, 0, -1)
        cleaned_contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        min_area = max(24.0, mask.size * 0.004)
        contours = [c for c in cleaned_contours if cv2.contourArea(c) >= min_area]

    blur_var, smoothed_blur_var = _compute_blur_variance(analysis_bgr, mask)
    is_blurry = (blur_var < BLUR_LAPLACIAN_THRESHOLD) or (
        smoothed_blur_var < 6.0 and blur_var < 80.0
    )

    fg_raw = analysis_bgr[mask > 0]
    if fg_raw.size > 0:
        overexposed_fg = float(np.mean(np.min(fg_raw, axis=1) >= 246))
        underexposed_fg = float(np.mean(np.max(fg_raw, axis=1) <= 32))
        mean_fg_luma = float(np.mean(fg_raw))
    else:
        overexposed_fg = 0.0
        underexposed_fg = 0.0
        mean_fg_luma = float(np.mean(analysis_bgr))
    overexposed_frame = float(np.mean(np.min(analysis_bgr, axis=2) >= 246))
    is_overexposed = (overexposed_fg >= 0.45) or (overexposed_frame >= 0.55)
    is_underexposed = (underexposed_fg >= 0.55) or (mean_fg_luma < 36.0)

    color_metrics = extract_color_metrics(normalized_bgr, mask, crop_type=crop_type)
    size_metrics = extract_size_metrics(
        mask,
        contours,
        crop_type=crop_type,
        scale_to_original=scale,
        reference_mm_per_px=effective_mm_per_px,
        segmentation_mode=seg_mode,
    )
    defect_metrics, dark_spot_mask, discolor_mask = extract_defect_details(
        normalized_bgr, mask, crop_type=crop_type
    )
    low_coverage, is_mismatch, sanity_warning = check_crop_sanity(
        color_metrics=color_metrics,
        size_metrics=size_metrics,
        segmentation_mode=seg_mode,
        is_uniform_frame=is_uniform,
        crop_type=crop_type,
    )
    annotated_bgr = render_annotated_preview(
        base_bgr=analysis_bgr,
        mask=mask,
        contours=contours,
        dark_spot_mask=dark_spot_mask,
        discolor_mask=discolor_mask,
        segmentation_mode=seg_mode,
        is_uniform_frame=is_uniform,
        coin_circle=coin_circle,
    )
    model_input = prepare_model_input(normalized_bgr, image_size=IMAGE_SIZE)

    return PreprocessingResult(
        original_bgr=analysis_bgr,
        normalized_bgr=normalized_bgr,
        annotated_bgr=annotated_bgr,
        model_input=model_input,
        foreground_mask=mask,
        segmentation_mode=seg_mode,
        color_metrics=color_metrics,
        size_metrics=size_metrics,
        defect_metrics=defect_metrics,
        blur_variance=blur_var,
        is_blurry=is_blurry,
        is_overexposed=is_overexposed,
        is_underexposed=is_underexposed,
        is_uniform_frame=is_uniform,
        low_foreground_coverage=low_coverage,
        is_crop_mismatch=is_mismatch,
        sanity_warning=sanity_warning,
        coin_circle=coin_circle,
        original_shape=orig_shape,
    )
