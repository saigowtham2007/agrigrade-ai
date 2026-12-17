"""Realistic synthetic produce dataset generator and PyTorch Dataset with procurement-center augmentations."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from ml_pipeline.config import (
    CLASS_NAMES,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SUPPORTED_CROPS,
    SYNTHETIC_DATA_DIR,
)
from ml_pipeline.preprocessing import normalize_lighting


def _make_background(size: int, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    """Create varied procurement-center backgrounds (paper, kraft, slate, wood, jute, concrete)."""
    style = rng.choice(["paper", "kraft", "slate", "wood", "jute", "concrete"])
    if style == "paper":
        base = np.array([232, 234, 236], dtype=np.float32) + np_rng.uniform(-12, 12, 3)
    elif style == "kraft":
        base = np.array([122, 160, 194], dtype=np.float32) + np_rng.uniform(-14, 14, 3)
    elif style == "slate":
        base = np.array([56, 58, 63], dtype=np.float32) + np_rng.uniform(-10, 10, 3)
    elif style == "wood":
        base = np.array([88, 122, 156], dtype=np.float32) + np_rng.uniform(-14, 14, 3)
    elif style == "jute":
        base = np.array([104, 146, 178], dtype=np.float32) + np_rng.uniform(-12, 12, 3)
    else:  # concrete
        v = rng.uniform(118, 168)
        base = np.array([v, v + rng.uniform(-4, 4), v + rng.uniform(-4, 4)], dtype=np.float32)

    img = np.tile(base, (size, size, 1))
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    grad = (xx * rng.uniform(-22, 22)) + (yy * rng.uniform(-22, 22))
    img += grad[:, :, np.newaxis]

    if style == "jute":
        weave = (np.sin(xx * 95.0) * np.cos(yy * 95.0)) * 10.0
        img += weave[:, :, np.newaxis]
    elif style == "wood":
        grain = np.sin(yy * 42.0 + np.sin(xx * 6.0) * 1.5) * 9.0
        img += grain[:, :, np.newaxis]

    noise_std = 7.5 if style == "concrete" else 4.5
    img += np_rng.normal(0.0, noise_std, (size, size, 1)).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def _draw_single_onion_bulb(
    canvas: np.ndarray,
    cx: int,
    cy: int,
    rx: int,
    ry: int,
    angle: float,
    grade: str,
    is_red: bool,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> np.ndarray:
    h, w = canvas.shape[:2]
    if is_red:
        base_bgr = {
            "Grade_A": np.array([76, 40, 142], dtype=np.float32),
            "Grade_B": np.array([82, 54, 134], dtype=np.float32),
            "Grade_C": np.array([86, 74, 118], dtype=np.float32),
            "Reject": np.array([62, 68, 86], dtype=np.float32),
        }[grade]
    else:
        base_bgr = {
            "Grade_A": np.array([56, 146, 202], dtype=np.float32),
            "Grade_B": np.array([66, 142, 184], dtype=np.float32),
            "Grade_C": np.array([80, 134, 160], dtype=np.float32),
            "Reject": np.array([66, 94, 106], dtype=np.float32),
        }[grade]
    base_bgr = np.clip(base_bgr + np_rng.uniform(-8, 8, 3), 18, 240)

    # Ambient drop shadow
    shadow_mask = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(shadow_mask, (cx + 7, cy + 9), (rx + 4, ry + 4), angle, 0, 360, 1.0, -1)
    shadow_mask = cv2.GaussianBlur(shadow_mask, (21, 21), 0)
    canvas = np.clip(
        canvas.astype(np.float32) * (1.0 - 0.30 * shadow_mask[:, :, None]), 0, 255
    ).astype(np.uint8)

    bulb_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(bulb_mask, (cx, cy), (rx, ry), angle, 0, 360, 255, -1)

    # Dry neck tip & basal root tuft
    rad_ang = math.radians(angle)
    tip_x = int(cx + math.sin(rad_ang) * (ry * 0.92))
    tip_y = int(cy - math.cos(rad_ang) * (ry * 0.92))
    cv2.ellipse(bulb_mask, (tip_x, tip_y), (max(4, rx // 5), max(6, ry // 4)), angle, 0, 360, 255, -1)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = (xx - cx) / max(1.0, float(rx))
    dy = (yy - cy) / max(1.0, float(ry))
    radial = np.clip(1.0 - 0.42 * (dx * dx + dy * dy), 0.36, 1.15)
    highlight = np.exp(-(((dx + 0.32) ** 2 + (dy + 0.30) ** 2) / 0.26)) * 28.0
    vein = np.sin(dx * rng.uniform(14.0, 24.0) + dy * 2.5) * 7.5

    onion_layer = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(3):
        onion_layer[:, :, c] = base_bgr[c] * radial + highlight + vein
    onion_layer += np_rng.normal(0.0, 4.2, (h, w, 3)).astype(np.float32)

    # Dry papery neck tint
    neck_dist = ((xx - tip_x) ** 2 + (yy - tip_y) ** 2)
    neck_mask = neck_dist < (max(6, rx // 4) ** 2)
    onion_layer[neck_mask] = onion_layer[neck_mask] * 0.78 + np.array([28.0, 42.0, 56.0])

    fg_points = np.argwhere(bulb_mask > 0)
    if len(fg_points) > 0:
        if grade == "Grade_B":
            for _ in range(rng.randint(2, 4)):
                pt = fg_points[rng.randint(0, len(fg_points) - 1)]
                cv2.circle(
                    onion_layer,
                    (int(pt[1]), int(pt[0])),
                    rng.randint(3, 6),
                    (float(base_bgr[0] * 0.56), float(base_bgr[1] * 0.56), float(base_bgr[2] * 0.62)),
                    -1,
                )
            # Minor sun-scald / peeled outer skin patch
            pt = fg_points[rng.randint(0, len(fg_points) - 1)]
            cv2.ellipse(
                onion_layer,
                (int(pt[1]), int(pt[0])),
                (rng.randint(6, 11), rng.randint(4, 8)),
                rng.uniform(0, 180),
                0,
                360,
                (float(min(235, base_bgr[0] + 42)), float(min(235, base_bgr[1] + 52)), float(min(235, base_bgr[2] + 35))),
                -1,
            )
        elif grade == "Grade_C":
            for _ in range(rng.randint(6, 10)):
                pt = fg_points[rng.randint(0, len(fg_points) - 1)]
                cv2.circle(
                    onion_layer,
                    (int(pt[1]), int(pt[0])),
                    rng.randint(4, 9),
                    (40.0, 54.0, 66.0),
                    -1,
                )
            for _ in range(rng.randint(2, 3)):
                pt = fg_points[rng.randint(0, len(fg_points) - 1)]
                cv2.ellipse(
                    onion_layer,
                    (int(pt[1]), int(pt[0])),
                    (rng.randint(9, 15), rng.randint(5, 11)),
                    rng.uniform(0, 180),
                    0,
                    360,
                    (82.0, 124.0, 105.0),
                    -1,
                )
        elif grade == "Reject":
            # Sooty black mold clusters, soft wet rot, and green sprouting shoot
            for _ in range(rng.randint(10, 18)):
                pt = fg_points[rng.randint(0, len(fg_points) - 1)]
                cv2.circle(
                    onion_layer,
                    (int(pt[1]), int(pt[0])),
                    rng.randint(5, 13),
                    (18.0, 20.0, 24.0),
                    -1,
                )
            for _ in range(rng.randint(2, 4)):
                pt = fg_points[rng.randint(0, len(fg_points) - 1)]
                cv2.ellipse(
                    onion_layer,
                    (int(pt[1]), int(pt[0])),
                    (rng.randint(9, 17), rng.randint(7, 13)),
                    rng.uniform(0, 180),
                    0,
                    360,
                    (70.0, 118.0, 74.0),
                    -1,
                )
            if rng.random() < 0.65:
                cv2.ellipse(
                    onion_layer,
                    (tip_x, max(4, tip_y - 6)),
                    (max(4, rx // 7), max(8, ry // 3)),
                    angle,
                    0,
                    360,
                    (52.0, 148.0, 68.0),
                    -1,
                )

    onion_u8 = np.clip(onion_layer, 0, 255).astype(np.uint8)
    alpha = cv2.GaussianBlur(bulb_mask.astype(np.float32) / 255.0, (5, 5), 0)[:, :, None]
    blended = onion_u8.astype(np.float32) * alpha + canvas.astype(np.float32) * (1.0 - alpha)
    return np.clip(blended, 0, 255).astype(np.uint8)


def _draw_onion(
    canvas: np.ndarray,
    grade: str,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> np.ndarray:
    h, w = canvas.shape[:2]
    is_red = rng.random() < 0.74
    is_clustered = rng.random() < 0.28

    size_ranges = {
        "Grade_A": (66, 82),
        "Grade_B": (53, 66),
        "Grade_C": (40, 52),
        "Reject": (30, 44),
    }
    r_min, r_max = size_ranges[grade]

    if not is_clustered:
        cx = w // 2 + rng.randint(-14, 14)
        cy = h // 2 + rng.randint(-14, 14)
        rx = rng.randint(r_min, r_max)
        ry = int(rx * rng.uniform(0.88 if grade in ("Grade_A", "Grade_B") else 0.72, 1.08))
        return _draw_single_onion_bulb(
            canvas, cx, cy, rx, ry, rng.uniform(-22, 22), grade, is_red, rng, np_rng
        )

    # Clustered / overlapping 2-3 bulbs on tray
    num_bulbs = rng.choice([2, 3])
    offsets = [(-28, -14), (28, 16), (-10, 28)] if num_bulbs == 3 else [(-26, -10), (26, 12)]
    out = canvas
    for ox, oy in offsets:
        rx = max(24, int(rng.randint(r_min, r_max) * 0.68))
        ry = int(rx * rng.uniform(0.82, 1.06))
        out = _draw_single_onion_bulb(
            out,
            w // 2 + ox + rng.randint(-6, 6),
            h // 2 + oy + rng.randint(-6, 6),
            rx,
            ry,
            rng.uniform(-35, 35),
            grade,
            is_red,
            rng,
            np_rng,
        )
    return out


def _draw_grains(
    canvas: np.ndarray,
    crop_type: str,
    grade: str,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> np.ndarray:
    h, w = canvas.shape[:2]
    pile_mask = np.zeros((h, w), dtype=np.uint8)
    dense_bed = rng.random() < 0.30
    pile_rx = {"Grade_A": 88, "Grade_B": 78, "Grade_C": 68, "Reject": 60}[grade]
    if dense_bed:
        pile_rx = 112
    pile_ry = int(pile_rx * rng.uniform(0.86, 1.0))

    grain_counts = {"Grade_A": 105, "Grade_B": 90, "Grade_C": 76, "Reject": 68}
    count = grain_counts[grade] + (45 if dense_bed else 0)

    if crop_type == "wheat":
        healthy_bgr = np.array([70, 152, 208], dtype=np.float32)
        kernel_rx, kernel_ry = (10, 5) if grade in ("Grade_A", "Grade_B") else (8, 4)
    else:  # rice
        healthy_bgr = np.array([224, 232, 238], dtype=np.float32)
        kernel_rx, kernel_ry = (11, 4) if grade in ("Grade_A", "Grade_B") else (8, 3)

    defect_prob = {"Grade_A": 0.02, "Grade_B": 0.14, "Grade_C": 0.36, "Reject": 0.66}[grade]
    out = canvas.copy().astype(np.float32)

    for _ in range(count):
        theta = rng.uniform(0, 2.0 * math.pi)
        rad = math.sqrt(rng.random())
        gx = int(w // 2 + rad * pile_rx * math.cos(theta))
        gy = int(h // 2 + rad * pile_ry * math.sin(theta))
        ang = rng.uniform(0, 180)
        is_defective = rng.random() < defect_prob

        if is_defective:
            if grade == "Reject":
                color = (
                    float(rng.uniform(22, 58)),
                    float(rng.uniform(28, 72)),
                    float(rng.uniform(35, 78)),
                )
            else:
                color = (
                    float(healthy_bgr[0] * rng.uniform(0.45, 0.72)),
                    float(healthy_bgr[1] * rng.uniform(0.50, 0.78)),
                    float(healthy_bgr[2] * rng.uniform(0.55, 0.80)),
                )
            # Broken / shriveled kernels in Grade C and Reject
            rx_k = max(3, kernel_rx - rng.randint(2, 4))
            ry_k = max(2, kernel_ry - rng.randint(0, 2))
        else:
            jitter = np_rng.uniform(-12, 12, 3)
            c_arr = np.clip(healthy_bgr + jitter, 20, 248)
            color = (float(c_arr[0]), float(c_arr[1]), float(c_arr[2]))
            rx_k = kernel_rx + rng.randint(-1, 2)
            ry_k = kernel_ry + rng.randint(-1, 1)

        cv2.ellipse(out, (gx + 2, gy + 2), (rx_k, ry_k), ang, 0, 360, (30.0, 30.0, 30.0), -1)
        cv2.ellipse(out, (gx, gy), (rx_k, ry_k), ang, 0, 360, color, -1)
        # Subtle longitudinal kernel crease
        dx_c = int(round(math.cos(math.radians(ang)) * (rx_k * 0.6)))
        dy_c = int(round(math.sin(math.radians(ang)) * (rx_k * 0.6)))
        crease_col = (color[0] * 0.75, color[1] * 0.75, color[2] * 0.75)
        cv2.line(out, (gx - dx_c, gy - dy_c), (gx + dx_c, gy + dy_c), crease_col, 1)
        cv2.ellipse(pile_mask, (gx, gy), (rx_k, ry_k), ang, 0, 360, 255, -1)

    # Chaff / straw impurities & dark smut clusters
    if grade in ("Grade_C", "Reject"):
        spots = 8 if grade == "Grade_C" else 20
        fg_pts = np.argwhere(pile_mask > 0)
        if len(fg_pts) > 0:
            for _ in range(spots):
                pt = fg_pts[rng.randint(0, len(fg_pts) - 1)]
                cv2.circle(out, (int(pt[1]), int(pt[0])), rng.randint(3, 7), (24.0, 26.0, 28.0), -1)
            chaff_count = 4 if grade == "Grade_C" else 10
            for _ in range(chaff_count):
                pt = fg_pts[rng.randint(0, len(fg_pts) - 1)]
                px, py = int(pt[1]), int(pt[0])
                cv2.line(
                    out,
                    (px - rng.randint(4, 10), py - rng.randint(-4, 4)),
                    (px + rng.randint(4, 10), py + rng.randint(-4, 4)),
                    (54.0, 96.0, 128.0),
                    2,
                )

    out += np_rng.normal(0.0, 3.8, (h, w, 3)).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def generate_synthetic_sample(
    crop_type: str,
    grade: str,
    seed: int,
    image_size: int = 256,
) -> np.ndarray:
    """Generate a single synthetic BGR produce image for a crop and grade."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    canvas = _make_background(image_size, rng, np_rng)
    if crop_type == "onion":
        return _draw_onion(canvas, grade, rng, np_rng)
    return _draw_grains(canvas, crop_type, grade, rng, np_rng)


def generate_synthetic_dataset(
    output_dir: Path | str = SYNTHETIC_DATA_DIR,
    samples_per_class_per_split: dict[str, int] | None = None,
    seed: int = 42,
    overwrite: bool = False,
) -> Path:
    """Generate train/val/test synthetic produce images across onion, wheat, and rice."""
    root = Path(output_dir)
    if samples_per_class_per_split is None:
        samples_per_class_per_split = {"train": 60, "val": 18, "test": 18}

    manifest_path = root / "manifest.json"
    if manifest_path.exists() and not overwrite:
        return root

    rng = random.Random(seed)
    manifest: dict[str, dict[str, int]] = {}
    sample_counter = 0

    for split, per_class_count in samples_per_class_per_split.items():
        manifest[split] = {}
        for grade in CLASS_NAMES:
            class_dir = root / split / grade
            class_dir.mkdir(parents=True, exist_ok=True)
            for existing in class_dir.glob("*.png"):
                existing.unlink()
            for idx in range(per_class_count):
                crop = SUPPORTED_CROPS[idx % len(SUPPORTED_CROPS)]
                img_seed = seed * 10000 + sample_counter
                sample_counter += 1
                bgr = generate_synthetic_sample(crop, grade, seed=img_seed, image_size=256)
                if rng.random() < 0.25:
                    bgr = cv2.GaussianBlur(bgr, (3, 3), 0.7)
                file_path = class_dir / f"{crop}_{grade}_{idx:03d}.png"
                cv2.imwrite(str(file_path), bgr)
            manifest[split][grade] = per_class_count

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return root


def build_train_transform(image_size: int = IMAGE_SIZE) -> Callable[[Image.Image], Image.Image]:
    """Strong procurement-center augmentations: rotation, lighting jitter, slight blur."""
    return transforms.Compose(
        [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=180),
            transforms.ColorJitter(brightness=0.25, contrast=0.22, saturation=0.20, hue=0.03),
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=5, sigma=(0.15, 1.4))], p=0.30
            ),
            transforms.RandomResizedCrop(
                size=(image_size, image_size), scale=(0.84, 1.0), ratio=(0.92, 1.08)
            ),
        ]
    )


class ProduceGradeDataset(Dataset):
    """PyTorch Dataset that applies augmentation then OpenCV lighting normalization."""

    def __init__(
        self,
        split_dir: Path | str,
        is_train: bool = True,
        image_size: int = IMAGE_SIZE,
    ) -> None:
        self.split_dir = Path(split_dir)
        self.is_train = is_train
        self.image_size = image_size
        self.train_aug = build_train_transform(image_size) if is_train else None
        self.samples: list[tuple[Path, int, str]] = []

        for class_idx, class_name in enumerate(CLASS_NAMES):
            class_folder = self.split_dir / class_name
            if not class_folder.exists():
                continue
            for img_path in sorted(class_folder.iterdir()):
                if img_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                    crop_name = img_path.stem.split("_")[0].lower()
                    self.samples.append((img_path, class_idx, crop_name))

        if not self.samples:
            raise ValueError(f"No images found under dataset split directory: {self.split_dir}")

        self.mean = np.array(IMAGENET_MEAN, dtype=np.float32)
        self.std = np.array(IMAGENET_STD, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        img_path, label, _ = self.samples[index]
        with Image.open(img_path) as pil_img:
            rgb_pil = pil_img.convert("RGB")

        if self.train_aug is not None:
            rgb_pil = self.train_aug(rgb_pil)
        else:
            rgb_pil = rgb_pil.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)

        rgb_arr = np.asarray(rgb_pil, dtype=np.uint8)
        bgr_arr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
        norm_bgr = normalize_lighting(bgr_arr)
        norm_rgb = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm_rgb = (norm_rgb - self.mean) / self.std
        tensor = torch.from_numpy(np.transpose(norm_rgb, (2, 0, 1)).copy()).float()
        return tensor, label
