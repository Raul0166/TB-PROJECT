"""Out-of-distribution / domain validation gate for Chest X-ray uploads.

Prevents obviously non-CXR images (e.g., photos of ambulances, screenshots,
colored infographics, tiny thumbnails, blank/corrupted files) from receiving
misleading TB screening predictions.

Note: This is a lightweight, fast, interpretable heuristic gate. In production
clinical systems it should be complemented by a dedicated trained CXR vs
non-CXR binary classifier or embedding-distance detector.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


@dataclass
class ValidationResult:
    is_valid: bool
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)

    @property
    def message(self) -> str:
        if self.is_valid:
            return "Image passed chest X-ray quality & domain validation."
        return "Image rejected: " + "; ".join(self.reasons)


def compute_image_quality_metrics(image_path: Union[str, Path]) -> dict[str, float]:
    """Compute core image-mining quality metrics for a single image."""
    path = Path(image_path)
    with Image.open(path) as pil_img:
        rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)

    height, width = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Colorfulness / saturation (real CXRs are near-grayscale)
    mean_sat = float(np.mean(hsv[:, :, 1])) / 255.0
    p95_sat = float(np.percentile(hsv[:, :, 1], 95)) / 255.0
    chroma_diff = np.max(rgb.astype(np.int16), axis=2) - np.min(rgb.astype(np.int16), axis=2)
    high_chroma_frac = float(np.mean(chroma_diff > 25))

    # Brightness & contrast
    mean_intensity = float(np.mean(gray))
    std_intensity = float(np.std(gray))

    # Sharpness via variance of Laplacian
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Shannon entropy (bits)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    probs = hist / max(hist.sum(), 1.0)
    probs = probs[probs > 0]
    entropy = float(-np.sum(probs * np.log2(probs)))

    # Aspect ratio
    aspect_ratio = float(width / max(height, 1))

    # Edge density (text banners & complex photos often have extreme edge density)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = float(np.mean(edges > 0))

    return {
        "width": float(width),
        "height": float(height),
        "aspect_ratio": aspect_ratio,
        "mean_saturation": mean_sat,
        "p95_saturation": p95_sat,
        "high_chroma_fraction": high_chroma_frac,
        "mean_intensity": mean_intensity,
        "std_intensity": std_intensity,
        "laplacian_var": laplacian_var,
        "entropy": entropy,
        "edge_density": edge_density,
    }


def validate_cxr_image(
    image_path: Union[str, Path],
    min_dim: int = 256,
    max_mean_saturation: float = 0.08,
    max_high_chroma_fraction: float = 0.05,
    min_std_intensity: float = 20.0,
    min_entropy: float = 4.5,
    min_laplacian_var: float = 15.0,
    min_aspect_ratio: float = 0.5,
    max_aspect_ratio: float = 1.8,
) -> ValidationResult:
    """Validate that an uploaded file is a readable, plausible chest X-ray."""
    path = Path(image_path)
    if not path.exists():
        return ValidationResult(False, ["File does not exist."])

    try:
        with Image.open(path) as im:
            im.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return ValidationResult(False, [f"Unreadable or corrupted image file ({exc})."])

    try:
        metrics = compute_image_quality_metrics(path)
    except Exception as exc:
        return ValidationResult(False, [f"Failed to analyze image ({exc})."])

    reasons: list[str] = []

    if metrics["width"] < min_dim or metrics["height"] < min_dim:
        reasons.append(
            f"Resolution too low ({int(metrics['width'])}x{int(metrics['height'])} px; "
            f"minimum {min_dim}x{min_dim} px required)"
        )

    if not (min_aspect_ratio <= metrics["aspect_ratio"] <= max_aspect_ratio):
        reasons.append(
            f"Unusual aspect ratio ({metrics['aspect_ratio']:.2f}; expected "
            f"{min_aspect_ratio:.1f}-{max_aspect_ratio:.1f} for a chest radiograph)"
        )

    if metrics["mean_saturation"] > max_mean_saturation or metrics["high_chroma_fraction"] > max_high_chroma_fraction:
        reasons.append(
            "Image appears to be colored rather than a grayscale chest X-ray "
            f"(mean saturation={metrics['mean_saturation']:.2f}, "
            f"colored pixels={metrics['high_chroma_fraction']*100:.1f}%)"
        )

    if metrics["std_intensity"] < min_std_intensity or metrics["entropy"] < min_entropy:
        reasons.append(
            "Image has insufficient contrast or information content "
            f"(contrast std={metrics['std_intensity']:.1f}, entropy={metrics['entropy']:.2f} bits)"
        )

    if metrics["laplacian_var"] < min_laplacian_var:
        reasons.append(
            f"Image appears excessively blurry (sharpness score={metrics['laplacian_var']:.1f})"
        )

    return ValidationResult(is_valid=len(reasons) == 0, reasons=reasons, metrics=metrics)
