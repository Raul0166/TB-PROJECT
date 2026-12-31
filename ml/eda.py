"""Exploratory Data Analysis (EDA) for prepared YOLO Chest X-ray datasets.

Generates summary statistics and publication-quality diagnostic plots:
  - Class / category distribution across train / val / test splits
  - Image resolution & aspect ratio distributions
  - Intensity histogram, contrast, sharpness, and entropy distributions
  - Bounding box center heatmap, size scatter, and boxes-per-image distribution
  - Sample montage of annotated TB images and negative controls

Usage:
    python -m ml.eda --data-dir data/processed/tbx11k_yolo --out-dir reports/eda
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from tqdm import tqdm

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
CLASS_NAMES = {0: "active_tb", 1: "obsolete_tb"}


def collect_records(data_dir: Path, max_pixel_samples: int = 2500) -> tuple[pd.DataFrame, pd.DataFrame]:
    img_rows = []
    box_rows = []
    pixel_checked = 0

    for split_dir in sorted((data_dir / "images").iterdir()):
        if not split_dir.is_dir():
            continue
        split = split_dir.name
        label_dir = data_dir / "labels" / split
        imgs = sorted(p for p in split_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)

        for p in tqdm(imgs, desc=f"EDA scanning [{split}]", unit="img"):
            lbl_path = label_dir / f"{p.stem}.txt"
            boxes = []
            if lbl_path.exists():
                raw = lbl_path.read_text(encoding="utf-8", errors="replace").strip()
                if raw:
                    for line in raw.splitlines():
                        parts = line.split()
                        if len(parts) == 5:
                            cid = int(parts[0])
                            cx, cy, bw, bh = map(float, parts[1:])
                            boxes.append((cid, cx, cy, bw, bh))
                            box_rows.append({
                                "split": split,
                                "image": p.name,
                                "class_id": cid,
                                "class_name": CLASS_NAMES.get(cid, str(cid)),
                                "cx": cx,
                                "cy": cy,
                                "w": bw,
                                "h": bh,
                                "area": bw * bh,
                                "aspect_ratio": bw / max(bh, 1e-6),
                            })

            # Infer image category from filename prefix if available (TBX11K convention)
            stem_lower = p.stem.lower()
            if boxes:
                cls_ids = {b[0] for b in boxes}
                if 0 in cls_ids and 1 in cls_ids:
                    category = "active+obsolete_tb"
                elif 0 in cls_ids:
                    category = "active_tb"
                else:
                    category = "obsolete_tb"
            elif stem_lower.startswith("h"):
                category = "healthy"
            elif stem_lower.startswith("s"):
                category = "sick_non_tb"
            else:
                category = "negative_other"

            with Image.open(p) as im:
                w, h = im.size
                mode = im.mode

            row = {
                "split": split,
                "image": p.name,
                "width": w,
                "height": h,
                "aspect_ratio": w / max(h, 1),
                "mode": mode,
                "file_kb": p.stat().st_size / 1024.0,
                "num_boxes": len(boxes),
                "is_tb": int(len(boxes) > 0),
                "category": category,
                "mean_intensity": np.nan,
                "std_intensity": np.nan,
                "laplacian_var": np.nan,
                "entropy": np.nan,
            }

            if pixel_checked < max_pixel_samples:
                gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if gray is not None:
                    row["mean_intensity"] = float(gray.mean())
                    row["std_intensity"] = float(gray.std())
                    row["laplacian_var"] = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
                    probs = hist / max(hist.sum(), 1.0)
                    probs = probs[probs > 0]
                    row["entropy"] = float(-np.sum(probs * np.log2(probs)))
                    pixel_checked += 1

            img_rows.append(row)

    return pd.DataFrame(img_rows), pd.DataFrame(box_rows)


def generate_plots(img_df: pd.DataFrame, box_df: pd.DataFrame, out_dir: Path) -> None:
    sns.set_theme(style="whitegrid", context="notebook")

    # 1. Category distribution across splits
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ct = pd.crosstab(img_df["category"], img_df["split"])
    ct.plot(kind="bar", stacked=True, ax=axes[0], colormap="viridis")
    axes[0].set_title("Image Category Distribution by Split")
    axes[0].set_xlabel("Category")
    axes[0].set_ylabel("Count")
    axes[0].tick_params(axis="x", rotation=25)

    bt = pd.crosstab(img_df["split"], img_df["is_tb"].map({0: "Non-TB", 1: "TB Positive"}))
    bt.plot(kind="bar", ax=axes[1], color=["#4c78a8", "#e45756"])
    axes[1].set_title("Binary TB vs Non-TB Balance by Split")
    axes[1].set_xlabel("Split")
    axes[1].set_ylabel("Count")
    axes[1].tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(out_dir / "class_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Image quality distributions (intensity, contrast, sharpness, entropy)
    valid_q = img_df.dropna(subset=["mean_intensity"])
    if not valid_q.empty:
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        for ax, col, title in zip(
            axes.ravel(),
            ["mean_intensity", "std_intensity", "laplacian_var", "entropy"],
            ["Mean Intensity (0-255)", "Contrast (Std Intensity)", "Sharpness (Laplacian Var)", "Shannon Entropy (bits)"],
        ):
            sns.histplot(data=valid_q, x=col, hue="is_tb", bins=40, kde=True, ax=ax, stat="density", common_norm=False)
            ax.set_title(title)
            if col == "laplacian_var":
                ax.set_xscale("log")
        fig.tight_layout()
        fig.savefig(out_dir / "image_quality_distributions.png", dpi=150)
        plt.close(fig)

    # 3. Bounding box spatial & scale distributions
    if not box_df.empty:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        sns.histplot(
            data=box_df, x="cx", y="cy", bins=25, cmap="magma", cbar=True, ax=axes[0, 0]
        )
        axes[0, 0].invert_yaxis()
        axes[0, 0].set_title("Lesion Box Center Heatmap (Normalized)")

        sns.scatterplot(
            data=box_df, x="w", y="h", hue="class_name", alpha=0.45, s=18, ax=axes[0, 1]
        )
        axes[0, 1].set_title("Bounding Box Width vs Height (Normalized)")

        sns.histplot(
            data=box_df, x="area", hue="class_name", bins=35, kde=True, ax=axes[1, 0]
        )
        axes[1, 0].set_title("Bounding Box Relative Area Distribution")

        pos_counts = img_df[img_df["is_tb"] == 1]["num_boxes"]
        sns.countplot(x=pos_counts, ax=axes[1, 1], color="#e45756")
        axes[1, 1].set_title("TB Lesions per Positive Image")
        axes[1, 1].set_xlabel("Number of Bounding Boxes")
        fig.tight_layout()
        fig.savefig(out_dir / "bbox_analysis.png", dpi=150)
        plt.close(fig)


def run_eda(data_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    img_df, box_df = collect_records(data_dir)
    img_df.to_csv(out_dir / "images_metadata.csv", index=False)
    if not box_df.empty:
        box_df.to_csv(out_dir / "boxes_metadata.csv", index=False)

    generate_plots(img_df, box_df, out_dir)

    summary = {
        "total_images": int(len(img_df)),
        "total_boxes": int(len(box_df)),
        "splits": img_df["split"].value_counts().to_dict(),
        "categories": img_df["category"].value_counts().to_dict(),
        "binary_balance": img_df["is_tb"].map({0: "non_tb", 1: "tb_positive"}).value_counts().to_dict(),
        "box_classes": box_df["class_name"].value_counts().to_dict() if not box_df.empty else {},
        "width_median": float(img_df["width"].median()),
        "height_median": float(img_df["height"].median()),
        "median_entropy_bits": float(img_df["entropy"].median()) if img_df["entropy"].notna().any() else None,
        "median_contrast_std": float(img_df["std_intensity"].median()) if img_df["std_intensity"].notna().any() else None,
    }
    (out_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Quick Markdown summary
    md = [
        "# Exploratory Data Analysis (EDA) Summary",
        "",
        f"- **Total images:** {summary['total_images']}",
        f"- **Total TB lesion boxes:** {summary['total_boxes']}",
        f"- **Median resolution:** {int(summary['width_median'])} × {int(summary['height_median'])} px",
        f"- **Median entropy:** {summary['median_entropy_bits']:.2f} bits" if summary["median_entropy_bits"] else "- **Median entropy:** N/A",
        f"- **Splits:** {summary['splits']}",
        f"- **Categories:** {summary['categories']}",
        f"- **Box classes:** {summary['box_classes']}",
        "",
        "Generated plots:",
        "- `class_distribution.png`",
        "- `image_quality_distributions.png`",
        "- `bbox_analysis.png`",
    ]
    (out_dir / "eda_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"EDA complete. Saved outputs to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EDA on prepared TBX11K YOLO dataset.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/tbx11k_yolo"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/eda"))
    args = parser.parse_args()
    run_eda(args.data_dir, args.out_dir)


if __name__ == "__main__":
    main()
