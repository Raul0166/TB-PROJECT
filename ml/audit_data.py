"""Automated 6-Dimension Data Quality Audit for Chest X-Ray Datasets.

Evaluates a dataset (YOLO layout or raw TBX11K layout) across the six core
data-mining quality dimensions:
  1. Completeness  - missing images/labels, class coverage, sample counts
  2. Accuracy      - corrupt files, invalid boxes, out-of-range coordinates
  3. Consistency   - modes, resolutions, aspect ratios, grayscale compliance
  4. Uniqueness    - exact MD5 duplicates & perceptual hash near-duplicates
  5. Integrity     - cross-split leakage (filename, MD5, pHash)
  6. Relevance     - blur, contrast, entropy, color/overlay contamination

Usage:
    python -m ml.audit_data --data-dir data/processed/tbx11k_yolo --report-dir reports
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
from PIL import Image
from tqdm import tqdm

from ml.ood_check import compute_image_quality_metrics

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _discover_splits(data_dir: Path) -> dict[str, tuple[list[Path], Path | None]]:
    """Support either YOLO split dirs (images/train...) or flat image folders."""
    images_root = data_dir / "images"
    labels_root = data_dir / "labels"
    splits: dict[str, tuple[list[Path], Path | None]] = {}

    if images_root.is_dir():
        split_dirs = sorted(p for p in images_root.iterdir() if p.is_dir())
        if split_dirs:
            for sdir in split_dirs:
                imgs = sorted(p for p in sdir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
                ldir = labels_root / sdir.name if (labels_root / sdir.name).is_dir() else None
                splits[sdir.name] = (imgs, ldir)
            return splits

    # Fallback: recursively collect all images into a single "all" split
    all_imgs = sorted(p for p in data_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    splits["all"] = (all_imgs, None)
    return splits


def _audit_yolo_label(label_path: Path, valid_classes: set[int] | None) -> dict[str, Any]:
    """Validate a single YOLO detection label file."""
    result = {
        "empty": False,
        "box_count": 0,
        "classes": Counter(),
        "bad_lines": [],
        "degenerate_boxes": 0,
        "full_image_boxes": 0,
        "areas": [],
    }
    text = label_path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        result["empty"] = True
        return result

    for idx, line in enumerate(text.splitlines()):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            result["bad_lines"].append((idx + 1, "wrong_column_count"))
            continue
        try:
            cls_id = int(parts[0])
            cx, cy, w, h = map(float, parts[1:])
        except ValueError:
            result["bad_lines"].append((idx + 1, "non_numeric"))
            continue

        if valid_classes is not None and cls_id not in valid_classes:
            result["bad_lines"].append((idx + 1, f"invalid_class_{cls_id}"))
            continue
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            result["bad_lines"].append((idx + 1, "out_of_bounds"))
            continue

        area = w * h
        if area < 1e-4:
            result["degenerate_boxes"] += 1
        if area > 0.85:
            result["full_image_boxes"] += 1

        result["classes"][cls_id] += 1
        result["box_count"] += 1
        result["areas"].append(area)

    return result


def audit_dataset(
    data_dir: Path,
    valid_classes: set[int] | None = None,
    phash_max_records: int = 12000,
) -> dict[str, Any]:
    """Run all 6 data quality dimension checks and return a structured report."""
    splits = _discover_splits(data_dir)
    report: dict[str, Any] = {
        "data_dir": str(data_dir),
        "splits": {},
        "dimensions": {},
        "issues_summary": [],
    }

    md5_map: dict[str, list[tuple[str, str]]] = defaultdict(list)
    phash_map: dict[str, list[tuple[str, str]]] = defaultdict(list)
    name_map: dict[str, list[str]] = defaultdict(list)

    total_images = 0
    total_corrupt = 0
    total_missing_labels = 0
    total_bad_label_files = 0
    total_colored_flagged = 0
    total_low_res_flagged = 0
    total_blurry_flagged = 0
    total_low_contrast_flagged = 0
    total_boxes = 0
    global_class_counts: Counter[str] = Counter()
    all_widths, all_heights, all_entropies = [], [], []
    all_modes: Counter[str] = Counter()
    all_exts: Counter[str] = Counter()

    for split_name, (imgs, label_dir) in splits.items():
        split_corrupt = []
        split_missing_labels = []
        split_empty_labels = 0
        split_bad_labels = []
        split_colored = []
        split_low_res = []
        split_blurry = []
        split_low_contrast = []
        split_boxes = 0
        split_class_counts: Counter[str] = Counter()
        split_widths, split_heights = [], []
        split_degenerate_boxes = 0
        split_full_boxes = 0

        for img_path in tqdm(imgs, desc=f"Auditing [{split_name}]", unit="img"):
            total_images += 1
            all_exts[img_path.suffix.lower()] += 1
            name_map[img_path.name].append(split_name)

            # Integrity + Accuracy: verify readability
            try:
                with Image.open(img_path) as im:
                    all_modes[im.mode] += 1
                    im.load()
                    if total_images <= phash_max_records:
                        ph = str(imagehash.phash(im.convert("L")))
                        phash_map[ph].append((split_name, str(img_path.name)))
            except Exception as exc:
                total_corrupt += 1
                split_corrupt.append((img_path.name, str(exc)))
                continue

            # Uniqueness hash
            md5_map[_md5(img_path)].append((split_name, str(img_path.name)))

            # Relevance & Consistency metrics
            q = compute_image_quality_metrics(img_path)
            w, h = int(q["width"]), int(q["height"])
            split_widths.append(w)
            split_heights.append(h)
            all_widths.append(w)
            all_heights.append(h)
            all_entropies.append(q["entropy"])

            if w < 256 or h < 256:
                total_low_res_flagged += 1
                split_low_res.append(img_path.name)
            if q["mean_saturation"] > 0.08 or q["high_chroma_fraction"] > 0.05:
                total_colored_flagged += 1
                split_colored.append(img_path.name)
            if q["laplacian_var"] < 15.0:
                total_blurry_flagged += 1
                split_blurry.append(img_path.name)
            if q["std_intensity"] < 20.0 or q["entropy"] < 4.5:
                total_low_contrast_flagged += 1
                split_low_contrast.append(img_path.name)

            # Label checks if YOLO label directory exists
            if label_dir is not None:
                lbl_path = label_dir / f"{img_path.stem}.txt"
                if not lbl_path.exists():
                    total_missing_labels += 1
                    split_missing_labels.append(img_path.name)
                else:
                    lres = _audit_yolo_label(lbl_path, valid_classes)
                    if lres["empty"]:
                        split_empty_labels += 1
                    if lres["bad_lines"]:
                        total_bad_label_files += 1
                        split_bad_labels.append((img_path.name, lres["bad_lines"]))
                    split_boxes += lres["box_count"]
                    total_boxes += lres["box_count"]
                    split_degenerate_boxes += lres["degenerate_boxes"]
                    split_full_boxes += lres["full_image_boxes"]
                    for k, v in lres["classes"].items():
                        split_class_counts[str(k)] += v
                        global_class_counts[str(k)] += v

        orphan_labels = []
        if label_dir is not None:
            img_stems = {p.stem for p in imgs}
            orphan_labels = sorted(
                p.name for p in label_dir.glob("*.txt") if p.stem not in img_stems
            )

        report["splits"][split_name] = {
            "image_count": len(imgs),
            "positive_images": len(imgs) - len(split_missing_labels) - split_empty_labels if label_dir else None,
            "negative_empty_label_images": split_empty_labels if label_dir else None,
            "missing_labels": len(split_missing_labels),
            "orphan_labels": len(orphan_labels),
            "corrupt_images": len(split_corrupt),
            "bad_label_files": len(split_bad_labels),
            "total_boxes": split_boxes,
            "class_box_counts": dict(split_class_counts),
            "degenerate_boxes": split_degenerate_boxes,
            "full_image_boxes": split_full_boxes,
            "width_min_med_max": [
                int(np.min(split_widths)), int(np.median(split_widths)), int(np.max(split_widths))
            ] if split_widths else None,
            "height_min_med_max": [
                int(np.min(split_heights)), int(np.median(split_heights)), int(np.max(split_heights))
            ] if split_heights else None,
            "flagged_low_res": len(split_low_res),
            "flagged_colored": len(split_colored),
            "flagged_blurry": len(split_blurry),
            "flagged_low_contrast": len(split_low_contrast),
            "sample_flagged_colored": split_colored[:10],
            "sample_corrupt": split_corrupt[:10],
            "sample_missing_labels": split_missing_labels[:10],
            "sample_bad_labels": split_bad_labels[:10],
        }

    # Uniqueness & Leakage checks
    exact_dup_groups = {h: v for h, v in md5_map.items() if len(v) > 1}
    cross_split_exact_dups = [
        v for v in exact_dup_groups.values() if len({s for s, _ in v}) > 1
    ]
    phash_dup_groups = {h: v for h, v in phash_map.items() if len(v) > 1}
    cross_split_phash_dups = [
        v for v in phash_dup_groups.values() if len({s for s, _ in v}) > 1
    ]
    cross_split_filenames = [name for name, sp in name_map.items() if len(set(sp)) > 1]

    report["dimensions"] = {
        "completeness": {
            "total_images": total_images,
            "total_boxes": total_boxes,
            "global_class_box_counts": dict(global_class_counts),
            "total_missing_labels": total_missing_labels,
            "splits_present": list(splits.keys()),
        },
        "accuracy_validity": {
            "corrupt_images": total_corrupt,
            "bad_label_files": total_bad_label_files,
        },
        "consistency": {
            "image_extensions": dict(all_exts),
            "image_modes": dict(all_modes),
            "width_min_med_max": [
                int(np.min(all_widths)), int(np.median(all_widths)), int(np.max(all_widths))
            ] if all_widths else None,
            "height_min_med_max": [
                int(np.min(all_heights)), int(np.median(all_heights)), int(np.max(all_heights))
            ] if all_heights else None,
        },
        "uniqueness": {
            "exact_md5_duplicate_groups": len(exact_dup_groups),
            "exact_md5_extra_files": sum(len(v) - 1 for v in exact_dup_groups.values()),
            "phash_exact_collision_groups": len(phash_dup_groups),
        },
        "integrity_leakage": {
            "cross_split_exact_md5_leaks": len(cross_split_exact_dups),
            "cross_split_phash_leaks": len(cross_split_phash_dups),
            "cross_split_filename_overlaps": len(cross_split_filenames),
            "sample_exact_leaks": cross_split_exact_dups[:5],
        },
        "relevance_quality": {
            "flagged_low_res_under_256px": total_low_res_flagged,
            "flagged_colored_or_overlay": total_colored_flagged,
            "flagged_blurry": total_blurry_flagged,
            "flagged_low_contrast_or_entropy": total_low_contrast_flagged,
            "median_entropy_bits": round(float(np.median(all_entropies)), 3) if all_entropies else None,
        },
    }

    # Human-readable issue flags
    if total_corrupt:
        report["issues_summary"].append(f"HIGH: {total_corrupt} corrupt/unreadable images.")
    if total_missing_labels:
        report["issues_summary"].append(f"HIGH: {total_missing_labels} images missing label files.")
    if cross_split_exact_dups:
        report["issues_summary"].append(
            f"CRITICAL LEAKAGE: {len(cross_split_exact_dups)} exact duplicate groups span multiple splits!"
        )
    if cross_split_phash_dups:
        report["issues_summary"].append(
            f"HIGH LEAKAGE RISK: {len(cross_split_phash_dups)} identical perceptual-hash groups span splits."
        )
    if total_colored_flagged:
        report["issues_summary"].append(
            f"MEDIUM: {total_colored_flagged} images appear colored (possible overlays/watermarks/non-CXR)."
        )
    if total_low_res_flagged:
        report["issues_summary"].append(
            f"MEDIUM: {total_low_res_flagged} images are below 256x256 px."
        )
    if exact_dup_groups:
        report["issues_summary"].append(
            f"MEDIUM: {len(exact_dup_groups)} exact duplicate image groups found."
        )

    return report


def write_markdown_summary(report: dict[str, Any], out_path: Path) -> None:
    """Write a readable Markdown summary of the audit report."""
    d = report["dimensions"]
    lines = [
        "# Data Quality Audit Report",
        "",
        f"**Dataset path:** `{report['data_dir']}`",
        "",
        "## Issues Summary",
    ]
    if report["issues_summary"]:
        lines.extend(f"- {item}" for item in report["issues_summary"])
    else:
        lines.append("- No major quality issues detected.")

    lines.extend([
        "",
        "## 6 Data Mining Quality Dimensions",
        "",
        "| Dimension | Key Findings |",
        "| --- | --- |",
        f"| **1. Completeness** | {d['completeness']['total_images']} images, {d['completeness']['total_boxes']} boxes, splits={d['completeness']['splits_present']}, missing labels={d['completeness']['total_missing_labels']} |",
        f"| **2. Accuracy / Validity** | Corrupt images={d['accuracy_validity']['corrupt_images']}, bad label files={d['accuracy_validity']['bad_label_files']} |",
        f"| **3. Consistency** | Modes={d['consistency']['image_modes']}, exts={d['consistency']['image_extensions']}, W={d['consistency']['width_min_med_max']}, H={d['consistency']['height_min_med_max']} |",
        f"| **4. Uniqueness** | Exact MD5 dup groups={d['uniqueness']['exact_md5_duplicate_groups']} ({d['uniqueness']['exact_md5_extra_files']} extra files), pHash dup groups={d['uniqueness']['phash_exact_collision_groups']} |",
        f"| **5. Integrity (Leakage)** | Cross-split MD5 leaks={d['integrity_leakage']['cross_split_exact_md5_leaks']}, pHash leaks={d['integrity_leakage']['cross_split_phash_leaks']}, filename overlaps={d['integrity_leakage']['cross_split_filename_overlaps']} |",
        f"| **6. Relevance & Quality** | Low-res (<256px)={d['relevance_quality']['flagged_low_res_under_256px']}, colored/overlay={d['relevance_quality']['flagged_colored_or_overlay']}, blurry={d['relevance_quality']['flagged_blurry']}, low-contrast={d['relevance_quality']['flagged_low_contrast_or_entropy']}, median entropy={d['relevance_quality']['median_entropy_bits']} bits |",
        "",
        "## Per-Split Breakdown",
        "",
        "| Split | Images | Pos | Neg | Missing Lbl | Corrupt | Boxes | Low-Res | Colored |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for sp, info in report["splits"].items():
        lines.append(
            f"| {sp} | {info['image_count']} | {info['positive_images']} | "
            f"{info['negative_empty_label_images']} | {info['missing_labels']} | "
            f"{info['corrupt_images']} | {info['total_boxes']} | "
            f"{info['flagged_low_res']} | {info['flagged_colored']} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 6-dimension CXR data quality audit.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Dataset root directory.")
    parser.add_argument("--report-dir", type=Path, default=Path("reports"), help="Output report directory.")
    parser.add_argument("--tag", type=str, default="dataset", help="Report filename tag.")
    parser.add_argument("--valid-classes", type=int, nargs="*", default=None, help="Allowed class IDs.")
    args = parser.parse_args()

    args.report_dir.mkdir(parents=True, exist_ok=True)
    valid = set(args.valid_classes) if args.valid_classes else None
    report = audit_dataset(args.data_dir, valid_classes=valid)

    json_path = args.report_dir / f"audit_{args.tag}.json"
    md_path = args.report_dir / f"audit_{args.tag}.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown_summary(report, md_path)

    print(f"Saved JSON report: {json_path}")
    print(f"Saved Markdown report: {md_path}")
    if report["issues_summary"]:
        print("\nIssues detected:")
        for item in report["issues_summary"]:
            print(f"  - {item}")


if __name__ == "__main__":
    main()
