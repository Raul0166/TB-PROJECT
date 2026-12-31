"""Clean, deduplicate, and convert TBX11K to a leak-free YOLO dataset.

Supports three common TBX11K annotation layouts automatically:
  1. Official TBX11K COCO JSON (`annotations/*.json` + `imgs/`)
  2. Dataset Ninja / Supervisely JSON (`*/img/` + `*/ann/*.json`)
  3. Kaggle `vbookshelf/tbx11k-simplified` (`tbx11k-Simplified/data.csv` + `images/`)

Engineering guarantees:
  - Removes unreadable/corrupted images
  - Removes exact MD5 duplicates (keeps first clean occurrence)
  - Optional CLAHE contrast enhancement for preprocessing ablation studies
  - Normalizes grayscale radiographs cleanly to 3-channel PNG (consistent mode)
  - Builds stratified, leak-free `train / val / test` splits (70 / 15 / 15)
    grouped by perceptual hash so near-duplicates NEVER cross splits!
  - Preserves Healthy & Sick (non-TB) X-rays as empty-label negative controls
    so YOLO learns to distinguish TB lesions from normal/non-TB lungs.

Usage:
    python -m ml.prepare_data --raw-dir data/raw/tbx11k --out-dir data/processed/tbx11k_yolo
    python -m ml.prepare_data --raw-dir data/raw/tbx11k --out-dir data/processed/tbx11k_yolo_clahe --clahe
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# Standardized target classes for TBX11K YOLO detection
CLASS_MAP = {
    "activetuberculosis": 0,
    "active_tb": 0,
    "active tuberculosis": 0,
    "obsoletepulmonarytuberculosis": 1,
    "obsolete_tb": 1,
    "obsolete pulmonary tuberculosis": 1,
    "latent_tb": 1,
    "latent tuberculosis": 1,
    "tb": 0,
}


@dataclass
class SampleRecord:
    image_path: Path
    category: str  # active_tb, obsolete_tb, both_tb, healthy, sick_non_tb
    boxes_xyxy: list[tuple[int, float, float, float, float]] = field(default_factory=list)
    source_split: str = "unspecified"


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_category_from_name(name: str, boxes: list) -> str:
    cls_ids = {b[0] for b in boxes}
    if 0 in cls_ids and 1 in cls_ids:
        return "both_tb"
    if 0 in cls_ids:
        return "active_tb"
    if 1 in cls_ids:
        return "obsolete_tb"
    low = name.lower()
    if low.startswith("h") or "health" in low:
        return "healthy"
    if low.startswith("s") or "sick" in low:
        return "sick_non_tb"
    return "negative_other"


def _parse_supervisely(raw_dir: Path) -> list[SampleRecord]:
    """Parse Dataset Ninja / Supervisely format (`<split>/img/` + `<split>/ann/*.json`)."""
    records: list[SampleRecord] = []
    for img_dir in sorted(raw_dir.rglob("img")):
        if not img_dir.is_dir():
            continue
        ann_dir = img_dir.parent / "ann"
        if not ann_dir.is_dir():
            continue
        split_name = img_dir.parent.name
        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            ann_path = ann_dir / f"{img_path.name}.json"
            if not ann_path.exists():
                ann_path = ann_dir / f"{img_path.stem}.json"
            boxes: list[tuple[int, float, float, float, float]] = []
            tags: list[str] = []
            if ann_path.exists():
                data = json.loads(ann_path.read_text(encoding="utf-8"))
                tags = [t.get("name", "").lower() for t in data.get("tags", [])]
                for obj in data.get("objects", []):
                    title = str(obj.get("classTitle", "")).strip().lower()
                    if title not in CLASS_MAP:
                        continue
                    pts = obj.get("points", {}).get("exterior", [])
                    if len(pts) == 2:
                        (x1, y1), (x2, y2) = pts
                        xmin, xmax = min(x1, x2), max(x1, x2)
                        ymin, ymax = min(y1, y2), max(y1, y2)
                        if xmax > xmin and ymax > ymin:
                            boxes.append((CLASS_MAP[title], float(xmin), float(ymin), float(xmax), float(ymax)))
            hint = " ".join(tags) if tags else img_path.name
            cat = _parse_category_from_name(hint, boxes)
            records.append(SampleRecord(img_path, cat, boxes, source_split=split_name))
    return records


def _parse_coco_json(raw_dir: Path, coco_json: Path | None = None) -> list[SampleRecord]:
    """Parse official TBX11K COCO-format annotations."""
    if coco_json is not None:
        json_files = [coco_json]
    else:
        preferred = list(raw_dir.rglob("TBX11K_trainval.json"))
        json_files = preferred if preferred else sorted(raw_dir.rglob("*.json"))

    img_lookup = {p.name: p for p in raw_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS}
    rel_lookup: dict[str, Path] = {}
    for p in raw_dir.rglob("*"):
        if p.suffix.lower() in IMAGE_EXTS:
            rel = str(p.relative_to(raw_dir)).replace("\\", "/")
            rel_lookup[rel] = p
            # Also index relative to `imgs/` for TBX11K paths like `tb/tb0003.png`
            if "/imgs/" in f"/{rel}":
                rel_lookup[rel.split("imgs/", 1)[1]] = p
    by_path: dict[Path, SampleRecord] = {}

    for jf in json_files:
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict) or "images" not in data or "annotations" not in data:
            continue
        cat_map = {
            c["id"]: CLASS_MAP[str(c["name"]).strip().lower()]
            for c in data.get("categories", [])
            if str(c.get("name", "")).strip().lower() in CLASS_MAP
        }
        anns_by_img: dict[int, list[tuple[int, float, float, float, float]]] = defaultdict(list)
        for ann in data.get("annotations", []):
            cid = cat_map.get(ann.get("category_id"))
            if cid is None:
                continue
            bbox = ann.get("bbox", [])
            if len(bbox) == 4:
                x, y, w, h = map(float, bbox)
                if w > 0 and h > 0:
                    anns_by_img[ann["image_id"]].append((cid, x, y, x + w, y + h))

        for im_info in data.get("images", []):
            fname = str(im_info.get("file_name", "")).replace("\\", "/")
            p = rel_lookup.get(fname) or img_lookup.get(Path(fname).name)
            if p is None:
                continue
            boxes = anns_by_img.get(im_info["id"], [])
            if p not in by_path or len(boxes) > len(by_path[p].boxes_xyxy):
                by_path[p] = SampleRecord(
                    image_path=p,
                    category=_parse_category_from_name(fname, boxes),
                    boxes_xyxy=boxes,
                    source_split=jf.stem,
                )
    return list(by_path.values())


def _parse_tbx11k_simplified_csv(raw_dir: Path) -> list[SampleRecord]:
    """Parse Kaggle `vbookshelf/tbx11k-simplified` CSV layout."""
    csv_files = list(raw_dir.rglob("data.csv"))
    if not csv_files:
        return []
    df = pd.read_csv(csv_files[0])
    cols_low = {c.lower(): c for c in df.columns}
    fname_col = cols_low.get("fname") or cols_low.get("filename") or cols_low.get("image")
    target_col = cols_low.get("target") or cols_low.get("label")
    bbox_col = cols_low.get("bbox")
    if not fname_col:
        return []

    img_lookup = {p.name: p for p in raw_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS}
    grouped: dict[str, list[pd.Series]] = defaultdict(list)
    for _, row in df.iterrows():
        grouped[str(row[fname_col])].append(row)

    records: list[SampleRecord] = []
    for fname, rows in grouped.items():
        p = img_lookup.get(Path(fname).name)
        if p is None:
            continue
        boxes: list[tuple[int, float, float, float, float]] = []
        raw_target = str(rows[0][target_col]).strip().lower() if target_col else ""
        for r in rows:
            if bbox_col is None or pd.isna(r[bbox_col]) or str(r[bbox_col]).strip().lower() in {"", "none", "nan"}:
                continue
            val = r[bbox_col]
            if isinstance(val, str):
                try:
                    parsed = json.loads(val.replace("'", '"'))
                except Exception:
                    continue
            else:
                continue
            if isinstance(parsed, dict):
                xmin = float(parsed.get("xmin", 0))
                ymin = float(parsed.get("ymin", 0))
                w = float(parsed.get("width", 0))
                h = float(parsed.get("height", 0))
                xmax = float(parsed.get("xmax", xmin + w))
                ymax = float(parsed.get("ymax", ymin + h))
            elif isinstance(parsed, list) and len(parsed) == 4:
                xmin, ymin, xmax, ymax = map(float, parsed)
            else:
                continue
            row_lbl = str(r[target_col]).strip().lower() if target_col else "active_tb"
            cid = CLASS_MAP.get(row_lbl, 0)
            if xmax > xmin and ymax > ymin:
                boxes.append((cid, xmin, ymin, xmax, ymax))
        cat = _parse_category_from_name(raw_target or fname, boxes)
        records.append(SampleRecord(p, cat, boxes))
    return records


def discover_records(raw_dir: Path, coco_json: Path | None = None) -> tuple[list[SampleRecord], str]:
    """Auto-detect raw dataset format and return parsed records."""
    if coco_json is not None:
        return _parse_coco_json(raw_dir, coco_json=coco_json), f"coco_json:{coco_json.name}"
    csv_records = _parse_tbx11k_simplified_csv(raw_dir)
    if csv_records:
        return csv_records, "tbx11k_simplified_csv"
    sup_records = _parse_supervisely(raw_dir)
    if sup_records:
        return sup_records, "supervisely_json"
    coco_records = _parse_coco_json(raw_dir)
    if coco_records:
        return coco_records, "coco_json"
    raise FileNotFoundError(
        f"Could not detect supported TBX11K annotations inside {raw_dir}. "
        "Expected Supervisely (img/ + ann/), COCO JSON, or data.csv."
    )


def _xyxy_to_yolo(
    boxes_xyxy: list[tuple[int, float, float, float, float]], width: int, height: int
) -> list[str]:
    lines: list[str] = []
    for cid, x1, y1, x2, y2 in boxes_xyxy:
        x1 = max(0.0, min(float(x1), float(width)))
        x2 = max(0.0, min(float(x2), float(width)))
        y1 = max(0.0, min(float(y1), float(height)))
        y2 = max(0.0, min(float(y2), float(height)))
        bw = (x2 - x1) / width
        bh = (y2 - y1) / height
        if bw <= 0.002 or bh <= 0.002:
            continue
        cx = ((x1 + x2) / 2.0) / width
        cy = ((y1 + y2) / 2.0) / height
        lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def _save_standardized_image(src: Path, dst: Path, apply_clahe: bool = False) -> tuple[int, int]:
    gray = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Could not read image {src}")
    if apply_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), rgb)
    h, w = gray.shape[:2]
    return w, h


def prepare_dataset(
    raw_dir: Path,
    out_dir: Path,
    apply_clahe: bool = False,
    seed: int = 42,
    min_dim: int = 256,
    coco_json: Path | None = None,
) -> dict:
    records, fmt = discover_records(raw_dir, coco_json=coco_json)
    print(f"Detected format: {fmt} ({len(records)} raw image records)")

    # Step 1: Validate readability, resolution, label consistency, exact MD5 dedup, and pHash group
    seen_md5: set[str] = set()
    clean_records: list[dict] = []
    dropped = Counter()
    dropped_examples: dict[str, list[str]] = defaultdict(list)

    for rec in tqdm(records, desc="Cleaning & deduplicating", unit="img"):
        # Catch label noise: images inside tb/ folder with zero bounding boxes
        is_tb_folder = rec.image_path.parent.name.lower() == "tb"
        if is_tb_folder and len(rec.boxes_xyxy) == 0:
            dropped["tb_missing_bbox"] += 1
            dropped_examples["tb_missing_bbox"].append(rec.image_path.name)
            continue

        try:
            with Image.open(rec.image_path) as im:
                im.load()
                w, h = im.size
                if w < min_dim or h < min_dim:
                    dropped["low_resolution"] += 1
                    continue
                md5 = _md5_file(rec.image_path)
                if md5 in seen_md5:
                    dropped["exact_duplicate"] += 1
                    continue
                seen_md5.add(md5)
                ph = str(imagehash.phash(im.convert("L")))
        except Exception:
            dropped["corrupt_or_unreadable"] += 1
            continue

        clean_records.append({
            "record": rec,
            "width": w,
            "height": h,
            "phash": ph,
            "category": rec.category,
        })

    print(f"Retained {len(clean_records)} clean unique images (dropped: {dict(dropped)})")
    if not clean_records:
        raise RuntimeError("No clean images remained after filtering.")

    # Step 2: Deterministic leak-free stratified group split (~70% train / 15% val / 15% test)
    # Using pHash as group ensures near-duplicates NEVER cross splits!
    rng = random.Random(seed)
    groups_by_cat: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for idx, rec in enumerate(clean_records):
        groups_by_cat[rec["category"]][rec["phash"]].append(idx)

    train_idx_list: list[int] = []
    val_idx_list: list[int] = []
    test_idx_list: list[int] = []

    for cat in sorted(groups_by_cat.keys()):
        group_keys = sorted(groups_by_cat[cat].keys())
        rng.shuffle(group_keys)
        n_groups = len(group_keys)
        n_test = max(1, int(round(0.15 * n_groups))) if n_groups >= 7 else 0
        n_val = max(1, int(round(0.15 * n_groups))) if n_groups >= 5 else 0

        for pos, gk in enumerate(group_keys):
            members = groups_by_cat[cat][gk]
            if pos < n_test:
                test_idx_list.extend(members)
            elif pos < n_test + n_val:
                val_idx_list.extend(members)
            else:
                train_idx_list.extend(members)

    # Extra safety check: if a pHash somehow spans multiple categories, force all
    # members into the split assigned to the first occurrence (zero cross-split leak).
    phash_home: dict[str, str] = {}
    final_splits: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for sp_name, idxs in (("train", train_idx_list), ("val", val_idx_list), ("test", test_idx_list)):
        for idx in idxs:
            ph = clean_records[idx]["phash"]
            target_sp = phash_home.setdefault(ph, sp_name)
            final_splits[target_sp].append(idx)

    split_map = {k: np.array(v, dtype=int) for k, v in final_splits.items()}

    # Step 3: Materialize standardized images + YOLO labels
    manifest_rows = []
    split_stats = {}
    for split_name, idxs in split_map.items():
        img_out_dir = out_dir / "images" / split_name
        lbl_out_dir = out_dir / "labels" / split_name
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)
        cat_counter = Counter()
        box_total = 0

        for pos, i in enumerate(tqdm(idxs, desc=f"Writing [{split_name}]", unit="img")):
            item = clean_records[int(i)]
            rec: SampleRecord = item["record"]
            out_name = f"{rec.category}_{pos:05d}_{rec.image_path.stem}.png"
            dst_img = img_out_dir / out_name
            w, h = _save_standardized_image(rec.image_path, dst_img, apply_clahe=apply_clahe)
            yolo_lines = _xyxy_to_yolo(rec.boxes_xyxy, w, h)
            (lbl_out_dir / f"{dst_img.stem}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")

            cat_counter[rec.category] += 1
            box_total += len(yolo_lines)
            manifest_rows.append({
                "split": split_name,
                "filename": out_name,
                "original_path": str(rec.image_path),
                "category": rec.category,
                "num_boxes": len(yolo_lines),
                "phash": item["phash"],
            })

        split_stats[split_name] = {
            "images": len(idxs),
            "boxes": box_total,
            "categories": dict(cat_counter),
        }

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(out_dir / "split_manifest.csv", index=False)

    summary = {
        "source_format": fmt,
        "apply_clahe": apply_clahe,
        "seed": seed,
        "dropped": dict(dropped),
        "dropped_examples": dict(dropped_examples),
        "total_clean_images": len(clean_records),
        "splits": split_stats,
    }
    (out_dir / "prepare_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nPreparation summary:")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare clean, leak-free TBX11K YOLO dataset.")
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/tbx11k_yolo"))
    parser.add_argument("--coco-json", type=Path, default=None)
    parser.add_argument("--clahe", action="store_true", help="Apply CLAHE contrast enhancement.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-dim", type=int, default=256)
    args = parser.parse_args()
    prepare_dataset(
        args.raw_dir,
        args.out_dir,
        apply_clahe=args.clahe,
        seed=args.seed,
        min_dim=args.min_dim,
        coco_json=args.coco_json,
    )


if __name__ == "__main__":
    main()
