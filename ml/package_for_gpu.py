"""Package prepared YOLO dataset into a single zip ready for Colab/Kaggle GPU training.

Usage:
    python -m ml.package_for_gpu
"""

from __future__ import annotations

import argparse
import os
import zipfile
from pathlib import Path

from dotenv import load_dotenv
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")


def _default_processed() -> Path:
    root = os.environ.get("TB_DATA_ROOT", "").strip()
    base = Path(root) if root else REPO_ROOT
    return (base / "processed" / "tbx11k_yolo") if root else (base / "data" / "processed" / "tbx11k_yolo")


def package_dataset(data_dir: Path, out_zip: Path) -> Path:
    if not data_dir.exists():
        raise FileNotFoundError(f"Prepared dataset not found: {data_dir}")
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    files = [
        p for p in data_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".txt", ".json", ".csv"}
    ]
    print(f"Packaging {len(files)} files from {data_dir} -> {out_zip} ...")
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in tqdm(files, desc="Zipping", unit="file"):
            zf.write(p, arcname=str(p.relative_to(data_dir)))
    size_gb = out_zip.stat().st_size / (1024 ** 3)
    print(f"Created {out_zip} ({size_gb:.2f} GB)")
    return out_zip


def main() -> None:
    parser = argparse.ArgumentParser(description="Zip prepared YOLO dataset for GPU training.")
    parser.add_argument("--data-dir", type=Path, default=_default_processed())
    parser.add_argument("--out-zip", type=Path, default=None)
    args = parser.parse_args()
    out_zip = args.out_zip or (args.data_dir.parent / f"{args.data_dir.name}.zip")
    package_dataset(args.data_dir, out_zip)


if __name__ == "__main__":
    main()
