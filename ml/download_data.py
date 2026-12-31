"""Programmatic downloader for the official TBX11K dataset (via gdown).

Uses the official TBX11K release link referenced by Nankai University / Dataset Ninja:
  https://drive.google.com/file/d/1r-oNYTPiPCOUzSjChjCIYTdkjBTugqxR/view?usp=sharing

Usage:
    python -m ml.download_data --dst-dir C:\\Users\\MS\\tb_diagnosis_data\\raw
"""

from __future__ import annotations

import argparse
import os
import zipfile
import tarfile
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")

TBX11K_GDRIVE_ID = "1r-oNYTPiPCOUzSjChjCIYTdkjBTugqxR"


def _default_raw_dir() -> Path:
    root = os.environ.get("TB_DATA_ROOT", "").strip()
    base = Path(root) if root else REPO_ROOT
    return base / "data" / "raw" if not root else base / "raw"


def download_and_extract_tbx11k(dst_dir: Path, keep_archive: bool = False) -> Path:
    import gdown

    dst_dir.mkdir(parents=True, exist_ok=True)
    archive_path = dst_dir / "TBX11K.zip"

    if not archive_path.exists():
        print(f"Downloading official TBX11K archive to: {archive_path}")
        url = f"https://drive.google.com/uc?id={TBX11K_GDRIVE_ID}"
        out = gdown.download(url, str(archive_path), quiet=False)
        if out is None or not archive_path.exists():
            raise RuntimeError(
                "Automatic Google Drive download failed (likely rate-limited/quota). "
                "Please download manually from:\n"
                f"  https://drive.google.com/file/d/{TBX11K_GDRIVE_ID}/view\n"
                f"and place the archive inside {dst_dir}."
            )

    extract_dir = dst_dir / "tbx11k"
    extract_dir.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {archive_path} -> {extract_dir} ...")

    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(extract_dir)
    elif tarfile.is_tarfile(archive_path):
        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(extract_dir)
    else:
        raise ValueError(f"Unsupported archive format at {archive_path}")

    if not keep_archive:
        archive_path.unlink(missing_ok=True)
        print(f"Removed archive to save disk space: {archive_path}")

    print(f"TBX11K ready at: {extract_dir}")
    return extract_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and extract official TBX11K dataset.")
    parser.add_argument("--dst-dir", type=Path, default=_default_raw_dir())
    parser.add_argument("--keep-archive", action="store_true")
    args = parser.parse_args()
    download_and_extract_tbx11k(args.dst_dir, keep_archive=args.keep_archive)


if __name__ == "__main__":
    main()
