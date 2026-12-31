# Dataset Provenance & Setup

The legacy dataset in `../TB/dataset` (58 web-scraped thumbnails with watermarks,
banners, hands, and `val: images/train` leakage) is **archived and not used for training**.

## Primary Dataset: TBX11K (Chest X-Ray Tuberculosis Detection)
- **Authors:** Liu et al., *Rethinking Computer-Aided Tuberculosis Diagnosis* (CVPR 2020 / IEEE TPAMI).
- **Why TBX11K:**
  - High-resolution (512×512+) de-identified clinical PA chest X-rays.
  - Real radiologist bounding boxes for **Active TB** and **Obsolete TB**.
  - Includes **Healthy** and **Sick (non-TB pulmonary disease)** negative controls — critical to reduce false positives on non-TB abnormalities.
- **Directory Layout:**
  - `data/raw/` — Raw downloaded archive (git-ignored)
  - `data/processed/tbx11k_yolo/` — Cleaned, deduplicated, leak-free `train / val / test` splits in YOLO format (git-ignored)

## Important Notes
- Never commit raw medical datasets or generated caches to Git.
- Always run `python -m ml.audit_data` before `python -m ml.prepare_data`.
- Verify zero exact/near-duplicate leakage across splits (`train` vs `val` vs `test`).
