# TB Diagnosis System v2 — Agile ML & Django Project

A complete, data-quality-first rebuild of the Mbeya University of Science and
Technology (MUST) final-year diploma TB diagnosis project.

## Why v2?
An engineering audit of the legacy projects (`TB/` and `tb_diagnosis/`) uncovered:
1. **Severe data quality & shortcut-learning issues:** 58 low-res web-scraped
   images containing watermarks, text banners, hands, and textbook screenshots;
   missing negative (healthy/non-TB) controls; missing label for `56.jpg`.
2. **100% validation leakage:** `data.yml` set `val: images/train`.
3. **Training script bugs:** hardcoded macOS paths, CPU-only training (3.26h),
   color jitter on grayscale X-rays, `.p/.r` array formatting bug, invalid
   ONNX export `path=` arg.
4. **Incomplete web app:** missing `diagnosis/` Django app, no X-ray domain
   validation (accepted `ambulance4.jpg`), no confidence scores, no disclaimer.

## Architecture
- `configs/` — YAML configs (zero hardcoded machine paths)
- `data/` — Dataset provenance, raw downloads, and clean YOLO splits (git-ignored)
- `ml/` — 6-dimension data mining audit, EDA, preprocessing, GPU training,
  clinical evaluation (Sensitivity, Specificity, ROC-AUC, PR-AUC, MCC, Kappa),
  OOD/X-ray gate, and ONNX export
- `notebooks/` — Turnkey Colab/Kaggle GPU training & clinical evaluation notebook
- `webapp/` — Hardened Django web application (auth, history, ONNX Runtime
  inference, visual box overlays, confidence-tiered guidance, disclaimer)
- `tests/` — Automated pytest + Django test suite
- `reports/` — Data quality audit reports, EDA plots, and evaluation metrics

## Agile Iterations
- [x] **Iteration 0:** Audit legacy projects & diagnose bugs/data leakage
- [x] **Iteration 1:** Repo foundation & ML/Web environment
- [x] **Iteration 2:** Acquire official TBX11K (8,400 images) & run 6-dimension data quality audit
- [x] **Iteration 3:** EDA & clean, deduplicated, zero-leakage `train/val/test` splits (8,273 images)
- [x] **Iteration 4:** Train YOLO11s on T4 GPU, evaluate on untouched test set & export verified `best.onnx`
- [x] **Iteration 5:** Rebuild & harden Django web app (`diagnosis/` app + ONNX Runtime + OOD gate)
- [x] **Iteration 6:** Automated testing, Model Card, CI workflow & Git commit

## Model Card — `tbx11k_yolo11s_baseline`

### Dataset (Post-Cleaning & Audit)
- **Source:** Official TBX11K `trainval` (Liu et al., CVPR 2020)
- **Dropped:** 1 TB image missing bounding boxes (`tb/tb1199.png`) + 126 exact MD5 duplicates
- **Final Unique Dataset:** **8,273** uniform `512 × 512` clinical chest X-rays, **1,211** lesion boxes
- **Splits (pHash-grouped, zero cross-split leakage):** `train`: 5,791 / `val`: 1,240 / `test`: 1,242

### Untouched Test Set Results (`test`, n = 1,242: 119 TB, 1,123 Non-TB)

| Metric | Value | Notes |
| --- | ---: | --- |
| **ROC-AUC** | **0.9908** | Image-level TB vs Non-TB |
| **PR-AUC** | **0.9751** | Strong under 9.7% prevalence |
| **Brier Score** | **0.0320** | Lower is better |
| **Sensitivity (Recall)** | **95.80%** | 114 / 119 TB cases detected (`thr = 0.09`) |
| **Specificity** | **99.82%** | 1,121 / 1,123 Non-TB cleared (2 FP) |
| **Precision (PPV)** | **98.28%** | Calibrated at `TB_CONF_THRESHOLD=0.09` |
| **NPV** | **99.56%** | Negative predictive value |
| **F1-Score** | **0.9702** | Balanced precision/recall |
| **MCC / Cohen's Kappa** | **0.9672 / 0.9671** | Strong agreement beyond chance |
| **Detection mAP@0.5** | **0.3986** | `active_tb`: **0.6495**, `obsolete_tb`: **0.1476** |
| **Detection mAP@0.5:0.95** | **0.1854** | Overall IoU localization |

### Known Limitations & Next Improvements
- **Class distinction (`obsolete_tb`):** Because `obsolete_tb` represents only 19.7% of bounding boxes (239/1,211), its detection AP@0.5 is lower (`0.1476`) and some obsolete TB cases are flagged as `active_tb`.
- **Potential sharpness shortcut:** EDA detected bimodal Laplacian variance between TB-positive and Non-TB subsets inside TBX11K. External validation on **Montgomery/Shenzhen** and a **CLAHE preprocessing ablation** are recommended before clinical claims.
- **Operating threshold:** Default `0.25` yields 80.7% sensitivity; the calibrated `TB_CONF_THRESHOLD=0.09` achieves **95.8% sensitivity** with **99.8% specificity**.

## Quick Start (Local Django Web App)
1. Copy `.env.example` to `.env` and place trained `best.onnx` in `models/best.onnx`.
2. Activate your virtual environment and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run migrations and start the server:
   ```bash
   cd webapp
   python manage.py migrate
   python manage.py runserver
   ```
4. Open `http://127.0.0.1:8000` in your browser.

## Medical Disclaimer
This software is an **educational / decision-support screening prototype**, NOT a
certified medical device. It does not replace evaluation by a qualified clinician
or confirmatory microbiological testing (e.g., sputum smear / GeneXpert MTB/RIF).
