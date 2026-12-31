# Iteration 3 — EDA Findings & Data-Driven Engineering Decisions

## Dataset Summary (Post-Cleaning)
- **Source:** Official TBX11K `trainval` (`TBX11K_trainval.json`, CVPR 2020)
- **Dropped during cleaning:**
  - `1` TB image missing bounding boxes (`tb/tb1199.png`) — eliminates label noise
  - `126` exact MD5 duplicate files — eliminates duplicate bias & leakage
- **Final unique dataset:** **8,273** uniform `512 × 512` clinical chest X-rays, **1,211** radiologist TB lesion boxes
- **Splits (pHash-grouped, stratified ~70 / 15 / 15):**
  - `train`: **5,791** images (**853** boxes)
  - `val`: **1,240** images (**177** boxes)
  - `test`: **1,242** images (**181** boxes)

## Key EDA Discoveries
1. **Clinical Anatomical Validity (`bbox_analysis.png`):**
   - Bounding-box centers form two crisp **upper-lobe lung clusters** (`cy ≈ 0.20–0.40`, `cx ≈ 0.30` and `0.70`), matching classic post-primary pulmonary TB epidemiology.
   - Most lesions cover **1%–12%** of image area (1–2 boxes per positive image, up to 4). Justifies training at **`imgsz=640`** so small apical lesions remain clear.
2. **Severe Class Imbalance (`class_distribution.png`):**
   - Image-level: **9.7% TB-positive** (`799`) vs **90.3% Non-TB** (`3,800` healthy + `3,674` sick non-TB).
   - Box-level: **80.3% `active_tb`** (`972`) vs **19.7% `obsolete_tb`** (`239`).
   - **Decision:** Never use plain accuracy as the primary KPI (a trivial all-negative classifier gets 90.3% accuracy). Use **mAP@0.5 / mAP@0.5:0.95**, **Sensitivity (Recall)**, **Specificity**, **PR-AUC**, **ROC-AUC**, **F1**, **MCC**, and **Cohen's Kappa**. Tune the screening threshold on `val` for high sensitivity.
3. **Acquisition / Sharpness Shortcut Risk (`image_quality_distributions.png`):**
   - TB-positive radiographs exhibit a bimodal **sharpness (`laplacian_var`) peak near ~200–250**, while Non-TB radiographs cluster near **~75–90**.
   - TB-positive images also show slightly higher contrast (`std ≈ 70–75` vs `63–67`) and Shannon entropy (`~7.5` vs `~7.35` bits).
   - **Decision:** In Iteration 4, evaluate **both raw grayscale and CLAHE-normalized preprocessing** as an ablation, keep brightness jitter (`hsv_v=0.15`), and inspect predicted bounding boxes visually to verify the detector localizes genuine lung lesions rather than scanner sharpness artifacts.
   - **External validation recommendation:** Test the final model on **Montgomery/Shenzhen** (`imgs/extra/`, excluded from training) to measure true cross-hospital generalization!
