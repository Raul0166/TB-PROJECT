# Data Quality Audit Report

**Dataset path:** `C:\Users\MS\tb_diagnosis_data\processed\tbx11k_yolo`

## Issues Summary
- No major quality issues detected.

## 6 Data Mining Quality Dimensions

| Dimension | Key Findings |
| --- | --- |
| **1. Completeness** | 8273 images, 1211 boxes, splits=['test', 'train', 'val'], missing labels=0 |
| **2. Accuracy / Validity** | Corrupt images=0, bad label files=0 |
| **3. Consistency** | Modes={'RGB': 8273}, exts={'.png': 8273}, W=[512, 512, 512], H=[512, 512, 512] |
| **4. Uniqueness** | Exact MD5 dup groups=0 (0 extra files), pHash dup groups=21 |
| **5. Integrity (Leakage)** | Cross-split MD5 leaks=0, pHash leaks=0, filename overlaps=0 |
| **6. Relevance & Quality** | Low-res (<256px)=0, colored/overlay=0, blurry=0, low-contrast=0, median entropy=7.358 bits |

## Per-Split Breakdown

| Split | Images | Pos | Neg | Missing Lbl | Corrupt | Boxes | Low-Res | Colored |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| test | 1242 | 119 | 1123 | 0 | 0 | 181 | 0 | 0 |
| train | 5791 | 561 | 5230 | 0 | 0 | 853 | 0 | 0 |
| val | 1240 | 119 | 1121 | 0 | 0 | 177 | 0 | 0 |
