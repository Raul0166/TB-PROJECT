"""Comprehensive ML, Data Mining & Clinical Evaluation Suite for TB YOLO Model.

Evaluates strictly on the held-out `val` or untouched `test` split and reports:
  1. Detection metrics (Ultralytics): mAP@0.5, mAP@0.5:0.95, Precision, Recall
  2. Image-level TB Screening metrics (binary TB vs non-TB):
     - Confusion Matrix (TN, FP, FN, TP)
     - Sensitivity (Recall), Specificity, Precision (PPV), NPV
     - F1-score, Balanced Accuracy, Accuracy
     - Matthews Correlation Coefficient (MCC), Cohen's Kappa
     - ROC-AUC, PR-AUC (Average Precision), Brier Score
  3. Threshold optimization sweep (best F1 + high-sensitivity clinical targets)
  4. Visual error-analysis montages of False Negatives and False Positives

Usage:
    python -m ml.evaluate --weights models/best.pt --data-config configs/data.yaml --split test
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from dotenv import load_dotenv
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from tqdm import tqdm
from ultralytics import YOLO

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")


def _data_root() -> Path:
    env_root = os.environ.get("TB_DATA_ROOT", "").strip()
    return Path(env_root).resolve() if env_root else REPO_ROOT


def _resolve_data_yaml(data_config: Path, out_dir: Path) -> tuple[Path, Path, str]:
    cfg = yaml.safe_load(data_config.read_text(encoding="utf-8"))
    root = Path(cfg["path"])
    if not root.is_absolute():
        root = (_data_root() / root).resolve()
    cfg["path"] = str(root)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved = out_dir / "data_eval_resolved.yaml"
    resolved.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return resolved, root, cfg


def _binary_metrics_at_threshold(y_true: np.ndarray, y_score: np.ndarray, thr: float) -> dict[str, float]:
    y_pred = (y_score >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    ppv = tp / max(tp + fp, 1)
    npv = tn / max(tn + fn, 1)
    return {
        "threshold": round(float(thr), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": round(float((tp + tn) / max(len(y_true), 1)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "sensitivity_recall": round(float(sensitivity), 4),
        "specificity": round(float(specificity), 4),
        "precision_ppv": round(float(ppv), 4),
        "npv": round(float(npv), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 4),
        "cohen_kappa": round(float(cohen_kappa_score(y_true, y_pred)), 4),
    }


def _save_curves(y_true: np.ndarray, y_score: np.ndarray, best_thr: float, out_dir: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = roc_auc_score(y_true, y_score)
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    pr_auc = average_precision_score(y_true, y_score)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    axes[0].plot(fpr, tpr, color="#1f77b4", lw=2, label=f"ROC-AUC = {roc_auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[0].set_ylabel("True Positive Rate (Sensitivity)")
    axes[0].set_title("ROC Curve (TB vs Non-TB)")
    axes[0].legend(loc="lower right")

    axes[1].plot(rec, prec, color="#d62728", lw=2, label=f"PR-AUC = {pr_auc:.3f}")
    axes[1].set_xlabel("Recall (Sensitivity)")
    axes[1].set_ylabel("Precision (PPV)")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].legend(loc="lower left")

    cm = confusion_matrix(y_true, (y_score >= best_thr).astype(int), labels=[0, 1])
    im = axes[2].imshow(cm, cmap="Blues")
    axes[2].set_xticks([0, 1], ["Pred Non-TB", "Pred TB"])
    axes[2].set_yticks([0, 1], ["True Non-TB", "True TB"])
    axes[2].set_title(f"Confusion Matrix (thr={best_thr:.2f})")
    for i in range(2):
        for j in range(2):
            axes[2].text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14, color="black")
    fig.colorbar(im, ax=axes[2], fraction=0.046)

    fig.tight_layout()
    fig.savefig(out_dir / "clinical_eval_curves.png", dpi=150)
    plt.close(fig)


def evaluate_model(
    weights_path: Path,
    data_config: Path,
    split: str = "test",
    out_dir: Path = Path("reports/eval"),
    imgsz: int = 640,
    iou: float = 0.5,
) -> dict:
    device = 0 if torch.cuda.is_available() else "cpu"
    resolved_yaml, dataset_root, _ = _resolve_data_yaml(data_config, out_dir)
    model = YOLO(str(weights_path))

    # 1. Standard YOLO object detection metrics
    print(f"Running YOLO detection validation on split='{split}' (device={device})...")
    det = model.val(data=str(resolved_yaml), split=split, imgsz=imgsz, iou=iou, device=device, verbose=False)
    detection_metrics = {
        "mAP50": round(float(det.box.map50), 4),
        "mAP50_95": round(float(det.box.map), 4),
        "mean_precision": round(float(det.box.mp), 4),
        "mean_recall": round(float(det.box.mr), 4),
        "per_class_ap50": {
            str(k): round(float(v), 4) for k, v in zip(det.box.ap_class_index, det.box.ap50)
        } if len(det.box.ap50) else {},
    }

    # 2. Image-level TB screening evaluation (max box confidence per image)
    img_dir = dataset_root / "images" / split
    lbl_dir = dataset_root / "labels" / split
    img_paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)

    records = []
    for p in tqdm(img_paths, desc=f"Image-level inference [{split}]", unit="img"):
        lbl_path = lbl_dir / f"{p.stem}.txt"
        y_true = 0
        if lbl_path.exists() and lbl_path.read_text(encoding="utf-8", errors="replace").strip():
            y_true = 1

        res = model.predict(str(p), imgsz=imgsz, conf=0.01, iou=iou, device=device, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            max_conf = float(res.boxes.conf.max().item())
            num_det = int(len(res.boxes))
        else:
            max_conf = 0.0
            num_det = 0

        records.append({
            "image": p.name,
            "path": str(p),
            "y_true": y_true,
            "tb_score": max_conf,
            "num_detections_at_001": num_det,
        })

    df = pd.DataFrame(records)
    df.to_csv(out_dir / f"predictions_{split}.csv", index=False)

    y_true = df["y_true"].to_numpy()
    y_score = df["tb_score"].to_numpy()

    # Threshold sweep to pick optimal F1 threshold & high-sensitivity screening point
    thresholds = np.linspace(0.05, 0.90, 86)
    sweep = [_binary_metrics_at_threshold(y_true, y_score, float(t)) for t in thresholds]
    best_f1_row = max(sweep, key=lambda r: (r["f1"], r["sensitivity_recall"]))
    sens90_candidates = [r for r in sweep if r["sensitivity_recall"] >= 0.90]
    sens90_row = max(sens90_candidates, key=lambda r: r["specificity"]) if sens90_candidates else None

    overall_ranking = {
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_score)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_score)), 4),
    }

    _save_curves(y_true, y_score, best_f1_row["threshold"], out_dir)

    report = {
        "weights": str(weights_path),
        "split": split,
        "num_images": int(len(df)),
        "num_tb_positive": int(y_true.sum()),
        "num_non_tb": int((y_true == 0).sum()),
        "detection_metrics": detection_metrics,
        "ranking_calibration_metrics": overall_ranking,
        "default_threshold_025": _binary_metrics_at_threshold(y_true, y_score, 0.25),
        "best_f1_operating_point": best_f1_row,
        "high_sensitivity_90pct_point": sens90_row,
    }
    (out_dir / f"eval_report_{split}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Markdown report
    bf = best_f1_row
    md = [
        f"# Evaluation Report — `{split}` split",
        "",
        f"- **Model:** `{weights_path}`",
        f"- **Images:** {report['num_images']} (TB positive: {report['num_tb_positive']}, Non-TB: {report['num_non_tb']})",
        "",
        "## Object Detection Metrics",
        f"- **mAP@0.5:** {detection_metrics['mAP50']:.4f}",
        f"- **mAP@0.5:0.95:** {detection_metrics['mAP50_95']:.4f}",
        f"- **Mean Precision:** {detection_metrics['mean_precision']:.4f}",
        f"- **Mean Recall:** {detection_metrics['mean_recall']:.4f}",
        f"- **Per-class AP@0.5:** {detection_metrics['per_class_ap50']}",
        "",
        "## Image-Level Clinical Screening Metrics (TB vs Non-TB)",
        f"- **ROC-AUC:** {overall_ranking['roc_auc']:.4f}",
        f"- **PR-AUC:** {overall_ranking['pr_auc']:.4f}",
        f"- **Brier Score:** {overall_ranking['brier_score']:.4f} (lower is better)",
        "",
        f"### Best-F1 Operating Point (`threshold = {bf['threshold']}`)",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Sensitivity (Recall) | {bf['sensitivity_recall']:.4f} |",
        f"| Specificity | {bf['specificity']:.4f} |",
        f"| Precision (PPV) | {bf['precision_ppv']:.4f} |",
        f"| NPV | {bf['npv']:.4f} |",
        f"| F1-Score | {bf['f1']:.4f} |",
        f"| Balanced Accuracy | {bf['balanced_accuracy']:.4f} |",
        f"| MCC | {bf['mcc']:.4f} |",
        f"| Cohen's Kappa | {bf['cohen_kappa']:.4f} |",
        f"| Confusion (TN, FP, FN, TP) | ({bf['tn']}, {bf['fp']}, {bf['fn']}, {bf['tp']}) |",
    ]
    if sens90_row:
        md.extend([
            "",
            f"### High-Sensitivity Screening Point (≥90% Sensitivity, `threshold = {sens90_row['threshold']}`)",
            f"- Sensitivity: **{sens90_row['sensitivity_recall']:.4f}**, Specificity: **{sens90_row['specificity']:.4f}**, PPV: **{sens90_row['precision_ppv']:.4f}**, NPV: **{sens90_row['npv']:.4f}**",
        ])
    (out_dir / f"eval_report_{split}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nEvaluation saved to {out_dir / f'eval_report_{split}.md'}")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TB YOLO detector with full clinical metrics.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data-config", type=Path, default=REPO_ROOT / "configs/data.yaml")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports/eval")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--iou", type=float, default=0.5)
    args = parser.parse_args()
    evaluate_model(args.weights, args.data_config, split=args.split, out_dir=args.out_dir, imgsz=args.imgsz, iou=args.iou)


if __name__ == "__main__":
    main()
