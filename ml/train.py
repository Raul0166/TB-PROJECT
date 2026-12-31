"""Config-driven, GPU-aware YOLO training pipeline for TB detection.

Fixes all bugs present in the legacy TB.py script:
  - No hardcoded macOS/Windows paths (all paths resolved from repo root)
  - Auto-selects CUDA GPU (RTX 4050) when available, else CPU
  - Uses domain-appropriate grayscale CXR augmentations from YAML config
  - Evaluates properly on held-out val split (never train set!)
  - Logs scalar metrics cleanly (metrics.box.mp / metrics.box.mr)

Usage:
    python -m ml.train --config configs/train_config.yaml
    python -m ml.train --config configs/train_config.yaml --epochs 2 --name smoke_test
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")


def _data_root() -> Path:
    env_root = os.environ.get("TB_DATA_ROOT", "").strip()
    return Path(env_root).resolve() if env_root else REPO_ROOT


def resolve_device(requested: str | int) -> str | int:
    if str(requested).lower() == "auto":
        import torch

        return 0 if torch.cuda.is_available() else "cpu"
    return requested


def build_runtime_data_yaml(data_config_path: Path, out_dir: Path) -> Path:
    """Resolve relative dataset path inside data.yaml to an absolute path."""
    cfg = yaml.safe_load(data_config_path.read_text(encoding="utf-8"))
    dataset_root = Path(cfg["path"])
    if not dataset_root.is_absolute():
        dataset_root = (_data_root() / dataset_root).resolve()

    if not dataset_root.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {dataset_root}. "
            "Run Iteration 2 (download + audit) and Iteration 3 (prepare_data) first."
        )

    # Guardrail against legacy data-leakage bug (val == train)
    if str(cfg.get("train")).strip() == str(cfg.get("val")).strip():
        raise ValueError(
            "DATA LEAKAGE DETECTED: data.yaml sets 'val' equal to 'train'. "
            "Training aborted. Please configure distinct train/val/test splits."
        )

    cfg["path"] = str(dataset_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    runtime_yaml = out_dir / "data_resolved.yaml"
    runtime_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return runtime_yaml


def train_from_config(
    config_path: Path,
    overrides: dict[str, Any] | None = None,
) -> Path:
    import torch
    from ultralytics import YOLO

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if overrides:
        for k, v in overrides.items():
            if v is not None:
                cfg[k] = v

    device = resolve_device(cfg.get("device", "auto"))
    print(f"Repository root : {REPO_ROOT}")
    print(f"CUDA available  : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU device      : {torch.cuda.get_device_name(0)}")
    print(f"Training device : {device}")

    data_cfg_path = Path(cfg.pop("data_config"))
    if not data_cfg_path.is_absolute():
        data_cfg_path = (REPO_ROOT / data_cfg_path).resolve()

    project_dir = Path(cfg.get("project", "runs/detect"))
    if not project_dir.is_absolute():
        project_dir = (_data_root() / project_dir).resolve()
    cfg["project"] = str(project_dir)

    runtime_data_yaml = build_runtime_data_yaml(data_cfg_path, project_dir / "_resolved")

    model_name = cfg.pop("model")
    cfg["device"] = device
    cfg["data"] = str(runtime_data_yaml)

    model = YOLO(model_name)
    results = model.train(**cfg)
    save_dir = Path(results.save_dir)

    # Validate best checkpoint on held-out val split
    best_weights = save_dir / "weights" / "best.pt"
    if best_weights.exists():
        best_model = YOLO(str(best_weights))
        metrics = best_model.val(data=str(runtime_data_yaml), split="val", device=device)
        summary = {
            "weights": str(best_weights),
            "val_mAP50": round(float(metrics.box.map50), 4),
            "val_mAP50_95": round(float(metrics.box.map), 4),
            "val_precision": round(float(metrics.box.mp), 4),
            "val_recall": round(float(metrics.box.mr), 4),
        }
        print("\nValidation Metrics (held-out val split):")
        for k, v in summary.items():
            print(f"  {k}: {v}")
        (save_dir / "val_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )

    return save_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO TB detector.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/train_config.yaml")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    overrides = {
        "model": args.model,
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "name": args.name,
        "device": args.device,
    }
    train_from_config(args.config, overrides=overrides)


if __name__ == "__main__":
    main()
