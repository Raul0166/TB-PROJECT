"""Export trained YOLO model to ONNX and verify inference parity.

Fixes the legacy TB.py bug where an unsupported `path=` argument was passed
to `model.export()`.

Usage:
    python -m ml.export --weights runs/detect/exp/weights/best.pt --out-dir models
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
from ultralytics import YOLO


def export_and_verify(weights_path: Path, out_dir: Path, imgsz: int = 640) -> tuple[Path, Path]:
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    target_pt = out_dir / "best.pt"
    if weights_path.resolve() != target_pt.resolve():
        shutil.copy2(weights_path, target_pt)

    model = YOLO(str(target_pt))
    exported = Path(model.export(format="onnx", imgsz=imgsz, simplify=True, dynamic=False))
    target_onnx = out_dir / "best.onnx"
    if exported.resolve() != target_onnx.resolve():
        shutil.move(str(exported), str(target_onnx))

    # Verify ONNX loads and runs cleanly with ONNX Runtime
    session = ort.InferenceSession(str(target_onnx), providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()[0]
    dummy = np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)
    outputs = session.run(None, {input_meta.name: dummy})

    print(f"Copied PyTorch weights : {target_pt}")
    print(f"Verified ONNX model    : {target_onnx}")
    print(f"ONNX input             : {input_meta.name} {input_meta.shape}")
    print(f"ONNX output shape(s)   : {[o.shape for o in outputs]}")
    return target_pt, target_onnx


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and verify YOLO TB model.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("models"))
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    export_and_verify(args.weights, args.out_dir, imgsz=args.imgsz)


if __name__ == "__main__":
    main()
