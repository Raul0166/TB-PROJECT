"""Thread-safe TB YOLO inference (ONNX Runtime or PyTorch), CXR validation & guidance.

Prefers ONNX Runtime when `TB_MODEL_PATH` ends in `.onnx` (lighter, faster, and
runs natively on Windows even when PyTorch CUDA DLLs are blocked by policy).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from django.conf import settings
from django.core.files.base import ContentFile

from ml.ood_check import validate_cxr_image

_MODEL_LOCK = threading.Lock()
_LOADED_BACKEND: str | None = None
_LOADED_MODEL: Any = None
_LOADED_PATH: Path | None = None

DEFAULT_CLASS_NAMES = {0: "active_tb", 1: "obsolete_tb"}
CLASS_COLORS_BGR = {
    0: (30, 30, 220),   # Red for active TB
    1: (0, 140, 240),   # Orange for obsolete TB
}

MEDICAL_DISCLAIMER = (
    "IMPORTANT: This system is an AI decision-support screening prototype — NOT a "
    "confirmed medical diagnosis. Always consult a qualified clinician and confirm "
    "suspected tuberculosis with microbiological testing (e.g., GeneXpert MTB/RIF or "
    "sputum smear microscopy)."
)

RECOMMENDATIONS_BY_STATUS: dict[str, list[str]] = {
    "ACTIVE_TB_SUSPECTED": [
        "Refer promptly to a clinician or TB clinic for formal evaluation.",
        "Order confirmatory microbiological testing (GeneXpert MTB/RIF or sputum AFB smear/culture).",
        "Follow respiratory infection-prevention precautions until active TB is ruled out.",
        "Screen close household contacts if TB is confirmed clinically.",
    ],
    "OBSOLETE_TB_SIGN": [
        "Discuss prior TB history and current symptoms with a physician.",
        "Monitor for reactivation symptoms (persistent cough >2 weeks, fever, night sweats, weight loss).",
        "Compare against prior chest radiographs when available.",
        "If symptomatic, request confirmatory sputum testing.",
    ],
    "NO_TB_DETECTED": [
        "No radiographic TB lesion was flagged at the current screening threshold.",
        "If clinical symptoms persist (cough, fever, weight loss, night sweats), still consult a clinician.",
        "Note: Negative chest X-ray screening does not completely rule out early or extrapulmonary TB.",
        "Maintain regular respiratory health follow-up as advised by your doctor.",
    ],
    "MODEL_UNAVAILABLE": [
        "Trained model weights are not yet installed at the configured TB_MODEL_PATH.",
        "Run Iteration 4 training & export (ml/train.py and ml/export.py) to enable live predictions.",
    ],
}


@dataclass
class PredictionOutcome:
    status: str
    confidence: float
    num_detections: int
    detections: list[dict[str, Any]] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    model_version: str = ""
    annotated_png_bytes: bytes | None = None


def _get_model():
    """Lazy-load ONNX Runtime session or YOLO PyTorch weights once."""
    global _LOADED_MODEL, _LOADED_PATH, _LOADED_BACKEND
    model_path = Path(settings.TB_MODEL_PATH)
    if not model_path.exists():
        # Auto-fallback to sibling best.onnx if best.pt isn't present
        alt_onnx = model_path.with_suffix(".onnx")
        if alt_onnx.exists():
            model_path = alt_onnx
        else:
            return None, None, ""

    with _MODEL_LOCK:
        if _LOADED_MODEL is None or _LOADED_PATH != model_path:
            if model_path.suffix.lower() == ".onnx":
                import onnxruntime as ort

                _LOADED_MODEL = ort.InferenceSession(
                    str(model_path), providers=["CPUExecutionProvider"]
                )
                _LOADED_BACKEND = "onnx"
            else:
                from ultralytics import YOLO

                _LOADED_MODEL = YOLO(str(model_path))
                _LOADED_BACKEND = "pt"
            _LOADED_PATH = model_path
    return _LOADED_BACKEND, _LOADED_MODEL, model_path.name


def _letterbox(img_bgr: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    h, w = img_bgr.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_w = (size - nw) // 2
    pad_h = (size - nh) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[pad_h : pad_h + nh, pad_w : pad_w + nw] = resized
    return canvas, scale, (pad_w, pad_h)


def _draw_detections(img_bgr: np.ndarray, detections: list[dict[str, Any]]) -> bytes | None:
    canvas = img_bgr.copy()
    for d in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in d["bbox_xyxy"]]
        cid = d["class_id"]
        color = CLASS_COLORS_BGR.get(cid, (0, 200, 200))
        label = f"{d['class_name']} {d['confidence']*100:.1f}%"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        y_top = max(y1 - th - 8, 0)
        cv2.rectangle(canvas, (x1, y_top), (x1 + tw + 6, y_top + th + 6), color, -1)
        cv2.putText(canvas, label, (x1 + 3, y_top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    ok, buf = cv2.imencode(".png", canvas)
    return buf.tobytes() if ok else None


def _run_onnx(session, image_path: Path, imgsz: int, conf_thr: float, iou_thr: float):
    img_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(f"Could not decode image: {image_path}")
    orig_h, orig_w = img_bgr.shape[:2]
    lb, scale, (pad_w, pad_h) = _letterbox(img_bgr, imgsz)
    inp = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    inp = np.transpose(inp, (2, 0, 1))[None, ...]

    input_name = session.get_inputs()[0].name
    preds = session.run(None, {input_name: inp})[0]
    # Ultralytics YOLOv8/YOLO11 ONNX output shape: (1, 4 + nc, num_anchors)
    preds = np.squeeze(preds, axis=0)
    if preds.shape[0] < preds.shape[1]:
        preds = preds.T  # -> (num_anchors, 4 + nc)

    boxes_xywh = preds[:, :4]
    class_scores = preds[:, 4:]
    cls_ids = np.argmax(class_scores, axis=1)
    confs = class_scores[np.arange(len(cls_ids)), cls_ids]

    keep = confs >= conf_thr
    boxes_xywh = boxes_xywh[keep]
    confs = confs[keep]
    cls_ids = cls_ids[keep]

    detections: list[dict[str, Any]] = []
    if len(boxes_xywh) > 0:
        cx, cy, bw, bh = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
        x1 = (cx - bw / 2.0 - pad_w) / scale
        y1 = (cy - bh / 2.0 - pad_h) / scale
        w_box = bw / scale
        h_box = bh / scale

        cv_boxes = [[float(a), float(b), float(c), float(d)] for a, b, c, d in zip(x1, y1, w_box, h_box)]
        idxs = cv2.dnn.NMSBoxes(cv_boxes, confs.tolist(), conf_thr, iou_thr)
        if len(idxs) > 0:
            for idx in np.array(idxs).ravel():
                bx1 = float(np.clip(x1[idx], 0, orig_w))
                by1 = float(np.clip(y1[idx], 0, orig_h))
                bx2 = float(np.clip(x1[idx] + w_box[idx], 0, orig_w))
                by2 = float(np.clip(y1[idx] + h_box[idx], 0, orig_h))
                cid = int(cls_ids[idx])
                detections.append(
                    {
                        "class_id": cid,
                        "class_name": DEFAULT_CLASS_NAMES.get(cid, f"class_{cid}"),
                        "confidence": round(float(confs[idx]), 4),
                        "bbox_xyxy": [round(bx1, 1), round(by1, 1), round(bx2, 1), round(by2, 1)],
                    }
                )

    annotated = _draw_detections(img_bgr, detections)
    return detections, annotated


def validate_uploaded_xray(image_path: str | Path):
    """Run CXR domain & quality validation before invoking inference."""
    return validate_cxr_image(image_path)


def run_tb_screening(image_path: str | Path) -> PredictionOutcome:
    """Run YOLO TB lesion detection on a validated chest X-ray."""
    backend, model, model_name = _get_model()
    if model is None:
        return PredictionOutcome(
            status="MODEL_UNAVAILABLE",
            confidence=0.0,
            num_detections=0,
            recommendations=RECOMMENDATIONS_BY_STATUS["MODEL_UNAVAILABLE"],
            model_version="unavailable",
        )

    img_path = Path(image_path)
    if backend == "onnx":
        detections, annotated_bytes = _run_onnx(
            model, img_path, settings.TB_IMGSZ, settings.TB_CONF_THRESHOLD, settings.TB_IOU_THRESHOLD
        )
    else:
        results = model.predict(
            source=str(img_path),
            imgsz=settings.TB_IMGSZ,
            conf=settings.TB_CONF_THRESHOLD,
            iou=settings.TB_IOU_THRESHOLD,
            verbose=False,
        )
        res = results[0]
        names = res.names or DEFAULT_CLASS_NAMES
        detections = []
        if res.boxes is not None and len(res.boxes) > 0:
            for box in res.boxes:
                cls_id = int(box.cls.item())
                conf = float(box.conf.item())
                x1, y1, x2, y2 = [round(float(v), 1) for v in box.xyxy[0].tolist()]
                detections.append(
                    {
                        "class_id": cls_id,
                        "class_name": str(names.get(cls_id, f"class_{cls_id}")),
                        "confidence": round(conf, 4),
                        "bbox_xyxy": [x1, y1, x2, y2],
                    }
                )
        plotted_bgr = res.plot(line_width=2, font_size=12)
        ok, buf = cv2.imencode(".png", plotted_bgr)
        annotated_bytes = buf.tobytes() if ok else None

    detections.sort(key=lambda d: d["confidence"], reverse=True)
    active_dets = [d for d in detections if "active" in d["class_name"].lower() or d["class_id"] == 0]
    obsolete_dets = [d for d in detections if "obsolete" in d["class_name"].lower() or d["class_id"] == 1]

    if active_dets:
        status = "ACTIVE_TB_SUSPECTED"
        top_conf = active_dets[0]["confidence"]
    elif obsolete_dets:
        status = "OBSOLETE_TB_SIGN"
        top_conf = obsolete_dets[0]["confidence"]
    else:
        status = "NO_TB_DETECTED"
        top_conf = 0.0

    return PredictionOutcome(
        status=status,
        confidence=top_conf,
        num_detections=len(detections),
        detections=detections,
        recommendations=RECOMMENDATIONS_BY_STATUS[status],
        model_version=model_name,
        annotated_png_bytes=annotated_bytes,
    )


def save_annotated_image(chest_image, png_bytes: bytes | None) -> None:
    if not png_bytes:
        return
    filename = f"annotated_{chest_image.pk}.png"
    chest_image.annotated_image.save(filename, ContentFile(png_bytes), save=True)
