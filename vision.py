"""Object detection with a pretrained YOLOX ONNX model (Apache-2.0).

The official YOLOX ONNX files output *raw* grid predictions, shape (1, 3549, 85)
for a 416x416 input:
    [cx_offset, cy_offset, log_w, log_h, objectness, 80 class scores]
Objectness and class scores are already sigmoid-ed. Centres and sizes must be
decoded using the grid cell position and the stride (8, 16, 32). This module
implements that decoding, class-aware NMS and the matching preprocessing
(letterbox to 416x416, grey padding 114, BGR order, 0-255 float, no mean/std).

If the model file is missing, the detector reports that honestly and never
returns fake detections.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .logic import COCO_CLASSES

STRIDES = (8, 16, 32)
MAX_DETECTIONS = 50
AGNOSTIC_IOU = 0.85  # boxes overlapping more than this are treated as the same object


class ModelError(Exception):
    code = "model_error"


class ModelMissingError(ModelError):
    code = "model_missing"


class ModelLoadError(ModelError):
    code = "model_load_failed"


class InferenceError(ModelError):
    code = "inference_failed"


# --------------------------------------------------------------------------- manifest
def load_manifest(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "models" not in data or "default" not in data:
        raise ValueError(f"Invalid model manifest: {path}")
    return data


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- pre/post-processing
def preprocess(img_bgr: np.ndarray, size: int) -> tuple[np.ndarray, float]:
    """Letterbox to size x size (top-left aligned, pad value 114). Returns (blob, ratio)."""
    h, w = img_bgr.shape[:2]
    ratio = min(size / h, size / w)
    new_w = max(1, min(size, int(w * ratio)))
    new_h = max(1, min(size, int(h * ratio)))
    resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[:new_h, :new_w] = resized
    blob = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None].astype(np.float32))
    return blob, ratio


def _grids_and_strides(size: int, strides: tuple[int, ...] = STRIDES) -> tuple[np.ndarray, np.ndarray]:
    grids, expanded = [], []
    for s in strides:
        n = size // s
        xv, yv = np.meshgrid(np.arange(n), np.arange(n))
        g = np.stack((xv, yv), axis=2).reshape(-1, 2)
        grids.append(g)
        expanded.append(np.full((g.shape[0], 1), s))
    return np.concatenate(grids).astype(np.float32), np.concatenate(expanded).astype(np.float32)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    """Plain numpy non-maximum suppression. Boxes are x1,y1,x2,y2."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return keep


def decode_yolox(
    raw: np.ndarray,
    input_size: int,
    ratio: float,
    orig_w: int,
    orig_h: int,
    conf_thr: float = 0.4,
    nms_thr: float = 0.45,
) -> list[dict[str, Any]]:
    """Decode raw YOLOX output (1, N, 85) or (N, 85) into detections in original-image pixels."""
    arr = np.asarray(raw)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[1] != 5 + len(COCO_CLASSES):
        raise InferenceError(
            f"Unexpected model output shape {tuple(np.asarray(raw).shape)}; expected (1, N, {5 + len(COCO_CLASSES)})."
        )
    grids, strides = _grids_and_strides(input_size)
    if arr.shape[0] != grids.shape[0]:
        raise InferenceError(
            f"Model output has {arr.shape[0]} predictions but a {input_size}px YOLOX model should give {grids.shape[0]}."
        )
    out = arr.astype(np.float32, copy=True)
    out[:, :2] = (out[:, :2] + grids) * strides
    out[:, 2:4] = np.exp(np.clip(out[:, 2:4], -20.0, 20.0)) * strides

    class_scores = out[:, 5:]
    cls_ids = class_scores.argmax(axis=1)
    scores = out[:, 4] * class_scores[np.arange(out.shape[0]), cls_ids]
    mask = scores >= conf_thr
    if not mask.any():
        return []
    out, cls_ids, scores = out[mask], cls_ids[mask], scores[mask]

    cx, cy, w, h = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1) / ratio
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, orig_w)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, orig_h)
    valid = ((boxes[:, 2] - boxes[:, 0]) >= 1.0) & ((boxes[:, 3] - boxes[:, 1]) >= 1.0)
    boxes, cls_ids, scores = boxes[valid], cls_ids[valid], scores[valid]
    if len(boxes) == 0:
        return []

    # Class-aware NMS: shift each class far apart so boxes of different classes never overlap.
    offset = cls_ids.astype(np.float32)[:, None] * (max(orig_w, orig_h) + 1.0)
    keep = nms(boxes + offset, scores, nms_thr)
    # Second pass: the same object is sometimes labelled as two similar classes
    # (e.g. cat and dog). Drop the weaker box when two boxes almost coincide.
    keep_arr = np.array(keep, dtype=int)
    keep = [int(keep_arr[j]) for j in nms(boxes[keep_arr], scores[keep_arr], AGNOSTIC_IOU)][:MAX_DETECTIONS]

    detections = []
    for i in keep:
        x1, y1, x2, y2 = (float(v) for v in boxes[i])
        detections.append(
            {
                "label": COCO_CLASSES[int(cls_ids[i])],
                "class_id": int(cls_ids[i]),
                "confidence": round(float(scores[i]), 4),
                "box": {"x1": round(x1, 1), "y1": round(y1, 1), "x2": round(x2, 1), "y2": round(y2, 1)},
            }
        )
    return detections


# --------------------------------------------------------------------------- detector
class Detector:
    """Wraps an ONNX Runtime session. Loads lazily and re-checks for a newly added model file."""

    def __init__(
        self,
        model_dir: Path,
        manifest: dict[str, Any],
        model_key: str | None = None,
        conf_thr: float = 0.4,
        nms_thr: float = 0.45,
        use_gpu: bool = False,
        skip_checksum: bool = False,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.manifest = manifest
        self.model_key = model_key or manifest["default"]
        if self.model_key not in manifest["models"]:
            raise ValueError(
                f"Unknown model '{self.model_key}'. Choose one of: {', '.join(manifest['models'])}"
            )
        self.spec = manifest["models"][self.model_key]
        self.path = self.model_dir / self.spec["file"]
        self.input_size = int(self.spec["input_size"])
        self.conf_thr = conf_thr
        self.nms_thr = nms_thr
        self.use_gpu = use_gpu
        self.skip_checksum = skip_checksum
        self._session = None
        self._input_name = ""
        self._providers: list[str] = []
        self._state = "not_loaded"
        self._message = "Model not loaded yet."
        self.load()

    # ---- state
    def status(self) -> dict[str, Any]:
        return {
            "state": self._state,  # ready | missing | error | not_loaded
            "ready": self._state == "ready",
            "message": self._message,
            "model": self.model_key,
            "file": str(self.path.name),
            "license": self.spec.get("license"),
            "input_size": self.input_size,
            "providers": self._providers,
        }

    @property
    def ready(self) -> bool:
        return self._state == "ready"

    def download_hint(self) -> str:
        return (
            f"Model file '{self.path.name}' was not found in '{self.model_dir}'. "
            f"Run:  python scripts/download_model.py --model {self.model_key}"
        )

    # ---- loading
    def load(self) -> None:
        if not self.path.is_file():
            self._session = None
            self._state = "missing"
            self._message = self.download_hint()
            return
        try:
            import onnxruntime as ort  # imported here so the server can still start without it

            if not self.skip_checksum and self.spec.get("sha256"):
                actual = sha256_file(self.path)
                if actual != self.spec["sha256"]:
                    raise ModelLoadError(
                        "The model file does not match the expected SHA-256 checksum. "
                        "It may be corrupt or a different file. Re-download it with "
                        f"python scripts/download_model.py --model {self.model_key} --force"
                    )
            available = ort.get_available_providers()
            providers = ["CPUExecutionProvider"]
            if self.use_gpu and "CUDAExecutionProvider" in available:
                providers.insert(0, "CUDAExecutionProvider")
            session = ort.InferenceSession(str(self.path), providers=providers)
            inp = session.get_inputs()[0]
            shape = list(inp.shape)
            if len(shape) != 4 or shape[1] != 3 or (isinstance(shape[2], int) and shape[2] != self.input_size):
                raise ModelLoadError(
                    f"Model input shape {shape} does not match the expected [1, 3, {self.input_size}, {self.input_size}]."
                )
            self._session = session
            self._input_name = inp.name
            self._providers = session.get_providers()
            # Warm-up doubles as a real check that the model runs.
            dummy = np.zeros((1, 3, self.input_size, self.input_size), dtype=np.float32)
            session.run(None, {self._input_name: dummy})
            self._state = "ready"
            self._message = f"Model '{self.model_key}' loaded ({', '.join(self._providers)})."
        except ModelError as e:
            self._session = None
            self._state = "error"
            self._message = str(e)
        except Exception as e:  # noqa: BLE001 - report any load problem clearly
            self._session = None
            self._state = "error"
            self._message = f"Could not load the model: {type(e).__name__}: {e}"

    # ---- inference
    def detect(self, img_bgr: np.ndarray) -> tuple[list[dict[str, Any]], float]:
        """Run detection. Returns (detections in pixel coordinates, inference_ms)."""
        if self._state == "missing" or self._state == "not_loaded":
            self.load()  # picks up a model file that was added after start-up
        if self._state == "missing":
            raise ModelMissingError(self.download_hint())
        if self._state != "ready" or self._session is None:
            raise ModelLoadError(self._message)
        if not isinstance(img_bgr, np.ndarray) or img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
            raise InferenceError("Expected a 3-channel colour image.")
        h, w = img_bgr.shape[:2]
        try:
            start = time.perf_counter()
            blob, ratio = preprocess(img_bgr, self.input_size)
            raw = self._session.run(None, {self._input_name: blob})[0]
            detections = decode_yolox(raw, self.input_size, ratio, w, h, self.conf_thr, self.nms_thr)
            elapsed = (time.perf_counter() - start) * 1000.0
        except ModelError:
            raise
        except Exception as e:  # noqa: BLE001
            raise InferenceError(f"Inference failed: {type(e).__name__}: {e}") from e
        return detections, round(elapsed, 1)
