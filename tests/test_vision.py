"""Tests for preprocessing, YOLOX output decoding and the Detector's missing-model behaviour.

The decode tests use a hand-built raw tensor in the real YOLOX layout (no model needed).
Tests marked `needs_model` run the real ONNX file and are skipped if it is not downloaded.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from app import vision
from app.vision import Detector, InferenceError, ModelMissingError

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = vision.load_manifest(ROOT / "models" / "model_manifest.json")
TINY = ROOT / "models" / MANIFEST["models"]["yolox_tiny"]["file"]

needs_model = pytest.mark.skipif(not TINY.exists(), reason="yolox_tiny.onnx not downloaded")


def empty_raw(n=3549):
    raw = np.zeros((1, n, 85), dtype=np.float32)
    raw[:, :, 4:] = 0.0  # objectness and class scores all zero -> nothing detected
    return raw


def put(raw, row, cx_off, cy_off, log_w, log_h, obj, cls_id, cls_score):
    raw[0, row, :4] = [cx_off, cy_off, log_w, log_h]
    raw[0, row, 4] = obj
    raw[0, row, 5 + cls_id] = cls_score


def test_preprocess_letterbox_shape_padding_and_ratio():
    img = np.full((240, 320, 3), 255, dtype=np.uint8)  # 320x240 -> ratio 1.3
    blob, ratio = vision.preprocess(img, 416)
    assert blob.shape == (1, 3, 416, 416) and blob.dtype == np.float32
    assert ratio == pytest.approx(1.3)
    assert blob[0, 0, 0, 0] == 255            # picture is top-left aligned
    assert blob[0, 0, 415, 415] == 114        # grey padding bottom-right
    assert blob.max() <= 255 and blob.min() >= 0  # raw 0-255, no normalisation


def test_decode_known_box_from_stride8_cell():
    raw = empty_raw()
    row = 20 * 52 + 10  # stride-8 grid, cell x=10, y=20
    # centre = (10 + 0.5) * 8 = 84, (20 + 0.5) * 8 = 164 ; size = exp(log 10) * 8 = 80
    put(raw, row, 0.5, 0.5, np.log(10), np.log(10), obj=0.9, cls_id=0, cls_score=0.9)
    dets = vision.decode_yolox(raw, 416, ratio=1.0, orig_w=416, orig_h=416, conf_thr=0.4)
    assert len(dets) == 1
    d = dets[0]
    assert d["label"] == "person" and d["class_id"] == 0
    assert d["confidence"] == pytest.approx(0.81, abs=1e-3)
    assert d["box"] == {"x1": 44.0, "y1": 124.0, "x2": 124.0, "y2": 204.0}


def test_decode_scales_back_to_original_image_size():
    raw = empty_raw()
    row = 20 * 52 + 10
    put(raw, row, 0.5, 0.5, np.log(10), np.log(10), 0.9, 2, 0.9)  # class 2 = car
    # original 832x832 image was letterboxed with ratio 0.5
    d = vision.decode_yolox(raw, 416, ratio=0.5, orig_w=832, orig_h=832)[0]
    assert d["label"] == "car"
    assert d["box"]["x1"] == 88.0 and d["box"]["x2"] == 248.0


def test_decode_stride16_and_stride32_grids():
    raw = empty_raw()
    row16 = 2704 + 5 * 26 + 7             # stride-16 block starts at 52*52
    row32 = 2704 + 676 + 3 * 13 + 4       # stride-32 block starts at 52*52 + 26*26
    put(raw, row16, 0.0, 0.0, np.log(5), np.log(5), 0.9, 15, 0.9)    # cat; centre (112, 80), size 80
    put(raw, row32, 0.0, 0.0, np.log(3), np.log(3), 0.9, 16, 0.9)    # dog; centre (128, 96), size 96
    dets = {d["label"]: d for d in vision.decode_yolox(raw, 416, 1.0, 416, 416)}
    assert dets["cat"]["box"] == {"x1": 72.0, "y1": 40.0, "x2": 152.0, "y2": 120.0}
    assert dets["dog"]["box"] == {"x1": 80.0, "y1": 48.0, "x2": 176.0, "y2": 144.0}


def test_decode_threshold_filters_low_scores():
    raw = empty_raw()
    put(raw, 100, 0.5, 0.5, np.log(4), np.log(4), obj=0.5, cls_id=0, cls_score=0.5)  # score 0.25
    assert vision.decode_yolox(raw, 416, 1.0, 416, 416, conf_thr=0.4) == []
    assert len(vision.decode_yolox(raw, 416, 1.0, 416, 416, conf_thr=0.2)) == 1


def test_decode_nms_removes_duplicates_but_keeps_other_objects():
    raw = empty_raw()
    base = 20 * 52 + 10
    put(raw, base, 0.5, 0.5, np.log(10), np.log(10), 0.9, 0, 0.9)       # person
    put(raw, base + 1, 0.4, 0.5, np.log(10), np.log(10), 0.8, 0, 0.8)   # overlapping person -> suppressed
    put(raw, 40 * 52 + 40, 0.5, 0.5, np.log(6), np.log(6), 0.9, 0, 0.9)  # separate person
    dets = vision.decode_yolox(raw, 416, 1.0, 416, 416, nms_thr=0.45)
    assert len(dets) == 2
    centres = sorted(round((d["box"]["x1"] + d["box"]["x2"]) / 2) for d in dets)
    assert centres == [84, 324]  # the strongest overlapping box and the separate person survive


def test_decode_rejects_wrong_shapes():
    with pytest.raises(InferenceError):
        vision.decode_yolox(np.zeros((1, 100, 85), dtype=np.float32), 416, 1.0, 416, 416)
    with pytest.raises(InferenceError):
        vision.decode_yolox(np.zeros((1, 3549, 84), dtype=np.float32), 416, 1.0, 416, 416)


def test_detector_reports_missing_model_and_never_returns_detections(tmp_path):
    det = Detector(tmp_path, MANIFEST)
    st = det.status()
    assert st["state"] == "missing" and st["ready"] is False
    assert "download_model.py" in st["message"]
    with pytest.raises(ModelMissingError) as exc:
        det.detect(np.zeros((100, 100, 3), dtype=np.uint8))
    assert "download_model.py" in str(exc.value)


def test_detector_rejects_unknown_model_key(tmp_path):
    with pytest.raises(ValueError):
        Detector(tmp_path, MANIFEST, model_key="does_not_exist")


def test_detector_reports_corrupt_model_file(tmp_path):
    (tmp_path / "yolox_tiny.onnx").write_bytes(b"this is not an onnx model")
    det = Detector(tmp_path, MANIFEST)
    assert det.status()["state"] == "error"
    assert "checksum" in det.status()["message"].lower()
    det2 = Detector(tmp_path, MANIFEST, skip_checksum=True)  # without checksum the ONNX parse error is reported
    assert det2.status()["state"] == "error" and "Could not load" in det2.status()["message"]


@needs_model
def test_real_model_loads_and_runs_on_cpu():
    det = Detector(ROOT / "models", MANIFEST)
    assert det.status()["state"] == "ready"
    assert det.status()["providers"][-1] == "CPUExecutionProvider"
    dets, ms = det.detect(np.full((480, 640, 3), 127, dtype=np.uint8))  # blank grey frame
    assert isinstance(dets, list) and ms > 0
    for d in dets:  # whatever is returned must be well-formed
        assert 0 <= d["confidence"] <= 1 and d["box"]["x2"] >= d["box"]["x1"]


def test_manifest_is_valid():
    for key, spec in MANIFEST["models"].items():
        assert spec["license"] == "Apache-2.0"
        assert len(spec["sha256"]) == 64 and spec["url"].startswith("https://")
    assert MANIFEST["default"] in MANIFEST["models"]
    json.dumps(MANIFEST)
