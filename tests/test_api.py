"""HTTP API tests.

Most tests inject a *test double* detector (clearly named Fake...) so we can check the
server's request validation, response structure and error handling. Tests that use the
real Detector are marked in their names (`real_`). The fakes are never used by the app.
"""
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.vision import Detector, InferenceError, ModelLoadError, load_manifest

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = load_manifest(ROOT / "models" / "model_manifest.json")


def jpeg_bytes(w=320, h=240, color=(40, 80, 160)):
    img = np.full((h, w, 3), color, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def png_bytes(w=64, h=64):
    ok, buf = cv2.imencode(".png", np.zeros((h, w, 3), dtype=np.uint8))
    return buf.tobytes()


class FakeDetector:
    """Test double: returns a fixed, known detection list."""

    def __init__(self, dets=None, error=None):
        self._dets, self._error = dets or [], error

    def status(self):
        return {"state": "ready", "ready": True, "message": "fake", "model": "fake", "providers": []}

    def detect(self, img):
        if self._error:
            raise self._error
        return self._dets, 12.5


def client_with(detector, **settings):
    return TestClient(create_app(Settings(**settings), detector))


PERSON = {"label": "person", "class_id": 0, "confidence": 0.91, "box": {"x1": 120.0, "y1": 20.0, "x2": 200.0, "y2": 220.0}}


def test_health_endpoint():
    r = client_with(FakeDetector()).get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["app"] == "PathAware"
    assert body["model"]["state"] == "ready"
    assert body["lan_access"] is False and body["https"] is False
    assert r.headers["cache-control"] == "no-store"


def test_pages_and_static_files_are_served_with_security_headers():
    c = client_with(FakeDetector())
    for path in ("/", "/camera", "/static/app.js", "/static/style.css"):
        assert c.get(path).status_code == 200, path
    r = c.get("/")
    assert "text/html" in r.headers["content-type"]
    assert "script-src 'self'" in r.headers["content-security-policy"]
    assert r.headers["x-content-type-options"] == "nosniff"


def test_default_settings_bind_to_localhost_only():
    assert Settings().host == "127.0.0.1"
    assert Settings(allow_lan=True).host == "0.0.0.0"


def test_detect_returns_structured_result_from_detector():
    c = client_with(FakeDetector([PERSON]))
    r = c.post("/api/detect", content=jpeg_bytes(), headers={"Content-Type": "image/jpeg"})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["image"] == {"width": 320, "height": 240}
    assert body["inference_ms"] == 12.5
    d = body["detections"][0]
    assert d["label"] == "person" and d["confidence"] == 0.91 and d["region"] == "center"
    assert d["box_norm"]["x1"] == pytest.approx(0.375)
    assert body["speech"] == "A person is visible ahead."
    assert body["regions"]["center"][0]["label"] == "person"
    assert "cannot" in body["disclaimer"].lower()


def test_detect_with_no_objects_does_not_claim_safe():
    r = client_with(FakeDetector([])).post("/api/detect", content=jpeg_bytes(), headers={"Content-Type": "image/jpeg"})
    body = r.json()
    assert r.status_code == 200 and body["detections"] == [] and body["speech"] is None
    assert "does not mean the way is clear" in body["message"]


def test_detect_accepts_png():
    r = client_with(FakeDetector()).post("/api/detect", content=png_bytes(), headers={"Content-Type": "image/png"})
    assert r.status_code == 200


def test_invalid_requests_are_rejected_with_clear_errors():
    c = client_with(FakeDetector(), max_upload_bytes=50_000)
    jpg = {"Content-Type": "image/jpeg"}

    r = c.post("/api/detect", content=b"", headers=jpg)
    assert r.status_code == 400 and r.json()["error"]["code"] == "empty_body"

    r = c.post("/api/detect", content=b"hello world", headers={"Content-Type": "text/plain"})
    assert r.status_code == 415 and r.json()["error"]["code"] == "unsupported_media_type"

    r = c.post("/api/detect", content=b"not an image at all", headers=jpg)
    assert r.status_code == 415 and r.json()["error"]["code"] == "content_mismatch"

    r = c.post("/api/detect", content=png_bytes(), headers=jpg)  # PNG data labelled as JPEG
    assert r.status_code == 415 and r.json()["error"]["code"] == "content_mismatch"

    r = c.post("/api/detect", content=b"\xff\xd8\xff" + b"\x00" * 100, headers=jpg)  # right magic, corrupt body
    assert r.status_code == 400 and r.json()["error"]["code"] == "undecodable_image"

    r = c.post("/api/detect", content=jpeg_bytes(8, 8), headers=jpg)
    assert r.status_code == 400 and r.json()["error"]["code"] == "bad_dimensions"

    r = c.post("/api/detect", content=b"\xff\xd8\xff" + b"\x00" * 60_000, headers=jpg)
    assert r.status_code == 413 and r.json()["error"]["code"] == "too_large"

    assert c.get("/api/detect").status_code == 405


def test_missing_model_gives_clear_503_and_no_fake_detections(tmp_path):
    detector = Detector(tmp_path, MANIFEST)  # real Detector, empty model folder
    c = client_with(detector)
    h = c.get("/api/health").json()
    assert h["status"] == "ok" and h["model"]["state"] == "missing"
    r = c.post("/api/detect", content=jpeg_bytes(), headers={"Content-Type": "image/jpeg"})
    assert r.status_code == 503
    err = r.json()
    assert err["ok"] is False and err["error"]["code"] == "model_missing"
    assert "download_model.py" in err["error"]["message"]
    assert "detections" not in err


def test_inference_failure_returns_500_with_message():
    c = client_with(FakeDetector(error=InferenceError("Inference failed: boom")))
    r = c.post("/api/detect", content=jpeg_bytes(), headers={"Content-Type": "image/jpeg"})
    assert r.status_code == 500
    assert r.json()["error"] == {"code": "inference_failed", "message": "Inference failed: boom"}


def test_model_load_error_returns_503():
    c = client_with(FakeDetector(error=ModelLoadError("Model checksum mismatch")))
    r = c.post("/api/detect", content=jpeg_bytes(), headers={"Content-Type": "image/jpeg"})
    assert r.status_code == 503 and r.json()["error"]["code"] == "model_load_failed"


def test_unexpected_exception_does_not_leak_details():
    c = client_with(FakeDetector(error=RuntimeError("secret internal path /etc/x")))
    r = c.post("/api/detect", content=jpeg_bytes(), headers={"Content-Type": "image/jpeg"})
    assert r.status_code == 500
    assert r.json()["error"]["code"] == "internal_error"
    assert "secret" not in r.text


def test_latest_frame_relay_for_dashboard():
    c = client_with(FakeDetector([PERSON]))
    assert c.get("/api/latest").json() == {"seq": 0, "has_frame": False, "result": None}
    assert c.get("/api/latest/frame").status_code == 404
    data = jpeg_bytes()
    c.post("/api/detect", content=data, headers={"Content-Type": "image/jpeg"})
    latest = c.get("/api/latest").json()
    assert latest["seq"] == 1 and latest["has_frame"] and latest["result"]["detections"][0]["label"] == "person"
    frame = c.get("/api/latest/frame")
    assert frame.status_code == 200 and frame.content == data and frame.headers["content-type"] == "image/jpeg"


def test_failed_requests_do_not_replace_latest_frame():
    c = client_with(FakeDetector(error=InferenceError("x")))
    c.post("/api/detect", content=jpeg_bytes(), headers={"Content-Type": "image/jpeg"})
    assert c.get("/api/latest").json()["has_frame"] is False


def test_client_config_endpoint_uses_settings():
    body = client_with(FakeDetector(), capture_fps=3.0, capture_width=480).get("/api/config").json()
    assert body["capture_fps"] == 3.0 and body["capture_width"] == 480


TINY = ROOT / "models" / MANIFEST["models"]["yolox_tiny"]["file"]


@pytest.mark.skipif(not TINY.exists(), reason="yolox_tiny.onnx not downloaded")
def test_real_model_end_to_end_through_http_on_blank_image():
    c = client_with(Detector(ROOT / "models", MANIFEST))
    r = c.post("/api/detect", content=jpeg_bytes(640, 480, (127, 127, 127)), headers={"Content-Type": "image/jpeg"})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] and body["model"] == "yolox_tiny" and body["inference_ms"] > 0
