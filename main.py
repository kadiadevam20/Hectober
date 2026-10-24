"""PathAware FastAPI server.

Run:  python -m app.main
Dashboard: http://127.0.0.1:8000     Phone camera page: /camera
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from . import __version__
from .config import ROOT, Settings
from .logic import analyze
from .vision import Detector, InferenceError, ModelError, ModelMissingError, load_manifest

STATIC_DIR = Path(__file__).resolve().parent / "static"
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}
MIN_SIDE, MAX_SIDE = 16, 4096

CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; "
    "img-src 'self' blob: data:; media-src 'self' blob:; connect-src 'self'; "
    "object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
)


def error_response(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"ok": False, "error": {"code": code, "message": message}})


def sniff_type(data: bytes) -> str | None:
    """Identify the real image type from magic bytes (do not trust the header alone)."""
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def create_app(settings: Settings | None = None, detector: Any | None = None) -> FastAPI:
    """App factory. `detector` can be injected (tests do this); otherwise the real one is built."""
    settings = settings or Settings.from_env()
    if detector is None:
        manifest = load_manifest(ROOT / "models" / "model_manifest.json")
        detector = Detector(
            model_dir=settings.model_dir,
            manifest=manifest,
            model_key=settings.model_key or None,
            conf_thr=settings.conf_threshold,
            nms_thr=settings.nms_threshold,
            use_gpu=settings.use_gpu,
            skip_checksum=settings.skip_checksum,
        )

    app = FastAPI(title="PathAware", version=__version__, docs_url=None, redoc_url=None)
    app.state.settings = settings
    app.state.detector = detector
    app.state.latest = {"seq": 0, "frame": None, "result": None}
    lock = threading.Lock()

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "camera=(self), microphone=(), geolocation=()"
        response.headers["Content-Security-Policy"] = CSP
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    # ------------------------------------------------------------------ pages
    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/camera", include_in_schema=False)
    def camera_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "camera.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    # ------------------------------------------------------------------ API
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "app": "PathAware",
            "version": __version__,
            "model": detector.status(),
            "https": settings.https,
            "lan_access": settings.allow_lan,
        }

    @app.get("/api/config")
    def client_config() -> dict[str, Any]:
        return {
            "capture_fps": settings.capture_fps,
            "capture_width": settings.capture_width,
            "jpeg_quality": settings.jpeg_quality,
            "voice_cooldown_s": settings.voice_cooldown_s,
            "max_upload_bytes": settings.max_upload_bytes,
        }

    @app.post("/api/detect")
    async def detect(request: Request) -> JSONResponse:
        """Body = one raw image (JPEG/PNG/WebP). Header Content-Type must match."""
        ctype = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
        if ctype not in ALLOWED_TYPES:
            return error_response(
                415, "unsupported_media_type",
                f"Content-Type must be one of {', '.join(sorted(ALLOWED_TYPES))}; got '{ctype or 'none'}'.",
            )
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > settings.max_upload_bytes:
            return error_response(413, "too_large", f"Image larger than {settings.max_upload_bytes // 1024} KB.")

        chunks, total = [], 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > settings.max_upload_bytes:
                return error_response(413, "too_large", f"Image larger than {settings.max_upload_bytes // 1024} KB.")
            chunks.append(chunk)
        data = b"".join(chunks)
        if not data:
            return error_response(400, "empty_body", "The request body is empty. Send one image as the raw body.")

        real_type = sniff_type(data)
        if real_type is None or real_type != ctype:
            return error_response(
                415, "content_mismatch",
                "The data is not a valid JPEG, PNG or WebP image, or does not match the Content-Type header.",
            )
        img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return error_response(400, "undecodable_image", "The image could not be decoded (file may be corrupt).")
        h, w = img.shape[:2]
        if min(h, w) < MIN_SIDE or max(h, w) > MAX_SIDE:
            return error_response(
                400, "bad_dimensions",
                f"Image is {w}x{h}; each side must be between {MIN_SIDE} and {MAX_SIDE} pixels.",
            )

        try:
            detections, ms = await run_in_threadpool(detector.detect, img)
        except ModelMissingError as e:
            return error_response(503, e.code, str(e))
        except InferenceError as e:
            return error_response(500, e.code, str(e))
        except ModelError as e:
            return error_response(503, e.code, str(e))
        except Exception as e:  # noqa: BLE001 - never leak a stack trace to the client
            print(f"[PathAware] Unexpected error: {type(e).__name__}: {e}", file=sys.stderr)
            return error_response(500, "internal_error", "Unexpected server error during detection.")

        analysis = analyze(detections, w, h)
        result = {
            "ok": True,
            "image": {"width": w, "height": h},
            "inference_ms": ms,
            "model": detector.status()["model"],
            **analysis,
        }
        # Keep only the newest frame in memory (never written to disk) so the laptop
        # dashboard can display what the phone is sending.
        with lock:
            app.state.latest = {"seq": app.state.latest["seq"] + 1, "frame": data, "frame_type": real_type, "result": result}
        return JSONResponse(result)

    @app.get("/api/latest")
    def latest() -> dict[str, Any]:
        with lock:
            cur = app.state.latest
            return {"seq": cur["seq"], "has_frame": cur["frame"] is not None, "result": cur["result"]}

    @app.get("/api/latest/frame")
    def latest_frame() -> Response:
        with lock:
            cur = app.state.latest
            frame, ftype = cur["frame"], cur.get("frame_type", "image/jpeg")
        if frame is None:
            return error_response(404, "no_frame", "No frame has been received yet.")
        return Response(content=frame, media_type=ftype)

    return app


app = create_app()


def main() -> None:
    import uvicorn

    s = Settings.from_env()
    cert, key = Path(s.ssl_certfile), Path(s.ssl_keyfile)
    if s.https and not (cert.is_file() and key.is_file()):
        print("ERROR: PATHAWARE_SSL_CERT / PATHAWARE_SSL_KEY point to files that do not exist.\n"
              "Create them with:  python scripts/make_cert.py", file=sys.stderr)
        sys.exit(2)
    if s.allow_lan and not s.https:
        print("ERROR: LAN access needs HTTPS (phone browsers block the camera on plain http:// LAN pages,\n"
              "and frames would travel unencrypted). Run:  python scripts/make_cert.py  and follow the Quickstart.",
              file=sys.stderr)
        sys.exit(2)

    scheme = "https" if s.https else "http"
    print(f"\nPathAware {__version__}")
    print(f"  Dashboard (this laptop): {scheme}://127.0.0.1:{s.port}")
    if s.allow_lan:
        print("  LAN ACCESS IS ON: anyone on your Wi-Fi who can reach this port can send/see camera frames.")
        print(f"  Phone camera page: {scheme}://<your-laptop-LAN-IP>:{s.port}/camera  (see Quickstart)")
    else:
        print("  Bound to localhost only (LAN access is off).")
    print(f"  Model: {app.state.detector.status()['message']}\n")

    uvicorn.run(
        app,
        host=s.host,
        port=s.port,
        ssl_certfile=s.ssl_certfile or None,
        ssl_keyfile=s.ssl_keyfile or None,
        log_level="info",
    )


if __name__ == "__main__":
    main()
