# PathAware MVP — Test Report

Build date: 2026-10-24. Everything below was run in an **Anthropic cloud Linux sandbox** (Python 3.13, CPU only):
fastapi 0.162.0, uvicorn 0.54.0, onnxruntime 1.29.0, opencv 5.0.0, numpy 2.5.3.
It was **not** run on Windows 11, on your RTX 3050, or with a real phone.

## 1. Actually executed

| # | What | Result |
|---|---|---|
| 1 | `python -m compileall app scripts tests` (also repeated on a fresh extraction of the ZIP) | Passed |
| 2 | `pytest` — 47 tests: 20 in `test_logic.py`, 12 in `test_vision.py`, 15 in `test_api.py` (run on the project and again on the extracted ZIP) | **47 passed** |
| 3 | `node --check app/static/app.js` | Syntax OK |
| 4 | **Real model inference** on a real photo (768×576 sample with a dog, bicycle, car) through `scripts/check_model.py` | Worked. Bicycle 0.89 (center), car 0.70 (right), "cat" 0.56 (left) with YOLOX-Tiny. Boxes landed where the objects are. See accuracy note below |
| 5 | Same photo with YOLOX-Nano | dog 0.86 (left), bicycle 0.80, car 0.80 |
| 6 | CPU speed in the sandbox (not your laptop): Tiny ≈ 45–55 ms per frame after warm-up (≈140 ms for the first request), Nano ≈ 14 ms | Measured; your laptop will differ |
| 7 | Live server on `http://127.0.0.1:8000`: `/api/health`, `/`, `/camera`, `POST /api/detect` with the real model, `/api/latest/frame`, garbage upload rejected | Worked |
| 8 | **LAN mode without a certificate** | Server refuses to start (exit code 2) with a clear message |
| 9 | `scripts/make_cert.py`, then server with `PATHAWARE_ALLOW_LAN=1` + certificate; `curl` with only `phone-trust.crt` as trusted CA; `curl` without it | Trusted request succeeded and real detection worked over HTTPS; the untrusted request failed with certificate error (curl exit 60), which is the behaviour a phone shows before the CA is installed |
| 10 | Server started with the model file **removed** | `/api/health` reports `model.state = "missing"`; `/api/detect` returns HTTP 503 `model_missing` with the download command; no detections returned |
| 11 | `scripts/download_model.py` downloading `yolox_tiny.onnx` from the official GitHub release while the server was running | Downloaded, SHA-256 matched, and the running server started detecting without a restart |
| 12 | **`app.js` executed in jsdom** (a simulated browser, *not* a real one) against the live server with a stubbed camera/canvas — 25 checks across `index.html` and `camera.html`: health/model badges, requests the rear camera (`facingMode: environment`), captures and uploads frames, real detections rendered into Left/Center/Right lists and descriptions, inference badge, voice announces "A bicycle is visible ahead…", cooldown prevents repeats, Stop releases the camera, "Watch Phone Feed" mirrors the latest frame | All 25 passed. This script is not included in the ZIP |

### What the 47 pytest tests cover
* **Health endpoint**, pages and static files served, security headers, localhost-only default binding.
* **Invalid image requests**: empty body, wrong Content-Type, non-image bytes, PNG labelled as JPEG, corrupt JPEG, too-small image, oversize upload (413), wrong HTTP method.
* **Position classification**: thirds boundaries, out-of-range values, NaN, wide boxes classified by centre, input validation.
* **Detection output handling**: YOLOX decoding verified against hand-computed boxes for the stride-8/16/32 grids, scaling back to the original image size, confidence threshold, NMS, wrong output shapes; descriptions, plurals, speech ("A person is visible ahead."), empty result never claims safety.
* **Missing / corrupt model**: missing file → clear message and HTTP 503, checksum mismatch, unparsable file, unknown model name.
* **Error handling**: inference failure → 500 with message, model load error → 503, unexpected exception → generic 500 that leaks nothing.
* **Real-model tests** (skipped automatically if the weights are absent): the real ONNX model loads on CPU and runs through HTTP on a blank image. These check that it runs and returns well-formed output, **not** accuracy.

The API tests use a clearly named `FakeDetector` test double to check request handling and response structure. It exists only in `tests/`; the application never fabricates detections.

## 2. Written but NOT verified

* **A real phone camera.** Nothing here has used a physical smartphone, a real mobile browser, `getUserMedia`, or the actual rear camera selection (`facingMode: environment` is requested and was only checked in the simulation).
* **Windows 11 / PowerShell / VS Code** instructions (written from standard behaviour, not run on Windows). Includes the Windows Firewall prompt and `ipconfig` steps.
* **Installing `phone-trust.crt` on Android and iPhone** and whether those browsers then accept the certificate and allow the camera. The certificate itself is correct for `curl`/OpenSSL; the phone-side menus vary by brand and OS version, and the iOS steps in particular are from general knowledge.
* **A real browser rendering**: layout, the bounding-box drawing on a real canvas, overlay alignment with `object-fit: contain`, and dark/light themes. (The sandbox could not download a headless browser.) The Content-Security-Policy was only exercised against the server headers, not enforced by a real browser, so a CSP console error is possible.
* **Speech output**: that `speechSynthesis` actually produces audible speech on your devices (the simulation only confirms the right text is passed to it).
* **Performance on your laptop** and **GPU use** (`onnxruntime-gpu` / CUDA path is unexecuted and optional).
* **Real-world accuracy.** One photo is not an evaluation. YOLOX-Tiny called the dog a "cat" (0.56) in the sample while Nano got it right, so expect mistakes either way. COCO models do not know stairs, kerbs, potholes, glass doors, open drains or most real obstacles for a walking user.
* Long-running behaviour (hours), many simultaneous clients, and Wi-Fi packet loss.

## 3. Known limitations (by design for the MVP)
* Positions are "where the object appears in the picture", not distances or walking paths. No distance is estimated.
* No authentication. LAN mode is for a trusted home network only.
* The server processes one frame at a time per request; the page sends the next frame only after the previous reply, so slow laptops simply get a lower frame rate.
* Certificates last 90 days and are tied to the laptop's IP; rerun `make_cert.py` if the IP changes.

## 4. First things for you to check (in this order)
1. `python -m pytest -q` shows 47 passed on your PC.
2. `python scripts/check_model.py <photo>` lists the right objects.
3. `python -m app.main`, open http://127.0.0.1:8000, **Start Camera** (laptop webcam) shows boxes.
4. Phone steps from `PathAware_Quickstart.md` Part 2. Report back exactly which step fails and the message shown.
