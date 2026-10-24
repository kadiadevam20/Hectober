"""Run the real detector on one image file and print what it finds (no server needed).

Usage:  python scripts/check_model.py path\\to\\photo.jpg [--model yolox_nano]
Use a photo that clearly contains a person, chair, car, etc. to confirm the model works on your PC.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from app.config import Settings  # noqa: E402
from app.logic import analyze  # noqa: E402
from app.vision import Detector, load_manifest  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--model", default=None)
    parser.add_argument("--save", help="optional path to save an annotated copy")
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        print(f"Could not read image: {args.image}")
        return 1
    s = Settings.from_env()
    det = Detector(s.model_dir, load_manifest(ROOT / "models" / "model_manifest.json"),
                   args.model or s.model_key or None, s.conf_threshold, s.nms_threshold, s.use_gpu, s.skip_checksum)
    print("Model status:", det.status()["state"], "-", det.status()["message"])
    if not det.ready:
        return 2
    det.detect(img)  # first run is slower
    dets, ms = det.detect(img)
    h, w = img.shape[:2]
    result = analyze(dets, w, h)
    print(f"Image {w}x{h}, inference {ms} ms, {len(dets)} detection(s)")
    for d in result["detections"]:
        b = d["box"]
        print(f"  {d['label']:<14} {d['confidence']:.2f}  {d['region']:<6} box=({b['x1']:.0f},{b['y1']:.0f},{b['x2']:.0f},{b['y2']:.0f})")
        if args.save:
            cv2.rectangle(img, (int(b["x1"]), int(b["y1"])), (int(b["x2"]), int(b["y2"])), (0, 255, 0), 2)
            cv2.putText(img, f"{d['label']} {d['confidence']:.2f}", (int(b["x1"]), max(15, int(b["y1"]) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    for line in result["descriptions"]:
        print("  -", line)
    print("  speech:", result["speech"])
    if args.save:
        cv2.imwrite(args.save, img)
        print("Saved", args.save)
    return 0


if __name__ == "__main__":
    sys.exit(main())
