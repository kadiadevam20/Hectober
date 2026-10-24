"""Download a YOLOX ONNX model listed in models/model_manifest.json and verify its SHA-256.

Usage:  python scripts/download_model.py [--model yolox_tiny|yolox_nano] [--force]
Only needs the Python standard library.
"""
import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"


def main() -> int:
    manifest = json.loads((MODELS / "model_manifest.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=manifest["default"], choices=sorted(manifest["models"]))
    parser.add_argument("--force", action="store_true", help="re-download even if the file exists")
    args = parser.parse_args()

    spec = manifest["models"][args.model]
    target = MODELS / spec["file"]
    if target.exists() and not args.force:
        print(f"{target.name} already exists. Use --force to download again.")
        return 0

    print(f"Downloading {spec['url']}\n  License: {spec['license']}  ({spec['license_url']})")
    tmp = target.with_suffix(".part")
    try:
        with urllib.request.urlopen(spec["url"], timeout=60) as resp, open(tmp, "wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while chunk := resp.read(1 << 18):
                out.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / 1e6:.1f} / {total / 1e6:.1f} MB", end="", flush=True)
        print()
    except Exception as e:  # noqa: BLE001
        tmp.unlink(missing_ok=True)
        print(f"Download failed: {e}\nYou can download the file manually from the URL above and put it in the models folder.")
        return 1

    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    if digest != spec["sha256"]:
        tmp.unlink(missing_ok=True)
        print(f"Checksum mismatch!\n  expected {spec['sha256']}\n  got      {digest}\nThe file was discarded.")
        return 1
    tmp.replace(target)
    print(f"OK: saved and verified {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
