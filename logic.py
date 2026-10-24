"""Position interpretation and cautious descriptions.

Pure functions only (no I/O, no model), so they are easy to test.

Important limits, repeated in the UI:
* A single ordinary camera image does not give reliable physical distance.
* "Nothing detected" never means "the way is safe".
"""
from __future__ import annotations

from typing import Any

# Standard COCO-80 class order used by the YOLOX pretrained weights.
COCO_CLASSES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)

REGIONS = ("left", "center", "right")
_REGION_PRIORITY = {"center": 0, "left": 1, "right": 2}

DISCLAIMER = (
    "PathAware is an experimental aid. It cannot measure distance and cannot "
    "confirm that a path is safe. Do not rely on it for navigation."
)
EMPTY_MESSAGE = (
    "No known objects were detected in this frame. This does not mean the way is clear."
)

_IRREGULAR_PLURALS = {
    "person": "people",
    "knife": "knives",
    "sheep": "sheep",
    "skis": "skis",
    "scissors": "scissors",
    "broccoli": "broccoli",
    "tie": "ties",
}
_WHERE_SPEECH = {"left": "on the left", "center": "ahead", "right": "on the right"}
_WHERE_TEXT = {
    "left": "on the left side of the camera view",
    "center": "in the center of the camera view",
    "right": "on the right side of the camera view",
}


def region_for_x(cx_norm: float) -> str:
    """Return 'left', 'center' or 'right' for a normalised x coordinate (0..1).

    The image is split into equal thirds. Values outside 0..1 are clamped.
    """
    if cx_norm != cx_norm:  # NaN
        raise ValueError("x coordinate is NaN")
    cx = min(1.0, max(0.0, float(cx_norm)))
    if cx < 1 / 3:
        return "left"
    if cx > 2 / 3:
        return "right"
    return "center"


def classify_box(x1: float, y1: float, x2: float, y2: float, img_w: float, img_h: float) -> str:
    """Classify a pixel bounding box by the horizontal position of its centre."""
    if img_w <= 0 or img_h <= 0:
        raise ValueError("image size must be positive")
    if x2 < x1 or y2 < y1:
        raise ValueError("box corners are inverted")
    return region_for_x(((x1 + x2) / 2.0) / img_w)


def _article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def plural(label: str) -> str:
    if label in _IRREGULAR_PLURALS:
        return _IRREGULAR_PLURALS[label]
    last_word = label.split(" ")[-1]
    head = label[: len(label) - len(last_word)]
    if last_word in _IRREGULAR_PLURALS:
        return head + _IRREGULAR_PLURALS[last_word]
    if last_word.endswith(("s", "x", "ch", "sh")):
        return head + last_word + "es"
    if last_word.endswith("y") and last_word[-2:-1] not in "aeiou":
        return head + last_word[:-1] + "ies"
    return head + last_word + "s"


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:] + "."


def enrich_detections(detections: list[dict[str, Any]], img_w: int, img_h: int) -> list[dict[str, Any]]:
    """Add 'region' and normalised box coordinates to raw pixel detections."""
    out: list[dict[str, Any]] = []
    for d in detections:
        x1, y1, x2, y2 = (float(d["box"][k]) for k in ("x1", "y1", "x2", "y2"))
        item = dict(d)
        item["region"] = classify_box(x1, y1, x2, y2, img_w, img_h)
        item["box_norm"] = {
            "x1": round(x1 / img_w, 4),
            "y1": round(y1 / img_h, 4),
            "x2": round(x2 / img_w, 4),
            "y2": round(y2 / img_h, 4),
        }
        out.append(item)
    return out


def analyze(detections: list[dict[str, Any]], img_w: int, img_h: int, max_spoken: int = 3) -> dict[str, Any]:
    """Turn raw detections into regions, cautious descriptions and a speech line.

    Returns a dict with: detections (enriched), regions, descriptions, speech,
    speech_key, message, disclaimer. `speech` is None when nothing was detected
    (we never announce that the way is "clear").
    """
    dets = enrich_detections(detections, img_w, img_h)
    regions: dict[str, list[dict[str, Any]]] = {r: [] for r in REGIONS}
    for d in dets:
        regions[d["region"]].append(d)

    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for d in dets:
        g = groups.setdefault(
            (d["label"], d["region"]),
            {"label": d["label"], "region": d["region"], "count": 0, "best": 0.0},
        )
        g["count"] += 1
        g["best"] = max(g["best"], float(d["confidence"]))
    ordered = sorted(groups.values(), key=lambda g: (_REGION_PRIORITY[g["region"]], -g["best"], g["label"]))

    descriptions: list[str] = []
    spoken: list[str] = []
    for g in ordered:
        pct = round(g["best"] * 100)
        if g["count"] == 1:
            subject = f"{_article(g['label'])} {g['label']} is"
            speech_subject = subject
        else:
            subject = f"{g['count']} {plural(g['label'])} are"
            speech_subject = subject
        descriptions.append(
            _sentence(f"{subject} visible {_WHERE_TEXT[g['region']]} (confidence {pct}%)")
        )
        spoken.append(_sentence(f"{speech_subject} visible {_WHERE_SPEECH[g['region']]}"))

    speech = " ".join(spoken[:max_spoken]) if spoken else None
    speech_key = "|".join(sorted(f"{g['label']}:{g['region']}" for g in ordered))
    return {
        "detections": dets,
        "regions": regions,
        "descriptions": descriptions,
        "speech": speech,
        "speech_key": speech_key,
        "message": None if dets else EMPTY_MESSAGE,
        "disclaimer": DISCLAIMER,
    }
