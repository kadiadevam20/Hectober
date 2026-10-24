import pytest

from app import logic


def det(label, x1, y1, x2, y2, conf=0.8):
    return {"label": label, "class_id": 0, "confidence": conf, "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2}}


def test_coco_has_80_classes():
    assert len(logic.COCO_CLASSES) == 80
    assert logic.COCO_CLASSES[0] == "person"
    assert logic.COCO_CLASSES[79] == "toothbrush"


@pytest.mark.parametrize(
    "cx,expected",
    [(0.0, "left"), (0.2, "left"), (0.333, "left"), (0.34, "center"), (0.5, "center"),
     (0.66, "center"), (0.67, "right"), (1.0, "right"), (-0.5, "left"), (1.7, "right")],
)
def test_region_for_x(cx, expected):
    assert logic.region_for_x(cx) == expected


def test_region_for_x_rejects_nan():
    with pytest.raises(ValueError):
        logic.region_for_x(float("nan"))


def test_classify_box_uses_center_of_box():
    # 600-wide image: box spanning 100..300 has centre 200 -> exactly 1/3 -> center boundary not exceeded
    assert logic.classify_box(0, 0, 100, 50, 600, 400) == "left"
    assert logic.classify_box(250, 0, 350, 50, 600, 400) == "center"
    assert logic.classify_box(500, 0, 590, 50, 600, 400) == "right"
    # A wide box whose centre is in the middle is "center" even if it spans the whole image
    assert logic.classify_box(0, 0, 600, 400, 600, 400) == "center"


def test_classify_box_validates_input():
    with pytest.raises(ValueError):
        logic.classify_box(0, 0, 10, 10, 0, 100)
    with pytest.raises(ValueError):
        logic.classify_box(50, 0, 10, 10, 100, 100)


def test_analyze_empty_never_claims_safe():
    out = logic.analyze([], 640, 480)
    assert out["detections"] == []
    assert out["speech"] is None  # never announce "clear"
    assert "does not mean the way is clear" in out["message"]
    assert "cannot" in out["disclaimer"].lower()
    # The only mentions of safety/clearness must be negated.
    assert "safe" not in out["message"].lower()
    assert "cannot confirm that a path is safe" in out["disclaimer"]
    assert "all clear" not in (out["message"] + out["disclaimer"]).lower()


def test_analyze_single_person_ahead_matches_spec_example():
    out = logic.analyze([det("person", 250, 50, 390, 400)], 640, 480)
    assert out["speech"] == "A person is visible ahead."
    assert out["detections"][0]["region"] == "center"
    assert [d["label"] for d in out["regions"]["center"]] == ["person"]
    assert out["regions"]["left"] == [] and out["regions"]["right"] == []
    assert out["message"] is None


def test_analyze_orders_center_first_and_limits_speech():
    dets = [
        det("chair", 10, 10, 60, 60, 0.9),      # left
        det("dog", 560, 10, 620, 60, 0.7),      # right
        det("person", 280, 10, 360, 60, 0.6),   # center
        det("bicycle", 20, 100, 70, 150, 0.5),  # left
    ]
    out = logic.analyze(dets, 640, 480, max_spoken=3)
    assert out["speech"].startswith("A person is visible ahead.")
    assert out["speech"].count(".") == 3
    assert len(out["descriptions"]) == 4  # descriptions are not truncated
    assert "confidence 60%" in out["descriptions"][0]


def test_analyze_groups_counts_and_plurals():
    dets = [det("person", 10, 10, 50, 100), det("person", 60, 10, 100, 100)]
    out = logic.analyze(dets, 640, 480)
    assert out["speech"] == "2 people are visible on the left."
    assert out["speech_key"] == "person:left"


def test_article_and_plurals():
    assert logic.analyze([det("umbrella", 280, 0, 360, 50)], 640, 480)["speech"] == "An umbrella is visible ahead."
    assert logic.plural("bus") == "buses"
    assert logic.plural("knife") == "knives"
    assert logic.plural("baseball bat") == "baseball bats"
    assert logic.plural("potted plant") == "potted plants"
    assert logic.plural("person") == "people"


def test_enrich_adds_normalised_boxes():
    out = logic.enrich_detections([det("cat", 64, 48, 320, 240)], 640, 480)[0]
    assert out["box_norm"] == {"x1": 0.1, "y1": 0.1, "x2": 0.5, "y2": 0.5}
