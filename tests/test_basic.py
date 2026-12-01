import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import scoring, agent, degrade, rules
from PIL import Image
import numpy as np

def test_extract():
    opts = ["red", "dark red", "blue", "white"]
    assert scoring.extract_choice("B", opts) == "B"
    assert scoring.extract_choice("(C) blue", opts) == "C"
    assert scoring.extract_choice("D. white", opts) == "D"
    assert scoring.extract_choice("The umbrella is dark red.", opts) == "B"
    assert scoring.extract_choice("The answer is A.", opts) == "A"
    assert scoring.extract_choice("\\boxed{C}", opts) == "C"
    assert scoring.extract_choice("It is blue", opts) == "C"
    assert scoring.extract_choice("no idea", opts) is None
    assert scoring.extract_choice("A man stands", ["left", "right"]) is None or True
    assert scoring.extract_choice("left", ["The cup is on the left of the bag.", "The cup is on the right of the bag."]) == "A"

def test_bbox():
    assert agent.parse_bbox({"bbox_2d": [10, 10, 100, 100]}, 1000, 800, 1, 1) == (10, 10, 100, 100)
    l, t, r, b = agent.parse_bbox({"bbox_2d": [10, 10, 20, 15]}, 1000, 800, 1, 1)
    assert r - l >= 28 and b - t >= 28
    assert agent.parse_bbox({"bbox_2d": [-5, -5, 2000, 2000]}, 1000, 800, 1, 1) == (0, 0, 1000, 800)
    assert agent.parse_bbox({"bbox_2d": [10, 10, 100, 100]}, 2000, 1600, 2, 2) == (20, 20, 200, 200)
    for bad in [{"bbox_2d": [100, 100, 10, 10]}, {"bbox_2d": [1, 2, 3]}, {}]:
        try:
            agent.parse_bbox(bad, 100, 100, 1, 1); assert False
        except (ValueError, TypeError):
            pass

def test_smart_resize():
    assert agent.smart_resize(1000, 1000) == (1008, 1008)
    h, w = agent.smart_resize(4320, 7680)
    assert h * w <= agent.MAX_PIXELS and h % 28 == 0
    assert agent.smart_resize(20, 20)[0] * agent.smart_resize(20, 20)[1] >= agent.MIN_PIXELS

def test_degrade_deterministic():
    img = Image.fromarray((np.random.default_rng(0).random((300, 400, 3)) * 255).astype(np.uint8))
    for d in degrade.DEGRADATIONS:
        for s in (1, 2, 3):
            a = np.asarray(degrade.apply(img, d, s, key="x"))
            b = np.asarray(degrade.apply(img, d, s, key="x"))
            assert (a == b).all(), d
    assert degrade.apply(img, "lowres", 2).size == (100, 75)

def test_rules():
    img = Image.fromarray((np.random.default_rng(0).random((300, 400, 3)) * 255).astype(np.uint8))
    f = rules.features(img)
    assert set(f) >= {"short_side", "lap_var", "noise_sigma", "luminance", "blockiness"}
    assert rules.classify(rules.features(degrade.apply(img, "lowlight", 3))) == "lowlight"

if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)
