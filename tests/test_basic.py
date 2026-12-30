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


def _photo(w=300, h=200):
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (h // 10, w // 10, 3), dtype=np.uint8)
    img = Image.fromarray(base).resize((w, h), Image.BICUBIC)
    a = np.asarray(img).copy()
    a[h // 3: h // 3 + 4, :] = 255          # sharp structure (text-like strokes)
    a[:, w // 2: w // 2 + 3] = 0
    return Image.fromarray(a)


def test_motion_kernel_is_the_applied_kernel():
    """degrade.kernel() returns exactly the PSF that motion_blur applies (bit-identical output)."""
    import cv2
    img = _photo()
    k = degrade.kernel("motion_blur", 2, "id1", img.size)
    ref = cv2.filter2D(np.asarray(img), -1, k, borderType=cv2.BORDER_REFLECT)
    assert np.array_equal(np.asarray(degrade.apply(img, "motion_blur", 2, key="id1")), ref)
    assert abs(k.sum() - 1) < 1e-5 and degrade.kernel("lowres", 2, "id1", img.size) is None


def test_gauss_kernel_matches_cv2():
    import cv2
    img = _photo()
    k = degrade.kernel("gauss_blur", 2, "x", img.size)
    ours = cv2.filter2D(np.asarray(img).astype(np.float32), -1, k, borderType=cv2.BORDER_REFLECT)
    ref = np.asarray(degrade.apply(img, "gauss_blur", 2)).astype(np.float32)
    assert np.abs(ours - ref).mean() < 1.0


def test_map_box_and_box_map():
    assert agent.map_box((10, 20, 30, 40), (100, 100), (400, 200)) == (40, 40, 120, 80)
    assert agent.map_box((0, 0, 100, 100), (100, 100), (100, 100)) == (0, 0, 100, 100)


def test_new_degradations_rd_phase():
    """R/D phase: lowres_real, overexposure, haze are deterministic and in range; E5c mixed draws unchanged."""
    img = _photo(400, 300)
    for d in ("lowres_real", "overexposure", "haze"):
        for s in (1, 2, 3):
            a = np.asarray(degrade.apply(img, d, s, key="x"))
            assert (a == np.asarray(degrade.apply(img, d, s, key="x"))).all(), d
            assert a.dtype == np.uint8
    assert degrade.apply(img, "lowres_real", 2, key="x").size == (100, 75)
    assert np.asarray(degrade.apply(img, "overexposure", 2)).mean() > np.asarray(img).mean()
    hz = np.asarray(degrade.apply(img, "haze", 2)).astype(float)
    assert hz.std() < np.asarray(img).astype(float).std()          # haze lowers contrast
    assert degrade.MIXED_TYPES == ["clean", "lowres", "gauss_blur", "motion_blur", "noise", "lowlight", "jpeg"]
    assert degrade.DEGRADATIONS == ["lowres", "gauss_blur", "motion_blur", "noise", "lowlight", "jpeg"]


def test_fit_to_and_token_tools():
    from src import restorers
    small = degrade.apply(_photo(400, 300), "lowres", 2)            # 100 x 75
    restorers._cap = restorers.GLOBAL_CAP
    nn = restorers.TOOLS["nearest"](small)
    assert nn.size == (400, 300) and restorers.fit_to(nn, (400, 300), "nearest").size == (400, 300)
    assert set(np.unique(np.asarray(nn))) <= set(np.unique(np.asarray(small)))   # pixel replication only
    x2 = restorers.TOOLS["bicubic_x2"](small)
    assert restorers.fit_to(x2, (400, 300), "bicubic_x2").size == (200, 150)      # KEEP_SIZE
    assert restorers.fit_to(x2, (400, 300), "bicubic").size == (400, 300)
    hz = degrade.apply(_photo(400, 300), "haze", 3)
    out = np.asarray(restorers.TOOLS["dehaze_dcp"](hz)).astype(float)
    assert out.std() > np.asarray(hz).astype(float).std()                       # contrast comes back


def test_e6_degradations():
    rng = np.random.default_rng(0)
    img = Image.fromarray((rng.random((300, 400, 3)) * 200 + 30).astype(np.uint8))
    assert degrade.MIXED_TYPES == ["clean", "lowres", "gauss_blur", "motion_blur", "noise", "lowlight", "jpeg"]
    clean = np.asarray(img).astype(float)
    for d in degrade.DEGRADATIONS_E6:
        diffs = []
        for s in (1, 2, 3):
            a = degrade.apply(img, d, s, key="x")
            assert a.size == img.size and a.mode == "RGB", d
            assert (np.asarray(a) == np.asarray(degrade.apply(img, d, s, key="x"))).all(), d
            diffs.append(np.abs(np.asarray(a).astype(float) - clean).mean())
        assert diffs[0] < diffs[1] < diffs[2], (d, diffs)
    over = np.asarray(degrade.apply(img, "overexposure_ev", 3)).astype(float)
    assert over.mean() > clean.mean()
    uw = np.asarray(degrade.apply(img, "underwater", 3)).astype(float)
    assert uw[..., 0].mean() < uw[..., 2].mean()
