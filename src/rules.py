"""No-reference quality features of a crop + a rule-based trigger / degradation classifier (point 3).
Thresholds are fitted on a calibration split (see analyze/calibrate_rules) and stored in a json."""
import json

import cv2
import numpy as np
from skimage.restoration import estimate_sigma


def features(img):
    a = np.asarray(img.convert("RGB"))
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = g.shape
    lap = float(cv2.Laplacian(g, cv2.CV_32F).var())
    sigma = float(estimate_sigma(g / 255.0, channel_axis=None)) * 255.0
    lum = float(g.mean() / 255.0)
    # JPEG blockiness: mean abs jump across 8-px block borders vs. inside blocks
    dh = np.abs(np.diff(g, axis=1))
    dv = np.abs(np.diff(g, axis=0))
    # crops are not aligned with the 8x8 JPEG grid of the full image -> take the best of the 8 phases
    def block_ratio(d, axis):
        n = d.shape[axis]
        if n <= 16:
            return 1.0
        prof = d.mean(axis=1 - axis)                       # mean jump per column (axis=1) / row (axis=0)
        phase = np.array([prof[p::8].mean() for p in range(8)])
        best = int(phase.argmax())
        return float(phase[best] / (np.delete(phase, best).mean() + 1e-6))
    bh = block_ratio(dh, 1)
    bv = block_ratio(dv, 0)
    # gradient energy normalised by noise, a crude sharpness measure robust to noise
    return {"short_side": int(min(h, w)), "pixels": int(h * w), "lap_var": lap, "noise_sigma": sigma,
            "luminance": lum, "blockiness": float((bh + bv) / 2)}


DEFAULT_RULES = {
    "short_side_max": 112,     # crop smaller than this -> low resolution
    "noise_sigma_min": 8.0,    # estimated noise sigma (0..255) above -> noise
    "luminance_max": 0.18,     # mean luminance below -> low light
    "blockiness_min": 1.6,     # border/inner gradient ratio above -> jpeg
    "lap_var_max": 30.0,       # laplacian variance below -> blur
}


def classify(feat, rules=DEFAULT_RULES):
    """Return the degradation family the rules detect on a crop ('clean' = do not restore).
    Order matters: checks run from most to least specific."""
    if feat["luminance"] < rules["luminance_max"]:
        return "lowlight"
    if feat["noise_sigma"] > rules["noise_sigma_min"]:
        return "noise"
    if feat["blockiness"] > rules["blockiness_min"]:
        return "jpeg"
    if feat["short_side"] < rules["short_side_max"]:
        return "lowres"
    if feat["lap_var"] < rules["lap_var_max"]:
        return "blur"
    return "clean"


def load_rules(path):
    if path is None:
        return DEFAULT_RULES
    with open(path) as f:
        return {**DEFAULT_RULES, **json.load(f)}
