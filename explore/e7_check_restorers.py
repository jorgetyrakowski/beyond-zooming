"""E7 step 1: how close each candidate restorer brings a severity-2 image to the clean one, and how fast it is.

  RESTORE_DEVICE=cuda python explore/e7_check_restorers.py [--n 30]   (vLLM must not be running)
Prints PSNR / SSIM against the clean image (before and after restoration) and seconds per image.
Uses the degraded images from explore/e6_export.py (data/e6_degraded).
"""
import argparse
import os
import sys
import time

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "explore"))
from src import data, restorers  # noqa: E402
from e6_export import stem  # noqa: E402

CANDIDATES = {
    "lowlight": ["lowlight_zerodce", "lowlight_gamma", "lowlight_cidnet", "lowlight_cidnet_lol"],
    "overexposure_ev": ["expogamma", "expo_cidnet_sice"],
    "haze_veil": ["dehaze_dcp", "dehaze_deanet"],
    "defocus_blur": ["deblur_defocus"],
    "rain": ["derain_restormer"],
    "snow": ["desnow_onerestore"],
    "underwater": ["underwater_cc"],
}


def score(img, ref):
    """PSNR on the full image, SSIM on a copy whose long side is 1024 px (speed)."""
    a, b = np.asarray(img), np.asarray(ref)
    s = 1024 / max(ref.size)
    size = (round(ref.size[0] * s), round(ref.size[1] * s))
    a2, b2 = np.asarray(img.resize(size, Image.BICUBIC)), np.asarray(ref.resize(size, Image.BICUBIC))
    return peak_signal_noise_ratio(b, a), structural_similarity(b2, a2, channel_axis=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    samples = data.load("vstar")[: a.n]
    print("| type | restorer | PSNR before → after | SSIM before → after | s / image |")
    print("|---|---|---|---|---|")
    for deg, tools in CANDIDATES.items():
        rows = {t: [] for t in ["none"] + tools}
        for x in samples:
            clean = Image.open(x.image_path).convert("RGB")
            img = Image.open(os.path.join(ROOT, "data", "e6_degraded", "vstar", f"{deg}2", stem(x.id) + ".png"))
            rows["none"].append((*score(img, clean), 0.0))
            for t in tools:
                t0 = time.time()
                out = restorers.fit_to(restorers.apply(t, img, whole_image=True), clean.size, t)
                rows[t].append((*score(out, clean), time.time() - t0))
        p0, s0, _ = np.mean(rows["none"], 0)
        for t in tools:
            p, s, dt = np.mean(rows[t][1:] or rows[t], 0)  # first call includes model loading
            print(f"| {deg} | {t} | {p0:.2f} → {p:.2f} | {s0:.3f} → {s:.3f} | {dt:.2f} |", flush=True)


if __name__ == "__main__":
    main()
