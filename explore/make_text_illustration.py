"""Illustration of what the zoom crop looks like on degraded text, built from a SYNTHETIC scene (no benchmark
image, so it can be published). A made-up sign is rendered into a 1600x1000 image, the whole image is degraded
with src/degrade.py exactly as in the runs (severity 2), the sign region is cropped (what the zoom tool returns),
and that crop is restored with the restorer used in O2. Restorers run on the CPU (vLLM may hold the GPU).

    python explore/make_text_illustration.py      # writes results/figures/text_illustration.png
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("RESTORE_DEVICE", "cpu")
from src import degrade, restorers  # noqa: E402

OUT = os.path.join(ROOT, "results", "figures", "text_illustration.png")
W, H = 1600, 1000
SIGN = (620, 420, 960, 540)  # l, t, r, b of the sign = the zoom box
ROWS = [("low resolution x4", "lowres", "sr_swinir", "SwinIR"),
        ("motion blur", "motion_blur", "deblur_motion", "Restormer"),
        ("defocus blur", "gauss_blur", "deblur_defocus", "Restormer")]
TEXT, TEXT2 = "#191919", "#666666"


def font(size, bold=False):
    for name in (["DejaVuSans-Bold.ttf"] if bold else []) + ["DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(name, size)  # PIL searches the system font directories
        except OSError:
            pass
    return ImageFont.load_default(size)


def scene():
    """A street-like background with a shop sign; text sizes are typical of MME-RealWorld OCR questions."""
    rng = np.random.default_rng(0)
    img = Image.new("RGB", (W, H), (182, 176, 166))
    d = ImageDraw.Draw(img)
    for i in range(0, W, 160):  # facade panels
        c = tuple(int(v) for v in rng.integers(140, 200, 3))
        d.rectangle([i, 0, i + 150, H], fill=c)
    for x, y in rng.integers(0, [W, H], (40, 2)):  # windows / clutter
        d.rectangle([x, y, x + 70, y + 50], fill=tuple(int(v) for v in rng.integers(60, 120, 3)))
    l, t, r, b = SIGN
    d.rectangle([l, t, r, b], fill=(24, 54, 92))
    d.rectangle([l + 6, t + 6, r - 6, b - 6], outline=(235, 235, 220), width=2)
    d.text((l + 18, t + 14), "HARBOR CAFE", font=font(34, bold=True), fill=(250, 245, 230))
    d.text((l + 18, t + 60), "Tel. 0491 336 820", font=font(20), fill=(250, 245, 230))
    d.text((l + 18, t + 88), "Open 7:30 - 21:00", font=font(15), fill=(220, 220, 205))
    return img


def crop_box(img):
    """The sign box mapped to the size of `img` (low resolution changes the image size)."""
    sx, sy = img.width / W, img.height / H
    l, t, r, b = SIGN
    return round(l * sx), round(t * sy), round(r * sx), round(b * sy)


def main():
    clean = scene()
    key = "illustration"
    view = (SIGN[2] - SIGN[0], SIGN[3] - SIGN[1])
    cols = ["clean image", "degraded (what the zoom returns)", "crop restored"]
    fig, axes = plt.subplots(len(ROWS), 3, figsize=(10.5, 1.45 * len(ROWS) + 0.4))
    for i, (label, deg, tool, tname) in enumerate(ROWS):
        bad = degrade.apply(clean, deg, 2, key=key)
        crop = bad.crop(crop_box(bad))
        fixed = restorers.apply(tool, crop)
        panels = [clean.crop(SIGN), crop.resize(view, Image.NEAREST), fixed.resize(view, Image.LANCZOS)]
        for j, p in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(p)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(cols[j], fontsize=10, color=TEXT)
        axes[i, 0].set_ylabel(label, fontsize=10, color=TEXT, rotation=0, ha="right", va="center", labelpad=8)
        axes[i, 2].text(1.02, 0.5, tname, transform=axes[i, 2].transAxes, fontsize=9, color=TEXT2, va="center")
        print(f"{label}: degraded crop {crop.size} -> restored {fixed.size}", flush=True)
    fig.suptitle("Synthetic sign, whole image degraded at severity 2 (as in the runs), zoom crop on the sign",
                 fontsize=10, color=TEXT2, y=1.0)
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=150, bbox_inches="tight")
    print("wrote", os.path.relpath(OUT, ROOT))


if __name__ == "__main__":
    main()
