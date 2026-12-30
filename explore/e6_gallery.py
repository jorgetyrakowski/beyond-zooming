"""E6 step 1: gallery of every new degradation x severity, for tuning the parameters by eye.

  python explore/e6_gallery.py            -> results/figures/e6_gallery_<bench>.png (whole images + a detail crop)
  python explore/e6_gallery.py --report   -> results/figures/e6_examples.png (synthetic scene, 7 types x 3 severities)
The galleries show benchmark images, so they stay local (dataset licences). The report figure uses the made-up scene.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "explore"))
from src import data, degrade  # noqa: E402
from make_text_illustration import scene  # noqa: E402

TYPES = ["clean"] + degrade.DEGRADATIONS_E6 + ["lowlight", "gauss_blur"]


def detail(img, frac=0.25):
    """Centre crop at native resolution: shows what a zoom would see."""
    w, h = img.size
    cw, ch = int(w * frac), int(h * frac)
    return img.crop(((w - cw) // 2, (h - ch) // 2, (w + cw) // 2, (h + ch) // 2))


def gallery(samples, path):
    rows = [(t, s) for t in TYPES for s in ([0] if t == "clean" else [1, 2, 3])]
    fig, axes = plt.subplots(len(rows), 2 * len(samples), figsize=(4.2 * len(samples), 1.9 * len(rows)))
    for j, smp in enumerate(samples):
        clean = Image.open(smp.image_path).convert("RGB")
        for i, (t, s) in enumerate(rows):
            img = degrade.apply(clean, t, s, key=smp.id)
            for k, im in enumerate((img, detail(img))):
                ax = axes[i, 2 * j + k]
                ax.imshow(im)
                ax.set_xticks([])
                ax.set_yticks([])
                if j == 0 and k == 0:
                    ax.set_ylabel(f"{t} {s}" if s else t, fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close(fig)
    print("wrote", path)


REPORT_TYPES = [("lowlight", "low light"), ("overexposure_ev", "overexposure"), ("defocus_blur", "defocus blur"),
                ("haze_veil", "haze"), ("rain", "rain"), ("snow", "snow"), ("underwater", "underwater")]


def report_grid(clean, key, path):
    """Compact figure for the report: a half-size centre crop, clean then severity 1-3 per type."""
    ratio = clean.height / clean.width
    fig, axes = plt.subplots(len(REPORT_TYPES), 4, figsize=(7.2, 0.3 + 1.75 * ratio * len(REPORT_TYPES)))
    for i, (t, name) in enumerate(REPORT_TYPES):
        for j, s in enumerate((0, 1, 2, 3)):
            ax = axes[i, j]
            ax.imshow(detail(clean if s == 0 else degrade.apply(clean, t, s, key=key), 0.5))
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(name, fontsize=9)
            if i == 0:
                ax.set_title("clean" if s == 0 else f"severity {s}", fontsize=9)
    plt.tight_layout(pad=0.3)
    plt.savefig(path, dpi=200)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    out = os.path.join(ROOT, "results", "figures")
    os.makedirs(out, exist_ok=True)
    if "--report" in sys.argv:
        report_grid(scene(), "illustration", os.path.join(out, "e6_examples.png"))
        sys.exit()
    v = data.load("vstar")
    gallery([v[0], v[60], v[150]], os.path.join(out, "e6_gallery_vstar.png"))
    o = data.load_mmerw_ocr(n=300)
    gallery([o[0], o[61], o[200]], os.path.join(out, "e6_gallery_mmerw_ocr.png"))
