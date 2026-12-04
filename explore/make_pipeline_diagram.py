"""Diagram of the DeepEyes loop and where we restore (crop vs whole image) or plug in an oracle.
Colors match results/figures/o_ocr_summary.png (crop restorer blue, whole image orange, perfect crop aqua,
right place yellow).

    python explore/make_pipeline_diagram.py      # writes results/figures/pipeline.png
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "figures", "pipeline.png")
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GRAY, TEXT, TEXT2 = "#9c9c9c", "#191919", "#666666"
W, H = 2.3, 0.78  # box size


def box(ax, x, y, title, sub=None, color=GRAY, dashed=False):
    ax.add_patch(FancyBboxPatch((x - W / 2, y - H / 2), W, H, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="white", ec=color, lw=2, ls=(0, (4, 3)) if dashed else "-"))
    ax.text(x, y + (0.12 if sub else 0), title, ha="center", va="center", fontsize=10, color=TEXT)
    if sub:
        ax.text(x, y - 0.17, sub, ha="center", va="center", fontsize=8, color=TEXT2)


def arrow(ax, a, b, color=GRAY, dashed=False, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, lw=1.6, color=color,
                                 ls=(0, (4, 3)) if dashed else "-", connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=2, shrinkB=2))


def main():
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.set_xlim(-0.1, 12.3)
    ax.set_ylim(0.2, 3.1)
    ax.axis("off")
    top, low = 2.6, 0.75
    box(ax, 1.2, top, "degraded image")
    box(ax, 4.0, top, "restore whole image?", "comparison", ORANGE)
    box(ax, 6.8, top, "DeepEyes thinks")
    box(ax, 9.6, top, "answer")
    box(ax, 5.4, low, "zoom tool", "crops a region")
    box(ax, 8.2, low, "restore the crop?", "the proposal", BLUE)
    box(ax, 2.6, low, "oracle: right place", "box from the clean image", YELLOW, dashed=True)
    box(ax, 11.0, low, "oracle: perfect crop", "region of the clean image", AQUA, dashed=True)
    for x in (1.2, 4.0, 6.8):
        arrow(ax, (x + W / 2, top), (x + 2.8 - W / 2, top))
    arrow(ax, (6.4, top - H / 2), (5.6, low + H / 2))                 # think -> zoom
    arrow(ax, (5.4 + W / 2, low), (8.2 - W / 2, low))                 # zoom -> restore crop
    arrow(ax, (8.0, low + H / 2), (7.2, top - H / 2))                 # restored crop -> back to the model
    arrow(ax, (2.6 + W / 2, low), (5.4 - W / 2, low), YELLOW, dashed=True)
    arrow(ax, (11.0 - W / 2, low), (8.2 + W / 2, low), AQUA, dashed=True)
    ax.text(6.8, 1.62, "repeat", ha="center", va="center", fontsize=8, color=TEXT2)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=150, bbox_inches="tight")
    print("wrote", os.path.relpath(OUT, ROOT))


if __name__ == "__main__":
    main()
