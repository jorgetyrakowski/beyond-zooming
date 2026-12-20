"""E7 report figures.

  RESTORE_DEVICE=cuda python explore/e7_figures.py
-> results/figures/e7_examples.png: the made-up scene per type: clean, severity 2 and 3, each degraded and restored.
-> results/figures/e7_gain_vs_loss.png: accuracy loss without restoration against the oracle gain, per type.
-> results/figures/e7_confusion.png: true type against the type that design A picks (results/e7/decisions_*.json).
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "explore"))
from src import degrade, restorers  # noqa: E402
from e6_gallery import REPORT_TYPES, detail  # noqa: E402
from make_text_illustration import scene  # noqa: E402

E7 = restorers.restorers_e7.FAMILY_E7
OUT = os.path.join(ROOT, "results", "figures")


def examples(path):
    clean = scene()
    ratio = clean.height / clean.width
    cols = ["clean", "severity 2", "restored", "severity 3", "restored"]
    fig, axes = plt.subplots(len(REPORT_TYPES), 5, figsize=(8.0, 0.3 + 1.6 * ratio * len(REPORT_TYPES)))
    for i, (t, name) in enumerate(REPORT_TYPES):
        tool = E7[degrade.FAMILY[t]]
        panels = [clean]
        for s in (2, 3):
            deg = degrade.apply(clean, t, s, key="illustration")
            panels += [deg, restorers.fit_to(restorers.apply(tool, deg, whole_image=True), clean.size, tool)]
        for j, im in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(detail(im, 0.5))
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(name, fontsize=9)
            if i == 0:
                ax.set_title(cols[j], fontsize=9)
    plt.tight_layout(pad=0.3)
    plt.savefig(path, dpi=200)
    plt.close(fig)
    print("wrote", path)


def acc(path):
    return {r["id"]: r["correct"] for r in map(json.loads, open(path))}


def gain_vs_loss(path):
    tools = {t: E7[degrade.FAMILY[t]] for t, _ in REPORT_TYPES}
    names = dict(REPORT_TYPES)
    series = [("V*, severity 2", "vstar", 2, "#257de0", "o"), ("V*, severity 3", "vstar", 3, "#f47230", "s"),
              ("OCR, severity 2", "mmerw_ocr", 2, "#00b894", "^")]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for label, bench, sev, color, marker in series:
        clean = acc(os.path.join(ROOT, "results", "e6h", f"{bench}__clean__none__deepeyes.jsonl"))
        for k, (t, tool) in enumerate(tools.items()):
            none = acc(os.path.join(ROOT, "results", "e6h", f"{bench}__{t}{sev}__none__deepeyes.jsonl"))
            ora = acc(os.path.join(ROOT, "results", "e7", f"{bench}__{t}{sev}__global-{tool}__deepeyes.jsonl"))
            ids = sorted(set(clean) & set(none) & set(ora))
            loss = (np.mean([clean[i] for i in ids]) - np.mean([none[i] for i in ids])) * 100
            gain = (np.mean([ora[i] for i in ids]) - np.mean([none[i] for i in ids])) * 100
            ax.scatter(loss, gain, s=55, color=color, marker=marker, edgecolor="white", linewidth=1.5, zorder=3,
                       label=label if k == 0 else None)
            if loss > 9:  # label only the spread-out points
                ax.annotate(names[t], (loss, gain), fontsize=8, color="#191919", xytext=(5, -3),
                            textcoords="offset points")
    lim = np.array([-2, 44])
    ax.plot(lim, lim, ls="--", lw=1, color="#9c9c9c", zorder=1)
    ax.text(12.5, 13.6, "gain = loss (full recovery)", fontsize=8, color="#666666", rotation=45,
            rotation_mode="anchor", transform_rotates_text=True)
    ax.axhline(0, lw=0.8, color="#9c9c9c", zorder=1)
    ax.set_xlim(*lim)
    ax.set_ylim(-4, 21)
    ax.set_xlabel("accuracy loss without restoration (points)")
    ax.set_ylabel("oracle gain over no restoration (points)")
    ax.grid(color="#eeeeee", lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)
    print("wrote", path)


def confusion(path):
    from matplotlib.colors import LinearSegmentedColormap
    fams = [None] + [degrade.FAMILY[t] for t, _ in REPORT_TYPES]
    rows = ["clean"] + [n for _, n in REPORT_TYPES]
    cols = ["none"] + [n for _, n in REPORT_TYPES]
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
    panels = [("V*, severity 2", "vstar", 2), ("V*, severity 3", "vstar", 3), ("OCR, severity 2", "mmerw_ocr", 2)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.4))
    for ax, (title, bench, sev) in zip(axes, panels):
        dec = json.load(open(os.path.join(ROOT, "results", "e7", f"decisions_{bench}.json")))
        m = np.zeros((len(rows), len(cols)))
        for i, (t, f) in enumerate(zip(["clean"] + [t for t, _ in REPORT_TYPES], fams)):
            cond = "clean" if t == "clean" else f"{t}{sev}"
            got = [v for k, v in dec.items() if k.split("|")[1] == cond]
            for v in got:
                m[i, fams.index(v)] += 100 / len(got)
        ax.imshow(m, cmap=cmap, vmin=0, vmax=100)
        for i in range(len(rows)):
            for j in range(len(cols)):
                if int(m[i, j] + 0.5) >= 1:
                    ax.text(j, i, f"{int(m[i, j] + 0.5)}", ha="center", va="center", fontsize=9,
                            color="white" if m[i, j] > 55 else "#191919")
        ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right", rotation_mode="anchor", fontsize=9)
        ax.set_yticks(range(len(rows)), rows if ax is axes[0] else [""] * len(rows), fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0].set_ylabel("true type", fontsize=10)
    fig.supxlabel("type that design A picks", fontsize=10)
    plt.tight_layout(pad=0.4)
    plt.savefig(path, dpi=200)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    gain_vs_loss(os.path.join(OUT, "e7_gain_vs_loss.png"))
    confusion(os.path.join(OUT, "e7_confusion.png"))
    if "--skip-examples" not in sys.argv:
        examples(os.path.join(OUT, "e7_examples.png"))
