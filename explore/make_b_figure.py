"""Figure for B3 / B3 at severity 1 (composed policies on the mixed OCR text set, 3000 pairs per severity):
left, pooled accuracy minus the oracle per policy at severity 2 vs 1; right, blurred images the model calls
sharp and what deblurring them would still give. Writes results/figures/b3_severity.png (CPU only).

    python explore/make_b_figure.py
"""
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "explore"))
import b3_mixed as M  # noqa: E402

T = 800  # size threshold of data/rules_size_ocr.json
POLS = [("never", "never"), ("always bicubic", "always bicubic"), (f"size rule <{T} -> bicubic", "size rule only"),
        ("image rules (E3) -> bicubic / deblur", "image rules (E3)"), ("model only (yn -> deblur)", "model only (yn)"),
        (f"hybrid <{T}: bicubic, else yn -> deblur", "hybrid (size rule + yn)"), ("always deblur", "always deblur")]
ORACLE = "oracle (bicubic / deblur)"
C2, C1, INK, MUTED = "#1f3b5c", "#d9822b", "#222222", "#666666"


def stats(sev):
    M.configure(sev)
    D = M.Data()
    P = M.policies(D, T)
    pooled = lambda r: 100 * np.mean(list(r["correct"].values()))  # noqa: E731
    o = pooled(M.evaluate(D, P[ORACLE]))
    gaps = {k: pooled(M.evaluate(D, P[k])) - o for k, _ in POLS}
    flag = [i for i in D.ids if D.yn(M.BL, i)]
    miss = [i for i in D.ids if not D.yn(M.BL, i)]
    acc = lambda ids, tool: 100 * np.mean([D.answer(M.BL, i, tool)[0] for i in ids])  # noqa: E731
    return gaps, len(flag), len(miss), acc(miss, "none"), acc(miss, "deblur_motion")


def main():
    S = {s: stats(s) for s in (2, 1)}
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.9), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axs[0]
    for y, (k, lab) in enumerate(POLS):
        g2, g1 = S[2][0][k], S[1][0][k]
        ax.plot([g2, g1], [y, y], color="#cccccc", lw=2, zorder=1)
        ax.scatter([g2], [y], s=60, color=C2, marker="o", zorder=3, edgecolor="white", linewidth=1.5)
        ax.scatter([g1], [y], s=60, color=C1, marker="s", zorder=3, edgecolor="white", linewidth=1.5)
        if lab in ("hybrid (size rule + yn)", "always deblur", "model only (yn)"):
            for g, dy in ((g2, -0.32), (g1, 0.42)):
                ax.text(g, y + dy, f"{g:+.1f}", ha="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(POLS)))
    ax.set_yticklabels([lab for _, lab in POLS], fontsize=9)
    ax.axvline(0, color=MUTED, lw=1)
    ax.text(0.15, -0.55, "oracle", fontsize=8.5, color=MUTED, va="center")
    ax.set_xlim(-10, 1.2)
    ax.set_ylim(len(POLS) - 0.2, -0.9)
    ax.set_xlabel("pooled accuracy minus oracle (points; bicubic / deblur)")
    ax.scatter([], [], s=60, color=C2, marker="o", label="severity 2 (lowres x4, blur 2)")
    ax.scatter([], [], s=60, color=C1, marker="s", label="severity 1 (lowres x2, blur 1)")
    ax.legend(loc="center left", bbox_to_anchor=(0, 0.40), fontsize=8.3, frameon=False)
    ax.set_title("Distance to the oracle, mixed text set (n=3000 per severity)", fontsize=10.5)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", alpha=.25)
    ax.tick_params(axis="y", length=0)

    ax = axs[1]
    rows = [(2, "motion blur 2", C2), (1, "motion blur 1", C1)]
    for y, (s, lab, c) in enumerate(rows):
        _, nf, nm, none, restored = S[s]
        ax.barh(y, nf / 10, color=c, height=0.5)
        ax.barh(y, nm / 10, left=nf / 10 + 0.3, color=c, alpha=.35, height=0.5, hatch="///", edgecolor="white")
        ax.text(nf / 20, y, f"model: blurry {nf / 10:.0f}%", ha="center", va="center", color="white", fontsize=8.5)
        wide = nm > 200
        ax.text(nf / 10 + nm / 20 + 0.3 if wide else 101.5, y,
                f"calls sharp {nm / 10:.0f}%\n{none:.0f} → {restored:.0f} if deblurred",
                ha="center" if wide else "left", va="center", fontsize=8, color=INK)
    ax.set_yticks([0, 1])
    ax.set_yticklabels([r[1] for r in rows], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 125)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("% of blurred images")
    ax.set_title(f"Blurred images the model calls sharp: {S[2][2] / 10:.0f}% → {S[1][2] / 10:.0f}%, still fixable",
                 fontsize=10.5)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    out = os.path.join(ROOT, "results", "figures", "b3_severity.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=130)
    print("wrote", os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main()
