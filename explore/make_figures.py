"""Figures for the report, built from results/summary.json (run `python analyze.py --write` first).

    python explore/make_figures.py            # writes results/figures/*.png
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import scoring  # noqa: E402

OUT = os.path.join(ROOT, "results", "figures")
# categorical slots in fixed order (validated reference palette), neutral gray for the baseline
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
GRAY, TEXT, TEXT2, GRID = "#9c9c9c", "#191919", "#666666", "#e6e6e6"
DEG_LABEL = {"lowres": "low resolution", "gauss_blur": "defocus blur", "motion_blur": "motion blur",
             "noise": "noise", "lowlight": "low light", "jpeg": "JPEG"}

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight"})


CHANCE = {"vstar": 34.9, "hr4k": 25.0, "mmerw_ocr": 20.0}   # V*: mix of 2- and 4-option questions; HR-Bench: 4 options


def table():
    with open(os.path.join(ROOT, "results", "summary.json")) as f:
        rows = json.load(f)
    return {(r["tag"], r["bench"], r["degradation"], r["policy"]): r for r in rows}


def get(t, tag, bench, deg, pol):
    return t.get((tag, bench, deg, pol))


def fig_e1(t, bench="vstar"):
    """Accuracy vs severity for each degradation (DeepEyes, zoom only)."""
    clean = get(t, "e0", bench, "clean", "none") or get(t, "e1", bench, "clean", "none")
    if clean is None:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4))
    colors = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN]
    ends = []
    for c, d in zip(colors, DEG_LABEL):
        pts = [(0, clean["acc"])] + [(s, r["acc"]) for s in (1, 2, 3)
                                     if (r := get(t, "e1", bench, f"{d}{s}", "none"))]
        if len(pts) < 2:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=c, lw=2, marker="o", ms=5, mec="white", mew=1.5, label=DEG_LABEL[d],
                ls="-" if len(pts) == 4 else (0, (4, 2)))   # dashed: only severity 2 was run
        ends.append([ys[-1], DEG_LABEL[d], xs[-1]])
    ends.sort()
    for x_end in {e[2] for e in ends}:              # push end labels apart so they never collide
        grp = [e for e in ends if e[2] == x_end]
        for i in range(1, len(grp)):
            grp[i][0] = max(grp[i][0], grp[i - 1][0] + 4)
    for y, name, x_end in ends:
        ax.annotate(name, (x_end, y), xytext=(8, 0), textcoords="offset points", va="center", color=TEXT,
                    fontsize=9)
    chance = CHANCE.get(bench)
    if chance:
        ax.axhline(chance, color=GRAY, lw=1, ls="--")
        ax.annotate("chance", (0, chance), xytext=(2, 3), textcoords="offset points", color=TEXT2, fontsize=8)
    ax.set_xticks([0, 1, 2, 3], ["clean", "1", "2", "3"])
    ax.set_xlabel("severity")
    ax.set_ylabel("accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.15, 3.9)
    name = {"vstar": "V*", "mmerw_ocr": "MME-RealWorld OCR", "hr4k": "HR-Bench 4K"}.get(bench, bench)
    ax.set_title(f"E1. DeepEyes under degradation ({name})", loc="left", color=TEXT)
    if len(ends) > 1:                             # a single series is named by its direct label
        ax.legend(loc="lower left", fontsize=8, ncol=2)
    fig.savefig(os.path.join(OUT, f"e1_severity_{bench}.png"))
    plt.close(fig)


def fig_e2(t):
    """Crop restoration (real restorer and perfect clean crop) vs whole-image restoration, severity 2."""
    groups = [("lowres2", "forced-sr_esrgan", "global-sr_esrgan")] + \
             [(f"{d}2", "oracle", "global-oracle") for d in ("gauss_blur", "motion_blur", "noise", "lowlight", "jpeg")]
    labels, vals = [], []
    for deg, crop, glob in groups:
        base = get(t, "e1", "vstar", deg, "none")
        c, g = get(t, "e2", "vstar", deg, crop), get(t, "e2", "vstar", deg, glob)
        ceil = get(t, "e2b", "vstar", deg, "clean_crop")
        if not (base and c and g and ceil):
            continue
        labels.append(DEG_LABEL[deg[:-1]].replace(" ", "\n"))
        vals.append((base["acc"], c["acc"], ceil["acc"], g["acc"]))
    if not vals:
        return
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    w = 0.2
    series = [("no restoration", GRAY), ("restore the zoomed crop", BLUE),
              ("perfect crop (clean original)", AQUA), ("restore the whole image first", ORANGE)]
    for k, (name, col) in enumerate(series):
        xs = [i + (k - 1.5) * (w + 0.015) for i in range(len(vals))]
        ax.bar(xs, [v[k] for v in vals], width=w, color=col, label=name, edgecolor="white", linewidth=1)
        if k == 3:
            for x, v in zip(xs, vals):
                ax.annotate(f"{v[3] - v[0]:+.0f}", (x, v[3]), xytext=(0, 3), textcoords="offset points",
                            ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(vals)), labels)
    ax.set_ylabel("accuracy (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.set_title("E2. Where to restore (V*, severity 2, matched restorer)", loc="left", color=TEXT)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8)
    fig.savefig(os.path.join(OUT, "e2_crop_vs_global.png"))
    plt.close(fig)


def fig_e2_ocr(t):
    """MME-RealWorld OCR, low resolution: GAN super-resolution vs the bicubic control, crop vs whole image."""
    series = [("none", "e1", "no restoration", GRAY), ("forced-sr_esrgan", "e2", "Real-ESRGAN on the zoomed crop", BLUE),
              ("clean_crop", "e2b", "perfect crop (clean original)", AQUA),
              ("global-sr_esrgan", "e2", "Real-ESRGAN on the whole image", ORANGE),
              ("global-bicubic", "e2", "bicubic upsample of the whole image", YELLOW)]
    degs = [d for d in ("lowres2", "lowres3") if get(t, "e1", "mmerw_ocr", d, "none")]
    if not degs:
        return
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    w = 0.16
    for k, (pol, tag, name, col) in enumerate(series):
        pts = [(i + (k - 2) * (w + 0.012), r["acc"]) for i, d in enumerate(degs)
               if (r := get(t, tag, "mmerw_ocr", d, pol))]
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.bar(xs, ys, width=w, color=col, label=name, edgecolor="white", linewidth=1)
        if pol == "global-bicubic":
            for x, y, d in zip(xs, ys, degs):
                base = get(t, "e1", "mmerw_ocr", d, "none")["acc"]
                ax.annotate(f"{y - base:+.0f}", (x, y), xytext=(0, 3), textcoords="offset points",
                            ha="center", fontsize=8, color=TEXT)
    clean = get(t, "e1", "mmerw_ocr", "clean", "none") or get(t, "e0", "mmerw_ocr", "clean", "none")
    if clean:
        ax.axhline(clean["acc"], color=GRAY, lw=1, ls="--")
        ax.annotate(f"clean {clean['acc']:.1f}", (len(degs) - 0.5, clean["acc"]), xytext=(0, 3),
                    textcoords="offset points", ha="right", color=TEXT2, fontsize=8)
    ax.set_xticks(range(len(degs)), [{"lowres2": "low resolution x4", "lowres3": "low resolution x8"}[d] for d in degs])
    ax.set_ylabel("accuracy (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.set_title("E2. Low-resolution text (MME-RealWorld OCR, n=1000)", loc="left", color=TEXT)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8)
    fig.savefig(os.path.join(OUT, "e2_ocr_lowres.png"))
    plt.close(fig)


def _acc_file(tag, cond):
    """Accuracy (%) straight from a result file (the OCR-phase tags are not in summary.json)."""
    p = os.path.join(ROOT, "results", tag, f"mmerw_ocr__{cond}__deepeyes.jsonl")
    if not os.path.exists(p):
        return None
    rs = [json.loads(line) for line in open(p)]
    return 100 * sum(r["correct"] for r in rs) / len(rs) if len(rs) >= 1000 else None


def fig_o_ocr():
    """OCR phase summary: the realistic restorer on the crop vs on the whole image, against the two oracles."""
    degs = [("lowres2", "low resolution x4", "sr_swinir", "SwinIR"),
            ("motion_blur2", "motion blur", "deblur_motion", "Restormer"),
            ("gauss_blur2", "defocus blur", "deblur_defocus", "Restormer")]
    series = [("none", "no restoration", GRAY, lambda d, t: ("e1", f"{d}__none")),
              ("crop", "restorer on the zoomed crop", BLUE, lambda d, t: ("o2", f"{d}__forced-{t}")),
              ("perfect", "perfect crop (oracle)", AQUA,
               lambda d, t: ("e2b" if d.startswith("lowres") else "o1", f"{d}__clean_crop")),
              ("place", "perfect crop at the right place (oracle)", YELLOW,
               lambda d, t: ("o4", f"{d}__clean_crop+box-e1clean")),
              ("global", "restorer on the whole image", ORANGE, lambda d, t: ("o2", f"{d}__global-{t}"))]
    fig, ax = plt.subplots(figsize=(8.2, 4.1))
    w = 0.15
    for k, (key, name, col, src) in enumerate(series):
        pts = []
        for i, (d, _, tool, _) in enumerate(degs):
            acc = _acc_file(*src(d, tool))
            if acc is not None:
                pts.append((i + (k - 2) * (w + 0.012), acc, d))
        if not pts:
            continue
        xs, ys, ds = zip(*pts)
        ax.bar(xs, ys, width=w, color=col, label=name, edgecolor="white", linewidth=1)
        if key in ("crop", "global"):
            for x, y, d in zip(xs, ys, ds):
                base = _acc_file("e1", f"{d}__none")
                ax.annotate(f"{y - base:+.0f}", (x, y), xytext=(0, 3), textcoords="offset points",
                            ha="center", fontsize=8, color=TEXT)
    clean = _acc_file("e1", "clean__none")
    if clean:
        ax.axhline(clean, color=GRAY, lw=1, ls="--")
        ax.annotate(f"clean image {clean:.1f}", (1, clean), xycoords=("axes fraction", "data"), xytext=(0, 3),
                    textcoords="offset points", ha="right", color=TEXT2, fontsize=8)
    ax.set_xticks(range(len(degs)), [f"{lab}\n({name})" for _, lab, _, name in degs])
    ax.set_ylabel("accuracy (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.set_title("OCR phase. Restoring the crop vs the whole image (MME-RealWorld OCR, n=1000)", loc="left",
                 color=TEXT)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8)
    fig.savefig(os.path.join(OUT, "o_ocr_summary.png"))
    plt.close(fig)


def _acc_tokens(tag, cond):
    """(accuracy %, CI low, CI high, median visual tokens) of a finished MME-RealWorld OCR run, or None."""
    p = os.path.join(ROOT, "results", tag, f"mmerw_ocr__{cond}__deepeyes.jsonl")
    if not os.path.exists(p):
        return None
    rs = [json.loads(line) for line in open(p)]
    if len(rs) < 1000:
        return None
    acc, lo, hi = (100 * v for v in scoring.bootstrap_ci([bool(r["correct"]) for r in rs]))
    tok = sorted(r["visual_tokens"] for r in rs)[len(rs) // 2]
    return acc, lo, hi, tok


def fig_r_tokens():
    """R. Low-resolution text: is the whole-image gain restored information or visual-token budget?
    Left: accuracy vs the visual tokens the model receives. Right: each restorer on the synthetic (bicubic) and the
    camera-like low resolution (blur + area downsample + noise + JPEG), both x4."""
    native = [(lab, _acc_tokens(tag, c)) for lab, tag, c in
              (("low res x4", "e1", "lowres2__none"), ("low res x2", "e1", "lowres1__none"),
               ("clean", "e1", "clean__none"))]
    native = [(lab, v) for lab, v in native if v]
    up = [(lab, _acc_tokens(tag, c)) for lab, tag, c in
          (("x4 + bicubic x2, size unknown", "r1", "lowres2__global-bicubic_x2"),
           ("x4 + nearest", "r1", "lowres2__global-nearest"),
           ("x4 + bicubic", "e2", "lowres2__global-bicubic"))]
    up = [(lab, v) for lab, v in up if v]
    tools = [("none", "no restoration"), ("bicubic", "bicubic"), ("sr_swinir", "SwinIR (bicubic-trained)"),
             ("sr_esrgan", "Real-ESRGAN"), ("sr_esrnet", "Real-ESRNet")]
    src = {"synthetic": lambda t: ("e1", "lowres2__none") if t == "none" else
           ("o2" if t == "sr_swinir" else "e2", f"lowres2__global-{t}"),
           "camera-like": lambda t: ("r2", "lowres_real2__none" if t == "none" else f"lowres_real2__global-{t}")}
    if len(native) < 2:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw={"width_ratios": [1.1, 1]})
    xs = [v[3] for _, v in native]
    a1.plot(xs, [v[0] for _, v in native], color=GRAY, lw=2, marker="o", ms=8, mec="white", mew=1.5, zorder=2)
    for lab, v in native:
        right = lab == "low res x4"  # below-right for the first point, above-left for the others: off the line
        a1.annotate(f"{lab} {v[0]:.1f}", (v[3], v[0]), xytext=(6, -8) if right else (-8, 4),
                    textcoords="offset points", ha="left" if right else "right", va="top" if right else "bottom",
                    fontsize=8, color=TEXT2)
    for lab, v in up:
        a1.plot(v[3], v[0], "o", color=BLUE, ms=8, mec="white", mew=1.5, zorder=4)
        mid = v[3] < 2000  # the x2 point sits alone mid-axis: label it below-right, clear of the gray line
        a1.annotate(f"{lab} {v[0]:.1f}", (v[3], v[0]), xytext=(7, -5) if mid else (-7, 0),
                    textcoords="offset points", ha="left" if mid else "right", va="top" if mid else "center",
                    fontsize=8, color=TEXT)
    a1.set_xscale("log")
    a1.set_xticks([200, 500, 1000, 2000, 4000], ["200", "500", "1000", "2000", "4000"])
    a1.minorticks_off()
    a1.set_xlim(150, 6000)
    a1.set_ylim(63, 92)
    a1.set_xlabel("visual tokens per image (median, log scale)")
    a1.set_ylabel("accuracy (%)")
    a1.set_title("Accuracy vs the visual tokens the model sees", loc="left", color=TEXT, fontsize=10)
    names = [n for _, n in tools]
    for k, (deg, col) in enumerate((("synthetic", BLUE), ("camera-like", ORANGE))):
        for i, (t, _) in enumerate(tools):
            v = _acc_tokens(*src[deg](t)) if not (deg == "synthetic" and t == "sr_esrnet") else None
            if v is None:
                continue
            y = i + (k - 0.5) * 0.3
            a2.plot([v[1], v[2]], [y, y], color=col, lw=2, solid_capstyle="round")
            a2.plot(v[0], y, "o", color=col, ms=8, mec="white", mew=1.5, label=f"{deg} low res x4" if i == 0 else None)
            a2.annotate(f"{v[0]:.1f}", (v[2], y), xytext=(5, 0), textcoords="offset points", va="center",
                        fontsize=8, color=TEXT)
    a2.set_yticks(range(len(tools)), names)
    a2.invert_yaxis()
    a2.grid(axis="y", visible=False)
    a2.set_xlabel("accuracy (%), 95% bootstrap CI")
    a2.set_title("Whole-image restorer, by kind of low resolution", loc="left", color=TEXT, fontsize=10)
    a2.legend(loc="upper center", bbox_to_anchor=(0.4, -0.16), ncol=2, fontsize=8)
    fig.suptitle("R. Low-resolution text (MME-RealWorld OCR, n=1000): restoration or token budget?", x=0.01,
                 ha="left", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "r_lowres_tokens.png"))
    plt.close(fig)


E5C_POLICIES = [("none", "none (DeepEyes as released)"), ("global-oracle", "whole image, oracle restorer"),
                ("rule_global-rules_image", "whole image, rules pick restorer"),
                ("global-sr_esrgan", "whole image, Real-ESRGAN always"), ("oracle", "crop, oracle restorer"),
                ("rule-rules_crop", "crop, rules pick restorer"), ("forced-sr_esrgan", "crop, Real-ESRGAN always"),
                ("prompt_generic-oracle", "model calls restore tool"),
                ("prompt_typed", "model names the degradation"), ("placebo", "placebo tool (no-op)")]


def fig_e5c(draws=("mixed", "mixedB", "mixedC")):
    """Mixed-degradation set: accuracy per policy pooled over the draws, with bootstrap CI.
    Policies missing a draw are left out (see results/JOURNAL.md for the single-draw ones)."""
    d = os.path.join(ROOT, "results", "e5c")
    rows, used = [], set()
    for pol, name in E5C_POLICIES:
        corr = []
        for dr in draws:
            p = os.path.join(d, f"vstar__{dr}__{pol}__deepeyes.jsonl")
            if os.path.exists(p):
                recs = [json.loads(line) for line in open(p)]
                if len(recs) == 191:
                    corr += [bool(r["correct"]) for r in recs]
                    used.add(dr)
        if corr and len(corr) == 191 * len(draws):   # only policies run on every draw, so all rows share n
            acc, lo, hi = (100 * v for v in scoring.bootstrap_ci(corr))
            rows.append((name, pol, acc, lo, hi, len(corr)))
    if not rows:
        return
    base = next(r for r in rows if r[1] == "none")[2]
    fig, ax = plt.subplots(figsize=(7, max(3.4, 0.36 * len(rows) + 1)))
    for i, (name, pol, acc, lo, hi, n) in enumerate(rows):
        col = GRAY if pol == "none" else (ORANGE if pol.startswith(("global", "rule_global")) else
                                          BLUE if pol in ("oracle", "rule-rules_crop", "forced-sr_esrgan") else AQUA)
        ax.plot([lo, hi], [i, i], color=col, lw=2, solid_capstyle="round")
        ax.plot(acc, i, "o", color=col, ms=8, mec="white", mew=1.5)
        ax.annotate(f"{acc:.1f}", (hi, i), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8,
                    color=TEXT)
    ax.axvline(base, color=GRAY, lw=1, ls="--")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("accuracy (%), 95% bootstrap CI")
    ax.grid(axis="y", visible=False)
    n = rows[0][5]
    ax.set_title(f"E5c. Mixed degradations: who decides the restoration? (V*, n={n})", loc="left", color=TEXT)
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], color=c, marker="o", lw=2) for c in (ORANGE, BLUE, AQUA)],
              ["whole image", "zoomed crop", "model-driven (prompt)"], loc="upper center", bbox_to_anchor=(0.3, -0.2),
              ncol=3, fontsize=8)
    fig.savefig(os.path.join(OUT, "e5c_policies.png"))
    plt.close(fig)
    print(f"[figures] e5c pooled draws: {sorted(used)}")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    t = table()
    fig_e1(t, "vstar")
    fig_e1(t, "mmerw_ocr")
    fig_e1(t, "hr4k")
    fig_e2(t)
    fig_e2_ocr(t)
    fig_o_ocr()
    fig_r_tokens()
    fig_e5c()
    print(f"[figures] wrote {sorted(os.listdir(OUT))}")
