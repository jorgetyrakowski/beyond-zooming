"""E6 analysis: detection (F1 naming, F2 yes/no) per condition, harm per condition, and the main figure.

  python explore/e6_analyze.py [--tag e6] [--harm_tag e6h] [--model deepeyes]
Writes results/<tag>/summary_<model>.md and results/figures/e6_*.png.
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import degrade, scoring  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "explore"))
from e6_rules import RULE_FOR  # noqa: E402

# F2 question that matches each family; families without one (lowres, noise, jpeg) use the generic question
MATCH = {f: f for f in ["lowlight", "overexposure", "blur", "haze", "rain", "snow", "underwater"]}
QUESTIONS = ["lowlight", "overexposure", "blur", "haze", "rain", "snow", "underwater", "degraded"]
FPR = 0.05
PASS_TPR = 0.80


def auroc(pos, neg):
    """P(score of a degraded image > score of a clean one), ties count half (= Mann-Whitney U / n1 n0)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def tpr_at_fpr(pos, neg, fpr=FPR):
    thr = np.quantile(np.asarray(neg, float), 1 - fpr)
    return float((np.asarray(pos, float) > thr).mean())


def boot(fn, pos, neg, n=1000, seed=0):
    """Paired bootstrap over images (pos[i], neg[i] are the same image)."""
    rng = np.random.default_rng(seed)
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    vals = [fn(pos[i], neg[i]) for i in (rng.integers(0, len(pos), len(pos)) for _ in range(n))]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def load_probe(tag, model):
    recs = defaultdict(dict)  # (bench, cond) -> {id: rec}
    paths = glob.glob(os.path.join(ROOT, "results", tag, f"*__probe__{model}.jsonl")) + \
        glob.glob(os.path.join(ROOT, "results", tag + "b", f"trackb__probe__{model}.jsonl"))
    for p in paths:
        for r in map(json.loads, open(p)):
            cond = f"real_{r['dataset_family']}" if r["bench"] == "trackb" and r["cond"] == "real" else r["cond"]
            recs[(r["bench"], cond)][r["id"]] = r
    return recs


def load_rules(tag):
    """{(bench, cond): {id: features}} from explore/e6_rules.py."""
    recs = defaultdict(dict)
    for p in (os.path.join(ROOT, "results", tag, "rules_features.jsonl"),
              os.path.join(ROOT, "results", tag + "b", "rules_features.jsonl")):
        if os.path.exists(p):
            for r in map(json.loads, open(p)):
                cond = f"real_{r['dataset_family']}" if r["bench"] == "trackb" and r["cond"] == "real" else r["cond"]
                recs[(r["bench"], cond)][r["id"]] = r
    return recs


def cond_key(c):
    if not c[-1].isdigit():
        return (98 if c != "clean" else -1), c
    d, s = c[:-1], int(c[-1])
    order = ["clean"] + degrade.DEGRADATIONS_E6 + ["lowlight", "gauss_blur", "motion_blur", "lowres", "noise", "jpeg"]
    return order.index(d) if d in order else 99, s


def detection_table(recs, rules=None):
    rows = []
    for (bench, cond) in sorted(recs, key=lambda k: (k[0], cond_key(k[1]))):
        if cond == "clean" or (bench, "clean") not in recs:
            continue
        deg, clean = recs[(bench, cond)], recs[(bench, "clean")]
        ids = sorted(set(deg) & set(clean))
        r0 = deg[ids[0]]
        fam = r0["family"]
        q = MATCH.get(fam, "degraded")
        row = {"bench": bench, "cond": cond, "family": fam, "n": len(ids), "q": q}
        if "mc_pred" in r0:
            row["mc_named"] = np.mean([deg[i]["mc_pred"] == fam for i in ids])
            row["mc_not_clean"] = np.mean([deg[i]["mc_pred"] not in ("clean", None) for i in ids])
            preds = defaultdict(int)
            for i in ids:
                preds[deg[i]["mc_pred"]] += 1
            row["mc_top"] = ", ".join(f"{k} {v / len(ids) * 100:.0f}%" for k, v in sorted(preds.items(), key=lambda x: -x[1])[:3])
        if r0.get("yn"):
            for qq, name in ((q, ""), ("degraded", "gen_")):
                pos = [deg[i]["yn"][qq]["p_yes"] or 0.0 for i in ids]
                neg = [clean[i]["yn"][qq]["p_yes"] or 0.0 for i in ids]
                row[name + "auc"] = auroc(pos, neg)
                row[name + "tpr"] = tpr_at_fpr(pos, neg)
                row[name + "yes"] = np.mean(np.asarray(pos) > 0.5)
                row[name + "fa"] = np.mean(np.asarray(neg) > 0.5)
                if not name:
                    row["tpr_ci"] = boot(tpr_at_fpr, pos, neg)
        rf = RULE_FOR.get(fam)
        if rules and rf and (bench, cond) in rules:
            rd, rc = rules[(bench, cond)], rules[(bench, "clean")]
            rids = sorted(set(rd) & set(rc))
            pos, neg = [rd[i][rf] for i in rids], [rc[i][rf] for i in rids]
            row.update(rule=rf, rule_auc=auroc(pos, neg), rule_tpr=tpr_at_fpr(pos, neg))
        rows.append(row)
    return rows


def crosstalk(recs, bench, sev=2):
    """Mean p(yes) of each question (columns) on each degradation at one severity (rows)."""
    out = []
    for cond in sorted([c for b, c in recs if b == bench], key=cond_key):
        if cond != "clean" and not cond.endswith(str(sev)):
            continue
        rs = list(recs[(bench, cond)].values())
        if not rs or not rs[0].get("yn"):
            continue
        out.append((cond, [np.mean([r["yn"][q]["p_yes"] or 0.0 for r in rs]) for q in QUESTIONS]))
    return out


def harm_table(tag, model):
    rows = {}
    for bench in ("vstar", "mmerw_ocr"):
        cp = os.path.join(ROOT, "results", tag, f"{bench}__clean__none__{model}.jsonl")
        if not os.path.exists(cp):
            continue
        clean = {r["id"]: r["correct"] for r in map(json.loads, open(cp))}
        for p in sorted(glob.glob(os.path.join(ROOT, "results", tag, f"{bench}__*__none__{model}.jsonl"))):
            cond = os.path.basename(p).split("__")[1]
            if cond == "clean":
                continue
            d = {r["id"]: r["correct"] for r in map(json.loads, open(p))}
            ids = sorted(set(d) & set(clean))
            a, b = [clean[i] for i in ids], [d[i] for i in ids]
            acc, lo, hi = scoring.bootstrap_ci(b)
            n01, n10, pv = scoring.mcnemar(a, b)
            rows[(bench, cond)] = {"n": len(ids), "clean": np.mean(a), "acc": acc, "ci": (lo, hi),
                                   "drop": np.mean(a) - acc, "mcnemar": (n01, n10, pv)}
    return rows


def pct(x):
    return "" if x is None else f"{x * 100:.1f}"


def main(a):
    recs = load_probe(a.tag, a.model)
    det = detection_table(recs, load_rules(a.tag))
    harm = harm_table(a.harm_tag, a.harm_model or a.model)
    L = [f"# E6 summary ({a.model})", "",
         f"F2 = p(yes) of the matched question; TPR at {FPR * 100:.0f}% FPR on the same images clean. "
         f"Pass = TPR >= {PASS_TPR * 100:.0f}%.", ""]
    L += ["| bench | cond | n | F1 named % | F1 not-clean % | F1 top answers | F2 q | F2 AUROC | F2 TPR@5% [95% CI] | "
          "F2 yes % (clean yes %) | generic AUROC | generic TPR@5% | rule AUROC | rule TPR@5% | harm: acc drop (clean→deg) | pass |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in det:
        h = harm.get((r["bench"], r["cond"]))
        hs = f"{h['drop'] * 100:+.1f} ({h['clean'] * 100:.1f}→{h['acc'] * 100:.1f}, p={h['mcnemar'][2]:.2g})" if h else ""
        ci = r.get("tpr_ci")
        ra = f"{r['rule_auc']:.3f}" if "rule_auc" in r else ""
        L.append(f"| {r['bench']} | {r['cond']} | {r['n']} | {pct(r.get('mc_named'))} | {pct(r.get('mc_not_clean'))} | "
                 f"{r.get('mc_top', '')} | {r['q']} | {r.get('auc', 0):.3f} | {pct(r.get('tpr'))}"
                 f"{f' [{ci[0] * 100:.0f}, {ci[1] * 100:.0f}]' if ci else ''} | {pct(r.get('yes'))} ({pct(r.get('fa'))}) | "
                 f"{r.get('gen_auc', 0):.3f} | {pct(r.get('gen_tpr'))} | "
                 f"{ra} | "
                 f"{pct(r.get('rule_tpr'))} | {hs} | {'yes' if r.get('tpr', 0) >= PASS_TPR else ''} |")
    for bench in ("vstar", "mmerw_ocr"):
        ct = crosstalk(recs, bench)
        if not ct:
            continue
        L += ["", f"Cross-talk, {bench}, severity 2: mean p(yes) per question", "",
              "| cond | " + " | ".join(QUESTIONS) + " |", "|---" * (len(QUESTIONS) + 1) + "|"]
        L += [f"| {c} | " + " | ".join(f"{v:.2f}" for v in vals) + " |" for c, vals in ct]
    out = os.path.join(ROOT, "results", a.tag, f"summary_{a.model}.md")
    open(out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("wrote", out)
    figure(det, harm, a.model)


def plain(name):
    """Display name: E6's overexposure_ev / haze_veil are shown as overexposure / haze."""
    return name.replace("overexposure_ev", "overexposure").replace("haze_veil", "haze")


def figure(det, harm, model):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fams = sorted({r["cond"][:-1] for r in det})
    cmap = plt.get_cmap("tab20")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, bench in zip(axes, ("vstar", "mmerw_ocr")):
        for r in det:
            if r["bench"] != bench:
                continue
            h = harm.get((bench, r["cond"]))
            x = h["drop"] * 100 if h else None
            if x is None:
                continue
            d, s = r["cond"][:-1], int(r["cond"][-1])
            ax.scatter(x, r["tpr"] * 100, s=25 + 25 * s, color=cmap(fams.index(d) % 20), label=plain(d) if s == 2 else None)
            # Labels only below the crowded 95-100% band; color = type, size = severity.
            if r["tpr"] < 0.95:
                ax.annotate(plain(r["cond"]), (x, r["tpr"] * 100), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.axhline(PASS_TPR * 100, ls="--", c="gray", lw=0.8)
        ax.axvline(2, ls=":", c="gray", lw=0.8)
        ax.set_xlabel("accuracy loss vs clean (points)")
        ax.set_ylabel("detectability: F2 TPR at 5% FPR (%)")
        ax.set_title(f"{bench} ({model}); marker size = severity")
        ax.set_ylim(-3, 103)
    axes[0].legend(fontsize=7, loc="lower right")
    plt.tight_layout()
    p = os.path.join(ROOT, "results", "figures", f"e6_harm_vs_detect_{model}.png")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    plt.savefig(p, dpi=130)
    print("wrote", p)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="e6")
    p.add_argument("--harm_tag", default="e6h")
    p.add_argument("--model", default="deepeyes")
    p.add_argument("--harm_model", default="deepeyes")
    main(p.parse_args())
