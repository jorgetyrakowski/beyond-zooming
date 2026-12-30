"""B3: who should decide on a mixed text set? MME-RealWorld OCR, every question as clean, lowres x4 and
motion blur 2 (3000 (id, version) pairs). Each policy maps (version, id) -> whole-image restorer; its
accuracy is COMPOSED from the full runs of that (version, restorer) cell (B1 showed composed == live).

    python explore/b3_mixed.py --features      # CPU: no-reference rule features of the 3000 degraded images
    python explore/b3_mixed.py [--write]       # tables (-> results/b3/summary.md with --write)
    python explore/b3_mixed.py --sev 1 ...     # the same at severity 1 (lowres x2, motion blur 1; tag b3s1)

Cells missing a run fall back (bicubic -> none, sr_swinir -> bicubic -> none) and are counted per policy
in the `approx` column; the live hybrid runs (results/b3/*hybrid_global*) are compared when present.
"""
import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import scoring  # noqa: E402

TOOLS = ["none", "bicubic", "sr_swinir", "deblur_motion"]
FALLBACK = {"sr_swinir": "bicubic", "bicubic": "none", "deblur_motion": "none"}
SEV, TAG, LR, BL = 2, "b3", "lowres2", "motion_blur2"


def configure(sev):
    """Module-level tables for severity 2 (B3, tag b3) or 1 (B3 at severity 1, tag b3s1)."""
    global SEV, TAG, LR, BL, VERSIONS, FEAT_PATH, CELLS, DECISIONS, COST_KEYS, COST_SCALE
    SEV, TAG, LR, BL = sev, ("b3" if sev == 2 else f"b3s{sev}"), f"lowres{sev}", f"motion_blur{sev}"
    VERSIONS = [("clean", "clean", 0), (LR, "lowres", sev), (BL, "motion_blur", sev)]
    FEAT_PATH = os.path.join(ROOT, "results", TAG, "rule_features.jsonl")
    CELLS = {  # (version, tool) -> result file (relative to results/)
        ("clean", "none"): "e1/mmerw_ocr__clean__none",
        ("clean", "bicubic"): "b3/mmerw_ocr__clean__global-bicubic",
        ("clean", "deblur_motion"): "b1/mmerw_ocr__clean__global-deblur_motion",
        (LR, "none"): f"e1/mmerw_ocr__{LR}__none",
    }
    # stage-1 yn (blur wording) decision per version
    DECISIONS = {"clean": "b1/mmerw_ocr__clean__self_global-yn-deblur_motion"}
    if sev == 2:
        CELLS.update({
            (BL, "none"): f"e1/mmerw_ocr__{BL}__none",
            (LR, "bicubic"): f"e2/mmerw_ocr__{LR}__global-bicubic",
            (BL, "bicubic"): f"b3/mmerw_ocr__{BL}__global-bicubic",
            (LR, "sr_swinir"): f"o2/mmerw_ocr__{LR}__global-sr_swinir",
            (LR, "deblur_motion"): f"b3/mmerw_ocr__{LR}__global-deblur_motion",
            (BL, "deblur_motion"): f"o2/mmerw_ocr__{BL}__global-deblur_motion",
        })
        DECISIONS.update({LR: f"b2/mmerw_ocr__{LR}__decide-yn",
                          BL: f"b1/mmerw_ocr__{BL}__self_global-yn-deblur_motion"})
    else:
        CELLS.update({(BL, "none"): f"{TAG}/mmerw_ocr__{BL}__none"})
        CELLS.update({(v, t): f"{TAG}/mmerw_ocr__{v}__global-{t}" for v in (LR, BL) for t in ("bicubic", "deblur_motion")})
        DECISIONS.update({v: f"{TAG}/mmerw_ocr__{v}__decide-yn" for v in (LR, BL)})
    # whole-image restoration GPU seconds per image (results/b2/restore_cost.json means; RTX 3090, throttled).
    # Not timed: lowres deblur_motion (clean time x pixel ratio), severity-1 blur (= clean, same size).
    COST_KEYS = {("clean", "sr_swinir"): "clean0:sr_swinir", ("clean", "bicubic"): "clean0:bicubic",
                 ("clean", "deblur_motion"): "clean0:deblur_motion", (LR, "sr_swinir"): "lowres2:sr_swinir",
                 (LR, "bicubic"): "lowres2:bicubic", (BL, "deblur_motion"): "motion_blur2:deblur_motion",
                 (BL, "bicubic"): "clean0:bicubic", (BL, "sr_swinir"): "clean0:sr_swinir"}
    COST_SCALE = {(LR, "deblur_motion"): ("clean0:deblur_motion", 1 / (4 ** sev))}


configure(2)

def path(rel):
    return os.path.join(ROOT, "results", rel + "__deepeyes.jsonl")


def load(rel):
    p = path(rel)
    return {r["id"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else None


# ---------------------------------------------------------------- features (CPU)
def _feat(job):
    from PIL import Image
    from src import degrade, rules
    sid, img_path, ver, deg, sev = job
    img = degrade.apply(Image.open(img_path).convert("RGB"), deg, sev, key=sid)
    f = rules.features(img)
    return {"id": sid, "version": ver, **f}


def compute_features(workers):
    from src import data
    samples = data.load("mmerw_ocr")
    done = set()
    if os.path.exists(FEAT_PATH):
        done = {(r["id"], r["version"]) for r in map(json.loads, open(FEAT_PATH))}
    jobs = [(s.id, s.image_path, v, d, sv) for v, d, sv in VERSIONS for s in samples if (s.id, v) not in done]
    print(f"[features] {len(done)} done, {len(jobs)} to go", flush=True)
    os.makedirs(os.path.dirname(FEAT_PATH), exist_ok=True)
    with open(FEAT_PATH, "a") as f, Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_feat, jobs, chunksize=4), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 200 == 0:
                print(f"[features] {i}/{len(jobs)}", flush=True)


# ---------------------------------------------------------------- composition
class Data:
    def __init__(self):
        self.cells = {k: load(v) for k, v in CELLS.items()}
        self.ids = sorted(self.cells[("clean", "none")])
        self.dec = {v: load(p) for v, p in DECISIONS.items()}
        feats = [json.loads(l) for l in open(FEAT_PATH)] if os.path.exists(FEAT_PATH) else []
        self.feat = {(r["id"], r["version"]): r for r in feats}
        from src import rules
        self.rules_img = rules.load_rules(os.path.join(ROOT, "data", "rules_image.json"))
        self.family = {k: rules.classify(f, self.rules_img) for k, f in self.feat.items()}
        cost = json.load(open(os.path.join(ROOT, "results", "b2", "restore_cost.json")))["summary"]
        self.cost = {k: cost[c]["mean"] for k, c in COST_KEYS.items()}
        for k, (c, f) in COST_SCALE.items():
            self.cost[k] = cost[c]["mean"] * f
        for v, _, _ in VERSIONS:
            self.cost[(v, "none")] = 0.0

    def answer(self, ver, sid, tool):
        """(correct, approximated) for this cell, with fallback when the run is missing."""
        t, approx = tool, False
        while self.cells.get((ver, t)) is None or sid not in self.cells[(ver, t)]:
            t, approx = FALLBACK[t], True
        return bool(self.cells[(ver, t)][sid]["correct"]), approx

    def short(self, ver, sid):
        return self.feat[(sid, ver)]["short_side"]

    def yn(self, ver, sid):
        return bool(self.dec[ver][sid]["restore"])

    def yn_tokens(self, ver, sid):
        return self.dec[ver][sid]["decide_prompt_tokens"]


def policies(D, T=400):
    """name -> fn(ver, sid) -> (tool, queried_model)."""
    oracle = {"clean": "none", LR: "sr_swinir", BL: "deblur_motion"}
    oracle_b = dict(oracle, **{LR: "bicubic"})
    fam_tool = lambda sr: {"lowres": sr, "blur": "deblur_motion"}  # noqa: E731
    P = {
        "never": lambda v, i: ("none", False),
        "always deblur": lambda v, i: ("deblur_motion", False),
        "always bicubic": lambda v, i: ("bicubic", False),
        "model only (yn -> deblur)": lambda v, i: ("deblur_motion" if D.yn(v, i) else "none", True),
        f"size rule <{T} -> bicubic": lambda v, i: ("bicubic" if D.short(v, i) < T else "none", False),
        f"size rule <{T} -> SwinIR": lambda v, i: ("sr_swinir" if D.short(v, i) < T else "none", False),
        "image rules (E3) -> bicubic / deblur": lambda v, i: (fam_tool("bicubic").get(D.family[(i, v)], "none"), False),
        "image rules (E3) -> SwinIR / deblur": lambda v, i: (fam_tool("sr_swinir").get(D.family[(i, v)], "none"), False),
        f"hybrid <{T}: bicubic, else yn -> deblur": lambda v, i: (
            ("bicubic", False) if D.short(v, i) < T else ("deblur_motion" if D.yn(v, i) else "none", True)),
        f"hybrid <{T}: SwinIR, else yn -> deblur": lambda v, i: (
            ("sr_swinir", False) if D.short(v, i) < T else ("deblur_motion" if D.yn(v, i) else "none", True)),
        "oracle (bicubic / deblur)": lambda v, i: (oracle_b[v], False),
        "oracle (SwinIR / deblur)": lambda v, i: (oracle[v], False),
    }
    if (LR, "sr_swinir") not in CELLS:   # no SwinIR run at this severity
        P = {k: f for k, f in P.items() if "SwinIR" not in k}
    return P


def evaluate(D, fn, ids=None):
    ids = D.ids if ids is None else ids
    out = {"correct": {}, "tool": {}, "approx": 0, "gpu_s": 0.0, "tokens": 0, "queried": 0}
    for v, _, _ in VERSIONS:
        for i in ids:
            tool, q = fn(v, i)
            c, ap = D.answer(v, i, tool)
            out["correct"][(v, i)] = c
            out["tool"][(v, i)] = tool
            out["approx"] += ap
            out["gpu_s"] += D.cost[(v, tool)]
            if q:
                out["queried"] += 1
                out["tokens"] += D.yn_tokens(v, i)
    return out


def acc(res, ver=None):
    xs = [c for (v, _), c in res["correct"].items() if ver is None or v == ver]
    return 100 * sum(xs) / len(xs)


def paired(a, b, ver=None):
    keys = sorted(k for k in a["correct"] if ver is None or k[0] == ver)
    return scoring.mcnemar([a["correct"][k] for k in keys], [b["correct"][k] for k in keys])


def fmt_p(p):
    return f"{p:.2g}" if p >= 1e-4 else f"{p:.0e}"


def cv_threshold(D, sr="bicubic", grid=range(200, 1201, 50), seed=0):
    """2-fold CV of the size threshold: pick T maximizing pooled accuracy of `size rule -> sr` (+ yn for
    blur, i.e. the hybrid) on one half of the questions, evaluate on the other."""
    rng = np.random.default_rng(seed)
    ids = list(D.ids)
    rng.shuffle(ids)
    folds = [sorted(ids[: len(ids) // 2]), sorted(ids[len(ids) // 2:])]
    rows = []
    for k in (0, 1):
        train, test = folds[k], folds[1 - k]

        def hyb(T):
            return lambda v, i: (sr if D.short(v, i) < T else ("deblur_motion" if D.yn(v, i) else "none"), False)
        best = max(grid, key=lambda T: (acc(evaluate(D, hyb(T), train)), -T))
        rows.append((k, best, acc(evaluate(D, hyb(best), train)), acc(evaluate(D, hyb(best), test)),
                     acc(evaluate(D, hyb(400), test))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--T", type=int, default=400, help="size-rule threshold (short side, px)")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--sev", type=int, default=2, choices=[1, 2], help="severity of lowres / motion blur")
    a = ap.parse_args()
    configure(a.sev)
    if a.features:
        compute_features(a.workers)
        return
    D = Data()
    out = []
    pr = lambda s="": (print(s), out.append(s))  # noqa: E731
    missing = [f"{v}/{t}" for (v, t), c in D.cells.items() if c is None]
    sv = f"lowres x{2 ** SEV} + motion blur {SEV}"
    pr(f"# B3{'' if SEV == 2 else f' at severity {SEV}'}: who decides on a mixed text set "
       f"(MME-RealWorld OCR, {len(D.ids)} questions x 3 versions: clean + {sv})\n" if SEV != 2 else
       f"# B3: who decides on a mixed text set (MME-RealWorld OCR, {len(D.ids)} questions x 3 versions)\n")
    swin = (LR, "sr_swinir") in CELLS
    pr(f"Missing cells (fallback used): {', '.join(missing) or 'none'}\n")

    # decision rates
    pr("## Decisions (% of images per version)\n")
    pr(f"| decision | clean | {LR} | {BL} |\n|---|---|---|---|")
    rate = lambda f: [100 * np.mean([f(v, i) for i in D.ids]) for v, _, _ in VERSIONS]  # noqa: E731
    for name, f in [("yn says blurry", D.yn), ("short side < 400", lambda v, i: D.short(v, i) < 400),
                    ("short side < 600", lambda v, i: D.short(v, i) < 600),
                    *([("short side < 800", lambda v, i: D.short(v, i) < 800)] if SEV != 2 else []),
                    ("image rules: lowres", lambda v, i: D.family[(i, v)] == "lowres"),
                    ("image rules: blur", lambda v, i: D.family[(i, v)] == "blur"),
                    ("image rules: other (noise/jpeg/lowlight -> keep)",
                     lambda v, i: D.family[(i, v)] not in ("clean", "lowres", "blur"))]:
        pr(f"| {name} | " + " | ".join(f"{x:.1f}" for x in rate(f)) + " |")

    # CV threshold
    pr("\n## Size threshold by 2-fold CV (hybrid with bicubic; grid 200..1200 px step 50)\n")
    pr("| fold | chosen T | train acc | test acc | test acc at T=400 |\n|---|---|---|---|---|")
    for k, T, tr, te, te400 in cv_threshold(D):
        pr(f"| {k} | {T} | {tr:.1f} | {te:.1f} | {te400:.1f} |")

    # threshold curve (the clean/bicubic cell decides the cost of large thresholds: check `approx`)
    pr("\n## Size threshold curve (hybrid: size rule -> bicubic / SwinIR, else yn -> deblur)\n")
    pr(f"| T (px) | fires: clean | {LR} | {BL.replace('motion_', '')} | pooled acc, bicubic | "
       + ("pooled acc, SwinIR | " if swin else "") + "approx (bicubic) |")
    pr("|---|---|---|---|---|---|" + ("---|" if swin else ""))
    for T in [300, 400, 500, 600, 700, 800, 1000, 1200]:
        P = policies(D, T)
        rb = evaluate(D, P[f"hybrid <{T}: bicubic, else yn -> deblur"])
        rs = f" {acc(evaluate(D, P[f'hybrid <{T}: SwinIR, else yn -> deblur'])):.1f} |" if swin else ""
        fire = [100 * np.mean([D.short(v, i) < T for i in D.ids]) for v, _, _ in VERSIONS]
        pr(f"| {T} | " + " | ".join(f"{x:.1f}" for x in fire) + f" | {acc(rb):.1f} |{rs} {rb['approx']} |")

    # accuracy table
    for T in sorted({400, a.T}):
        P = policies(D, T)
        res = {n: evaluate(D, f) for n, f in P.items()}
        orn = "oracle (SwinIR / deblur)" if swin else "oracle (bicubic / deblur)"
        ref_never, ref_or = res["never"], res[orn]
        pr(f"\n## Accuracy (composed), size threshold {T} px\n")
        pr(f"| policy | clean | {LR} | {BL.replace('motion_', '')} | pooled [95% CI] | vs never | "
           f"vs oracle ({'SwinIR' if swin else 'bicubic'}) | GPU-h / 3000 | stage-1 queries | approx |")
        pr("|---|---|---|---|---|---|---|---|---|---|")
        for n, r in res.items():
            m, lo, hi = scoring.bootstrap_ci(list(r["correct"].values()))
            n01, n10, p = paired(ref_never, r)
            o01, o10, po = paired(ref_or, r)
            pr(f"| {n} | {acc(r, 'clean'):.1f} | {acc(r, LR):.1f} | {acc(r, BL):.1f} | "
               f"{100 * m:.1f} [{100 * lo:.1f}, {100 * hi:.1f}] | +{n01}/−{n10}, p={fmt_p(p)} | "
               f"+{o01}/−{o10}, p={fmt_p(po)} | {r['gpu_s'] / 3600:.1f} | {r['queried']} | {r['approx']} |")
        sr = "SwinIR" if swin else "bicubic"
        h = res[f"hybrid <{T}: {sr}, else yn -> deblur"]
        pr(f"\nHybrid ({sr}) vs other policies, pooled McNemar:")
        for n in ["always bicubic", "always deblur", "model only (yn -> deblur)", f"size rule <{T} -> {sr}",
                  f"image rules (E3) -> {sr} / deblur"] + ([] if swin else ["never", "oracle (bicubic / deblur)"]):
            n01, n10, p = paired(res[n], h)
            pr(f"- vs {n}: +{n01}/−{n10}, p={fmt_p(p)}")
        # where the hybrid differs from the oracle
        pr(f"\nHybrid ({sr}) tool choice per version (count):")
        for v, _, _ in VERSIONS:
            cnt = {}
            for i in D.ids:
                t = h["tool"][(v, i)]
                cnt[t] = cnt.get(t, 0) + 1
            pr(f"- {v}: " + ", ".join(f"{t} {c}" for t, c in sorted(cnt.items())))
        tok = h["tokens"] / max(1, h["queried"])
        pr(f"- stage-1 prompt tokens: {tok:.0f} per queried image, {h['tokens'] / 3000:.0f} per image overall")

    # live hybrid runs, if any
    live = sorted(glob.glob(os.path.join(ROOT, "results", TAG, "mmerw_ocr__*__hybrid_global-*__deepeyes.jsonl")))
    if live:
        pr("\n## Live hybrid vs composed\n")
        T_live = json.load(open(os.path.join(ROOT, "data", "rules_size_ocr.json")))["short_side_max"]
        hyb = policies(D, T_live)[f"hybrid <{T_live}: bicubic, else yn -> deblur"]
        pr(f"Composed policy for comparison: hybrid <{T_live}: bicubic, else yn -> deblur (decisions from the "
           "decide / B1 runs); `same tool` = live stage-1 choice equals that composed choice.\n")
        pr("| file | n | live acc | composed acc, live decisions | composed acc, composed decisions | "
           "live vs composed (live decisions) | same tool | restored |")
        pr("|---|---|---|---|---|---|---|---|")
        for f in live:
            ver = os.path.basename(f).split("__")[1]
            R = {r["id"]: r for r in map(json.loads, open(f))}
            ids = sorted(R)
            if not ids:
                continue
            comp = [D.answer(ver, i, R[i]["global_tool"] or "none")[0] for i in ids]
            liv = [bool(R[i]["correct"]) for i in ids]
            n01, n10, p = scoring.mcnemar(comp, liv)
            ctool = [hyb(ver, i)[0] for i in ids]
            ccomp = [D.answer(ver, i, t)[0] for i, t in zip(ids, ctool)]
            same = np.mean([(R[i]["global_tool"] or "none") == t for i, t in zip(ids, ctool)])
            rest = np.mean([bool(R[i]["global_tool"]) for i in ids])
            pr(f"| {ver} | {len(ids)} | {100 * np.mean(liv):.1f} | {100 * np.mean(comp):.1f} | "
               f"{100 * np.mean(ccomp):.1f} | +{n01}/−{n10}, p={fmt_p(p)} | {100 * same:.1f}% | {100 * rest:.1f}% |")

    if len(live) == 3:   # pooled live hybrid against the composed policies
        L = {"correct": {}}
        for f in live:
            ver = os.path.basename(f).split("__")[1]
            for r in map(json.loads, open(f)):
                L["correct"][(ver, r["id"])] = bool(r["correct"])
        if len(L["correct"]) == 3 * len(D.ids):
            T_live = json.load(open(os.path.join(ROOT, "data", "rules_size_ocr.json")))["short_side_max"]
            P = policies(D, T_live)
            m, lo, hi = scoring.bootstrap_ci(list(L["correct"].values()))
            pr(f"\nLive hybrid pooled: {100 * m:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]; McNemar (live vs composed policy):")
            for n_ in ["never", "always bicubic", "always deblur", "model only (yn -> deblur)",
                       "image rules (E3) -> bicubic / deblur", "oracle (bicubic / deblur)", "oracle (SwinIR / deblur)"]:
                n01, n10, pv = paired(evaluate(D, P[n_]), L)
                pr(f"- vs {n_}: +{n01}/−{n10}, p={fmt_p(pv)}")

    if a.write:
        p = os.path.join(ROOT, "results", TAG, "summary.md")
        with open(p, "w") as f:
            f.write("\n".join(out) + "\n")
        print(f"\n[wrote] {p}")


if __name__ == "__main__":
    main()
