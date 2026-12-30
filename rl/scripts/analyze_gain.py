"""Compare tool calls, zoom locations and OCR accuracy on motion-blurred images.

Read evaluation runs from $BZ_UPSTREAM/results/rl_eval. Set BZ_FORCED to
override the whole-image restoration baseline in $BZ_UPSTREAM/results/o2.
"""
import collections
import json
import os

UP = os.environ.get("BZ_UPSTREAM") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
R = os.path.join(UP, "results", "rl_eval")
FORCED = os.environ.get("BZ_FORCED") or os.path.join(UP, "results", "o2",
                                                     "mmerw_ocr__motion_blur2__global-deblur_motion__deepeyes.jsonl")


def load(path):
    return {r["id"]: r for r in map(json.loads, open(path))}


RUNS = {
    "base-zoom": "mmerw_ocr__motion_blur2__none__deepeyes-base.jsonl",
    "base-restore": "mmerw_ocr__motion_blur2__prompt_global-deblur_motion__deepeyes-base.jsonl",
    "C1-50": "mmerw_ocr__motion_blur2__none__deepeyes-C1-50.jsonl",
    "A25": "mmerw_ocr__motion_blur2__prompt_global-deblur_motion__deepeyes-A25.jsonl",
    "A50": "mmerw_ocr__motion_blur2__prompt_global-deblur_motion__deepeyes-A50.jsonl",
}
D = {k: load(os.path.join(R, v)) for k, v in RUNS.items()}
D["forced"] = load(FORCED)
CLEAN = load(os.path.join(R, "mmerw_ocr__clean__none__deepeyes-base.jsonl"))
Z, S = "image_zoom_in_tool", "image_restore_tool"


def calls(r):
    return [c for c in r.get("tool_calls", []) if c["name"] in (Z, S)]


def pattern(r):
    seq = [c["name"] for c in calls(r)]
    if not r.get("has_answer", r.get("pred_letter") is not None):
        p = str(r.get("pred", ""))
        return "no answer: broken tool call" if (Z in p or S in p) else "no answer: other"
    if S in seq and Z not in seq:
        return "restore, answer without zoom"
    if S in seq and Z in seq:
        return "restore then zoom" if seq.index(S) < seq.index(Z) else "zoom then restore"
    return "zoom only" if Z in seq else "no tool"


def first_zoom(r, after_restore=False):
    seen = False
    for c in calls(r):
        seen = seen or c["name"] == S
        if c["name"] == Z and c.get("box") and (seen or not after_restore):
            return c["box"]


def cover(a, b):
    """Fraction of box b covered by box a."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1, (b[2] - b[0]) * (b[3] - b[1]))


def pct(x, n):
    return 100 * x / max(1, n)


print("1. Trajectory types on motion blur 2 (restore prompt)")
for k in ("base-restore", "A25", "A50"):
    n = collections.Counter(); a = collections.Counter()
    for r in D[k].values():
        p = pattern(r); n[p] += 1; a[p] += r["correct"]
    print(f"   {k}: acc {pct(sum(r['correct'] for r in D[k].values()), len(D[k])):.1f}")
    for p, m in n.most_common():
        print(f"      {p:30s} {pct(m, len(D[k])):5.1f}%  acc {pct(a[p], m):5.1f}")

print("\n   base-restore trajectory type -> A50 on the same questions")
t = collections.defaultdict(lambda: [0, 0, 0, 0])
for i, r in D["base-restore"].items():
    q = D["A50"][i]; x = t[pattern(r)]
    x[0] += 1; x[1] += r["correct"]; x[2] += q["correct"]
    x[3] += (q["correct"] and not r["correct"]) - (r["correct"] and not q["correct"])
for p, (n, b, a, net) in sorted(t.items(), key=lambda kv: -kv[1][0]):
    print(f"      {p:30s} n={n:4d}  base {pct(b, n):5.1f} -> A50 {pct(a, n):5.1f}  net {net:+d}")

bad = [r for r in D["base-restore"].values() if pattern(r) == "no answer: broken tool call"]
print(f"   broken calls that start with <|im_start|> instead of <tool_call>: "
      f"{sum('<|im_start|>' in str(r.get('pred')) for r in bad)} / {len(bad)}")

print("\n2. Matched: both restored then zoomed, first zooms after restore cover >= 50% of each other")
both = [i for i, r in D["base-restore"].items()
        if pattern(r) == "restore then zoom" and pattern(D["A50"][i]) == "restore then zoom"]
same = [i for i in both
        if cover(first_zoom(D["A50"][i], True), first_zoom(D["base-restore"][i], True)) >= .5
        and cover(first_zoom(D["base-restore"][i], True), first_zoom(D["A50"][i], True)) >= .5]
for name, ids in (("both restore then zoom", both), ("... and same zoom place", same)):
    b = sum(D["base-restore"][i]["correct"] for i in ids); a = sum(D["A50"][i]["correct"] for i in ids)
    print(f"   {name:26s} n={len(ids)}  base {pct(b, len(ids)):.1f}  A50 {pct(a, len(ids)):.1f}")
for k in ("base-restore", "A50"):
    agree = lambda o: pct(sum(D[k][i]["pred_letter"] == D[o][i]["pred_letter"] for i in same), len(same))
    print(f"   {k:13s} answer agrees with blurred-only run {agree('base-zoom'):.1f}%, "
          f"with forced restoration {agree('forced'):.1f}%")

print("\n3. First zoom at the same place as the base model's first zoom on the clean image")
for k in ("base-zoom", "base-restore", "C1-50", "A50", "forced"):
    s = m = sa = ma = 0
    for i, r in D[k].items():
        bc = first_zoom(CLEAN[i]) if i in CLEAN else None
        b = first_zoom(r, after_restore=k in ("base-restore", "A50"))
        if not bc or not b:
            continue
        if cover(b, bc) >= .5:
            s += 1; sa += r["correct"]
        else:
            m += 1; ma += r["correct"]
    print(f"   {k:13s} n={s + m:4d}  same place {pct(s, s + m):5.1f}%  acc|same {pct(sa, s):5.1f}  "
          f"acc|moved {pct(ma, m):5.1f}")
