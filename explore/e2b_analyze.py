"""E2b analysis: clean-crop ceiling vs no restoration, overall and on samples where the first zoom covers the
GT target (both runs). Usage: python explore/e2b_analyze.py"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e2_grounding_iou as g  # noqa: E402
from src import scoring  # noqa: E402

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def load(p):
    out = {}
    for line in open(p):
        r = json.loads(line)
        s, zs = g.S.get(r["id"]), [c for c in r["tool_calls"] if c.get("box")]
        hit = None
        if s and zs and s.meta.get("bbox"):
            W0, H0 = g.orig_size(s)
            W, H = r["input_size"]
            fx, fy = W0 / W, H0 / H
            b = zs[0]["box"]
            b = [b[0] * fx, b[1] * fy, b[2] * fx, b[3] * fy]
            hit = max(g.iou(b, [x, y, x + w, y + h])[1] for x, y, w, h in s.meta["bbox"]) >= 0.5
        out[r["id"]] = (r["correct"], hit, r.get("pred_letter"))
    return out


def main():
    print(f"{'degradation':13s} {'none':>6s} {'ceiling':>8s} {'McNemar':>14s} {'answer changed':>15s} | "
          f"{'both hit n':>10s} {'none':>6s} {'ceiling':>8s} {'McNemar':>14s}")
    for deg in ["lowres2", "lowres3", "gauss_blur2", "motion_blur2", "noise2", "lowlight2", "jpeg2", "mixed"]:
        base_p = os.path.join(R, "e5c" if deg == "mixed" else "e1", f"vstar__{deg}__none__deepeyes.jsonl")
        ceil_p = os.path.join(R, "e2b", f"vstar__{deg}__clean_crop__deepeyes.jsonl")
        if not (os.path.exists(base_p) and os.path.exists(ceil_p)):
            continue
        a, b = load(base_p), load(ceil_p)
        ids = sorted(set(a) & set(b))
        n01, n10, p = scoring.mcnemar([a[i][0] for i in ids], [b[i][0] for i in ids])
        changed = 100 * sum(a[i][2] != b[i][2] for i in ids) / len(ids)
        hit = [i for i in ids if a[i][1] and b[i][1]]
        h01, h10, hp = scoring.mcnemar([a[i][0] for i in hit], [b[i][0] for i in hit])
        acc = lambda d, s: 100 * sum(d[i][0] for i in s) / max(1, len(s))  # noqa: E731
        print(f"{deg:13s} {acc(a, ids):6.1f} {acc(b, ids):8.1f} {f'+{n01}/-{n10} p={p:.2f}':>14s} {changed:14.1f}% | "
              f"{len(hit):10d} {acc(a, hit):6.1f} {acc(b, hit):8.1f} {f'+{h01}/-{h10} p={hp:.2f}':>14s}")


if __name__ == "__main__":
    main()
