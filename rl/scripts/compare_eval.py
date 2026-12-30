"""Compare RL-pilot models on the 1000-question MME-RealWorld OCR eval ($BZ_UPSTREAM/results/rl_eval).
   python3 scripts/compare_eval.py [--json out.json]
For each (degradation, prompt) the base model is the reference; trained models get a paired exact McNemar p-value.
Columns: accuracy, share of questions that called the whole-image restore tool, called zoom, ended without an answer,
mean tool calls, and status counts other than success."""
import argparse, collections, glob, json, math, os

D = os.path.join(os.environ.get("BZ_UPSTREAM") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."),
                 "results", "rl_eval")


def load(path):
    recs = {}
    for line in open(path):
        r = json.loads(line)
        recs[r["id"]] = r
    return recs


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return min(1.0, p)


def stats(recs):
    v = list(recs.values())
    n = len(v)
    calls = lambda r, name: sum(1 for t in r["tool_calls"] if t["name"] == name)
    restore = sum(1 for r in v if r.get("global_tool") or any(t["name"] != "image_zoom_in_tool" for t in r["tool_calls"]))
    return dict(
        n=n,
        acc=100 * sum(r["correct"] for r in v) / n,
        restore=100 * restore / n,
        zoom=100 * sum(calls(r, "image_zoom_in_tool") > 0 for r in v) / n,
        no_answer=100 * sum(not r.get("has_answer", True) for r in v) / n,
        tools=sum(len(r["tool_calls"]) for r in v) / n,
        status={k: c for k, c in collections.Counter(r["status"] for r in v).items() if k != "success"},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    runs = collections.defaultdict(dict)  # (deg, prompt) -> model -> recs
    for f in sorted(glob.glob(os.path.join(D, "*.jsonl"))):
        _, deg, pol, model = os.path.basename(f)[:-6].split("__")
        runs[(deg, pol)][model] = load(f)
    out = []
    for (deg, pol), models in sorted(runs.items()):
        base = models.get("deepeyes-base")
        for m in sorted(models, key=lambda x: (x != "deepeyes-base", x)):
            recs = models[m]
            s = stats(recs)
            row = dict(deg=deg, prompt=pol, model=m, **s)
            if base is not None and m != "deepeyes-base":
                ids = base.keys() & recs.keys()
                b = sum(base[i]["correct"] and not recs[i]["correct"] for i in ids)
                c = sum(recs[i]["correct"] and not base[i]["correct"] for i in ids)
                row.update(paired_n=len(ids), delta=100 * (c - b) / len(ids), lost=b, gained=c, p=mcnemar(b, c))
            out.append(row)
            extra = "" if "delta" not in row else "  vs base %+5.1f (+%d/-%d, p=%.3g, n=%d)" % (
                row["delta"], row["gained"], row["lost"], row["p"], row["paired_n"])
            print("%-12s %-30s %-14s n=%4d acc %5.1f restore %5.1f%% zoom %5.1f%% no-ans %4.1f%% tools %.2f %s%s" % (
                deg, pol, m, s["n"], s["acc"], s["restore"], s["zoom"], s["no_answer"], s["tools"], s["status"] or "", extra))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
