"""E6R analysis: does a 5-question yes/no decision (four types + one generic) route images to the all-in-one
FoundIR generalist well enough to reach the oracle (restore exactly the degraded images)?

    python explore/e6r_analyze.py [--write]        # -> results/e6r/summary.md

Sets: MME-RealWorld OCR severity 2, V* severities 2 and 3. Pool per set = every question as clean and as each
available type ((id, version) pairs). Policies are COMPOSED per (id, version) from full runs (B1: composed ==
live within vLLM noise): never = `none` runs; oracle = FoundIR exactly on degraded versions; any4 / gen =
FoundIR iff the stage-1 p(yes) > 0.5 (max over the four type questions / the generic question).
Clean restored answers exist only for clean images that a rule flags (false alarms), so `always` is reported
on the degraded versions only. Clean never-restore answers are reused: e1 (OCR) and e0 (V*).
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import scoring  # noqa: E402

TYPES = ["defocus_blur", "lowlight", "rain", "haze_veil"]
QKEY = {"defocus_blur": "blur", "lowlight": "lowlight", "rain": "rain", "haze_veil": "haze"}
QUESTIONS = ["lowlight", "blur", "haze", "rain", "generic"]
SETS = [("mmerw_ocr", 2), ("vstar", 2), ("vstar", 3)]
CLEAN_NONE = {"mmerw_ocr": "e1/mmerw_ocr__clean__none", "vstar": "e0/vstar__clean__none"}
THR = 0.5
# runs restricted with run.py --ids_file (file suffix -> id list). If a set has any such run, every run of that
# set is cut to the subset, so all versions share the same questions (--full: ignore subset runs).
SUBSETS = ("+ids-ocr300", "+ids-ocr700")  # restricted runs (run.py --ids_file); together they can make up a full set
FULL = False


def load(rel):
    p = os.path.join(ROOT, "results", rel + "__deepeyes.jsonl")
    return {r["id"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else None


def files(bench, sev, v):
    if v == "clean":
        return {"decide": f"e6r/{bench}__clean__decide-e6any4", "none": CLEAN_NONE[bench],
                "global": f"e6r/{bench}__clean__global-foundir+ids-flagged_clean_{bench}"}
    c = f"{v}{sev}"
    return {k: f"e6r/{bench}__{c}__{pol}" for k, pol in
            (("decide", "decide-e6any4"), ("none", "none"), ("global", "global-foundir"))}


def collect(bench, sev):
    """{version: {'decide','none','global': {id: rec} or None}} for the versions with a decide run.

    A run may be split over several files (a full run and/or runs restricted with --ids_file, e.g. the 300-question
    OCR subset and its 700-question complement): their records are merged. Unless --full, every run of the set is
    then cut to the questions that have all cells (decide and none for every version, global for every degraded
    version that has a global run), so all versions share the same questions. --full reads full runs only, no cut."""
    out, used = {}, []
    sufs = ("",) if FULL else ("",) + SUBSETS
    for v in ["clean"] + TYPES:
        d = {}
        for k, rel in files(bench, sev, v).items():
            recs = None
            for suf in sufs:
                x = load(rel + suf)
                if x is not None:
                    recs = {**x, **(recs or {})}  # earlier files (the full run) win on duplicates
                    if suf and suf not in used:
                        used.append(suf)
            d[k] = recs
        if d["decide"] is not None:
            out[v] = d
    if FULL or not out:
        return out, []
    keep = None
    for v, d in out.items():
        kinds = ["decide", "none"] + (["global"] if v != "clean" and d["global"] is not None else [])
        for k in kinds:
            ids = set(d[k] or {})
            keep = ids if keep is None else keep & ids
    cut = any(d[k] is not None and set(d[k]) - keep for v, d in out.items() for k in d if not (v == "clean" and k == "global"))
    for d in out.values():
        for k in d:
            if d[k] is not None:
                d[k] = {i: r for i, r in d[k].items() if i in keep}
    return out, (used if cut or used else [])


def auroc(pos, neg):
    """P(score_pos > score_neg) + 0.5 P(tie) (Mann-Whitney)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return gt + 0.5 * eq


def ci(xs):
    a, lo, hi = scoring.bootstrap_ci(list(xs))
    return f"{a * 100:.1f} [{lo * 100:.1f}, {hi * 100:.1f}]"


def pct(x):
    return f"{x * 100:.1f}"


def fmt_p(p):
    return f"{p:.2g}" if p >= 1e-3 else f"{p:.0e}"


def decisions(D, v, rule):
    key = "p_any4" if rule == "any4" else "p_gen"
    return {i: r[key] > THR for i, r in D[v]["decide"].items()}


def outcome(D, v, i, restore):
    """Correctness of (version v, id i) under a restore decision; None if that cell was not run."""
    src = D[v]["global" if restore else "none"]
    if src is None or i not in src:
        return None
    return bool(src[i]["correct"])


def policy(D, v, i, name):
    if name == "never":
        return outcome(D, v, i, False)
    if name == "oracle":
        return outcome(D, v, i, v != "clean")
    if name == "always":
        return outcome(D, v, i, True)
    r = D[v]["decide"][i]
    return outcome(D, v, i, (r["p_any4"] if name == "any4" else r["p_gen"]) > THR)


def ids_of(D, keys):
    """Ids present in every version's runs of the given kinds (decide, none)."""
    s = None
    for d in D.values():
        k = set.intersection(*(set(d[x] or {}) for x in keys))
        s = k if s is None else s & k
    return sorted(s or [])


def complete(D, v, kind, ids):
    return D[v][kind] is not None and all(i in D[v][kind] for i in ids)


def report(pr):
    for bench, sev in SETS:
        D, used = collect(bench, sev)
        if "clean" not in D or len(D) < 2:
            pr(f"\n## {bench} severity {sev}: not enough runs yet ({', '.join(D) or 'none'})\n")
            continue
        ids = ids_of(D, ["decide"])
        vers = list(D)
        pr(f"\n## {bench} severity {sev} (decisions: n = {len(ids)} questions x {len(vers)} versions: {', '.join(vers)})\n")
        if used:
            pr(f"Runs merged from restricted runs ({', '.join(used)}); every version cut to the {len(ids)} questions "
               "that have all cells.\n")

        # 1) detection
        pr("### Detection: p(yes) > 0.5\n")
        pr("| version | any4 restore % | gen restore % | matching question yes % | AUROC any4 vs clean | AUROC gen vs clean | unparsed |")
        pr("|---|---|---|---|---|---|---|")
        cl = D["clean"]["decide"]
        for v in vers:
            R = [D[v]["decide"][i] for i in ids]
            a4 = np.mean([r["p_any4"] > THR for r in R])
            gn = np.mean([r["p_gen"] > THR for r in R])
            mq = "" if v == "clean" else pct(np.mean([(r["decide_p_yes"][QKEY[v]] or 0) > THR for r in R]))
            au4 = "" if v == "clean" else f"{auroc([r['p_any4'] for r in R], [cl[i]['p_any4'] for i in ids]):.3f}"
            aug = "" if v == "clean" else f"{auroc([r['p_gen'] for r in R], [cl[i]['p_gen'] for i in ids]):.3f}"
            unp = sum(not r["decide_parsed"] for r in R)
            pr(f"| {v} | {pct(a4)} | {pct(gn)} | {mq} | {au4} | {aug} | {unp} |")
        pr("\nOn clean, the restore % is the false-alarm rate.\n")
        pr("Mean p(yes) per question (cross-talk):\n")
        pr("| version | " + " | ".join(QUESTIONS) + " |")
        pr("|---|" + "---|" * len(QUESTIONS))
        for v in vers:
            R = [D[v]["decide"][i] for i in ids]
            pr(f"| {v} | " + " | ".join(f"{np.mean([r['decide_p_yes'][q] or 0 for r in R]):.2f}" for q in QUESTIONS) + " |")

        # 2) accuracy: only on versions with a complete never-restore run; a policy cell is shown only when
        # every answer it needs exists (no partial means)
        vers = [v for v in vers if D[v]["none"] is not None]
        ids = ids_of({v: D[v] for v in vers}, ["decide", "none"])
        if "clean" not in vers or len(vers) < 2 or not ids:
            pr("\n### Accuracy: no never-restore runs on a degraded version yet\n")
            continue
        pr(f"\n### Accuracy (%), composed per (id, version); n = {len(ids)} questions\n")
        cols = vers + ["pooled [95% CI]"]
        pr("| policy | " + " | ".join(cols) + " | missing cells |")
        pr("|---|" + "---|" * len(cols) + "---|")
        res = {}
        for name in ["never", "always", "oracle", "any4", "gen"]:
            cells, row, missing = [], [], 0
            for v in vers:
                if name == "always" and v == "clean":
                    row.append("n/a")
                    continue
                o = [policy(D, v, i, name) for i in ids]
                miss = sum(x is None for x in o)
                missing += miss
                row.append(pct(np.mean(o)) if not miss else "")
                cells += [((v, i), x) for i, x in zip(ids, o)]
            res[name] = dict(cells)
            pooled = "" if missing else ci([x for _, x in cells]) + (" (degraded only)" if name == "always" else "")
            pr(f"| {name} | " + " | ".join(row) + f" | {pooled} | {missing} |")
        pr("\nPaired comparisons on the pool (exact McNemar; n01 = first wrong & second right):\n")
        pr("| comparison | first | second | n01 | n10 | p |")
        pr("|---|---|---|---|---|---|")
        for a, b in [("never", "any4"), ("never", "gen"), ("any4", "oracle"), ("gen", "oracle"), ("any4", "gen"),
                     ("never", "oracle")]:
            if any(x is None for x in res[a].values()) or any(x is None for x in res[b].values()):
                pr(f"| {a} vs {b} | (incomplete) | | | | |")
                continue
            keys = list(res[a])
            n01, n10, p = scoring.mcnemar([res[a][k] for k in keys], [res[b][k] for k in keys])
            pr(f"| {a} vs {b} | {pct(np.mean([res[a][k] for k in keys]))} | {pct(np.mean([res[b][k] for k in keys]))} "
               f"| {n01} | {n10} | {fmt_p(p)} |")

        # 3) FoundIR itself
        pr("\n### FoundIR on the degraded versions (always vs never)\n")
        pr("| version | never | FoundIR | gain | n01 / n10 | p |")
        pr("|---|---|---|---|---|---|")
        for v in vers[1:]:
            if not complete(D, v, "global", ids):
                pr(f"| {v} | {pct(np.mean([D[v]['none'][i]['correct'] for i in ids]))} | (not run yet) | | | |")
                continue
            k = [i for i in ids if i in D[v]["global"]]
            a = [D[v]["none"][i]["correct"] for i in k]
            b = [D[v]["global"][i]["correct"] for i in k]
            n01, n10, p = scoring.mcnemar(a, b)
            pr(f"| {v} | {pct(np.mean(a))} | {pct(np.mean(b))} | {(np.mean(b) - np.mean(a)) * 100:+.1f} | {n01} / {n10} | {fmt_p(p)} |")
        cn = [D["clean"]["none"][i]["correct"] for i in ids]
        pr(f"\nClean, never restored: {pct(np.mean(cn))}.\n")

        # 4) what each wrong decision costs
        pr("### Cost of each wrong decision (rule any4 / gen)\n")
        pr("| rule | version | wrong decisions | acc as decided | acc if decided right |")
        pr("|---|---|---|---|---|")
        for rule in ("any4", "gen"):
            for v in vers:
                dec = decisions(D, v, rule)
                wrong = [i for i in ids if dec[i] != (v != "clean")]
                as_dec = [outcome(D, v, i, dec[i]) for i in wrong]
                right = [outcome(D, v, i, v != "clean") for i in wrong]
                ok = [(x, y) for x, y in zip(as_dec, right) if x is not None and y is not None]
                acc_d = pct(np.mean([x for x, _ in ok])) if ok else ""
                acc_r = pct(np.mean([y for _, y in ok])) if ok else ""
                pr(f"| {rule} | {v} | {len(wrong)} ({len(ok)} with both cells) | {acc_d} | {acc_r} |")

        # 5) cost
        pr("\n### Cost per image\n")
        dp = [D[v]["decide"][i]["decide_prompt_tokens"] for v in vers for i in ids]
        dt = [D[v]["decide"][i]["decide_time"] for v in vers for i in ids_of(D, ["decide"])]
        st = [D[v]["none"][i]["prompt_tokens"] for v in vers for i in ids]
        pr(f"- Stage 1 (5 queries): {np.mean(dp):.0f} prompt tokens (mostly cached image tokens), median {np.median(dt):.1f} s wall time "
           "(shared server, concurrency 2-6, so only indicative).")
        pr(f"- Stage 2 (DeepEyes, never restore): {np.mean(st):.0f} prompt tokens.")
        tl = os.path.join(ROOT, "results", "e6r", "foundir_time.tsv")
        if os.path.exists(tl):
            rows = [l.rstrip("\n").split("\t") for l in open(tl)]
            for v in vers[1:]:
                sec = [float(r[5]) for r in rows if r[0] == f"data/e6_degraded/{bench}/{v}{sev}"]
                if sec:
                    pr(f"- FoundIR on {v}{sev}: {np.mean(sec):.1f} s/image (n={len(sec)}, RTX 3090, fp16).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--full", action="store_true", help="ignore subset runs (e.g. OCR defocus on all 1000)")
    a = ap.parse_args()
    global FULL
    FULL = a.full
    lines = []

    def pr(s=""):
        print(s)
        lines.append(s)
    pr("# E6R summary: 5-question decision + FoundIR whole-image restoration (generated by explore/e6r_analyze.py)")
    report(pr)
    if a.write:
        with open(os.path.join(ROOT, "results", "e6r", "summary_full.md" if a.full else "summary.md"), "w") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
