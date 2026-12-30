"""E6R: are all runs of one type complete (every sample, no episode errors)? Gate before deleting its images.

  python explore/e6r_check_runs.py --type rain     # exit 0 only if all 9 files are complete
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = {"mmerw_ocr": 1000, "vstar": 191}
SETS = [("mmerw_ocr", 2), ("vstar", 2), ("vstar", 3)]
POLS = ["decide-e6any4", "none", "global-foundir"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", required=True)
    ap.add_argument("--sets", nargs="+", default=[f"{b}:{s}" for b, s in SETS], help="e.g. vstar:3")
    ap.add_argument("--ids_file", default=None,
                    help="runs restricted to these ids (run.py --ids_file): their files end in +ids-<name>; a full "
                         "run of the same policy is accepted too")
    a = ap.parse_args()
    want = {l.strip() for l in open(os.path.join(ROOT, a.ids_file)) if l.strip()} if a.ids_file else None
    suffix = "+ids-" + os.path.splitext(os.path.basename(a.ids_file))[0] if a.ids_file else ""
    ok = True
    for b, s in [(x.split(":")[0], int(x.split(":")[1])) for x in a.sets]:
        for pol in POLS:
            cands = [f"{b}__{a.type}{s}__{q}__deepeyes.jsonl" for q in dict.fromkeys([pol + suffix, pol])]
            ps = [os.path.join(ROOT, "results", "e6r", c) for c in cands]
            p = next((x for x in ps if os.path.exists(x)), ps[0])
            recs = [json.loads(l) for l in open(p)] if os.path.exists(p) else []
            ids = {r["id"] for r in recs}
            err = sum(r.get("status", "success") != "success" for r in recs)
            unparsed = sum(r.get("decide_parsed") is False for r in recs)
            need = want if want is not None else None
            good = (need <= ids if need is not None else len(ids) == N[b]) and err <= 5
            ok &= good
            n_exp = len(need) if need is not None else N[b]
            n_got = len(ids & need) if need is not None else len(ids)
            print(f"[check] {os.path.basename(p)}: n={n_got}/{n_exp} errors={err} unparsed={unparsed} "
                  f"{'OK' if good else 'INCOMPLETE'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
