"""Run one experimental condition and append results to a resumable jsonl.

Example:
  python run.py --bench vstar --policy none --tag e0_keep --keep_order
  python run.py --bench vstar --degradation lowres --severity 2 --policy forced --tool sr_esrgan --tag e2
"""
import argparse
import asyncio
import json
import os
import re
import sys
import time

from openai import AsyncOpenAI

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src import agent, data, prompts, rules, scoring  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
INFRA_ERRORS = ("APIConnectionError", "APITimeoutError", "InternalServerError", "ConnectError",
                "RemoteProtocolError", "ServiceUnavailable")


def cond_name(a):
    deg = a.degradation if a.degradation in (None, "clean") or a.degradation.startswith("mixed") \
        else f"{a.degradation}{a.severity}"
    pol = a.policy
    if a.policy in ("forced", "global"):
        pol += f"-{a.tool}"
    if a.policy in ("rule", "rule_global", "hybrid_global") and a.rules_path:
        pol += "-" + os.path.splitext(os.path.basename(a.rules_path))[0]
    if a.policy in ("prompt_generic", "prompt_global"):
        pol += f"-{a.restore_impl}"
    if a.policy == "self_global":
        pol += f"-{a.decide_prompt}-{a.tool}"
    if a.policy == "decide":
        pol += f"-{a.decide_prompt}"
    if a.policy in ("self_global", "decide") and getattr(a, "decide_threshold", 0.5) != 0.5:
        pol += f"-t{a.decide_threshold:g}"
    if a.policy == "hybrid_global":
        pol += f"-{a.decide_prompt}-{a.sr_tool}-{a.tool}"
    if getattr(a, "crop_tool", None):
        pol += f"+crop-{a.crop_tool}"
    if getattr(a, "box_from", None):
        pol += f"+box-{a.box_from_name}"
    if a.return_both:
        pol += "-both"
    if a.policy == "probe":
        pol += f"-{a.probe_region}"
    if getattr(a, "agent", "deepeyes") != "deepeyes":
        pol += f"+{a.agent}"
    if getattr(a, "ids_file", None):
        pol += "+ids-" + os.path.splitext(os.path.basename(a.ids_file))[0]
    return f"{a.bench}__{deg}__{pol}"


def load_box_map(path):
    """{id: (first zoom box, input size)} from a result file (e.g. the clean run)."""
    out = {}
    for r in map(json.loads, open(path)):
        zs = [c for c in r.get("tool_calls", []) if c.get("box") and c.get("name") == "image_zoom_in_tool"]
        if zs:
            out[r["id"]] = (zs[0]["box"], r["input_size"])
    return out


async def main(a):
    client = AsyncOpenAI(api_key="EMPTY", base_url=a.api_url, timeout=1800)
    model = a.model or (await client.models.list()).data[0].id
    samples = data.load(a.bench, keep_order=a.keep_order, n=a.n)
    if a.ids:  # a subset that a later run without --ids extends in the same result file
        keep = set(open(a.ids).read().split())
        samples = [s for s in samples if s.id in keep]
    if a.ids_file:
        keep = {l.strip() for l in open(a.ids_file) if l.strip()}
        samples = [s for s in samples if s.id in keep]
    out_dir = os.path.join(ROOT, "results", a.tag)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, cond_name(a) + f"__{os.path.basename(model.rstrip('/'))}.jsonl")
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)["id"] for l in open(out_path)}
    todo = [s for s in samples if s.id not in done]
    print(f"[run] {out_path}: {len(done)} done, {len(todo)} to go", flush=True)
    a.rules = rules.load_rules(a.rules_path)
    a.box_map = load_box_map(a.box_from) if a.box_from else None
    a.decisions = json.load(open(a.decisions)) if a.decisions else None
    a.defer_queue = os.path.join(out_dir, "defer_queue.jsonl")
    deferred = []
    sem = asyncio.Semaphore(a.concurrency)
    fout = open(out_path, "a")
    t0, n_done = time.time(), 0
    infra_errors = []

    async def one(s):
        nonlocal n_done
        async with sem:
            # model name in the path: two models evaluated on the same condition at once must not share image files
            wd = os.path.join(ROOT, "tmp", a.tag, re.sub(r"[^\w]", "_", cond_name(a) + "_" +
                                                         os.path.basename(model.rstrip("/")) + "_" + s.id))
            if a.policy == "decide":
                try:
                    d = await agent.decide_only(client, model, s, a, wd)
                except Exception as e:
                    if any(k in type(e).__name__ for k in INFRA_ERRORS):
                        print(f"[run] infra error {e}", flush=True)
                        infra_errors.append(str(e))
                        if len(infra_errors) >= 5:
                            os._exit(3)
                        return
                    raise
                true_degraded = a.degradation not in (None, "clean")
                rec = {"id": s.id, "restore": d["restore"], **d, "true_degraded": true_degraded,
                       "correct": d["restore"] == true_degraded}   # correct = right decision
            elif a.policy == "probe":
                try:
                    txt, opts, labels = await agent.probe(client, model, s, a, wd, a.probe_region)
                except Exception as e:
                    if any(k in type(e).__name__ for k in INFRA_ERRORS):
                        print(f"[run] infra error {e}", flush=True)
                        infra_errors.append(str(e))
                        if len(infra_errors) >= 5:
                            os._exit(3)
                        return
                    raise
                letter = scoring.extract_choice(txt, opts)
                fam = "clean" if a.degradation in (None, "clean") else \
                    agent.degrade.FAMILY[a.degradation.split("+")[0]]
                rec = {"id": s.id, "pred": txt, "pred_letter": letter,
                       "pred_family": labels[ord(letter) - 65] if letter else None,
                       "true_family": fam}
                rec["correct"] = rec["pred_family"] == fam
            else:
                log = await agent.Episode(client, model, s, a, wd).run()
                if log["status"] == "deferred":  # B2: restoration queued; resume after precomputing it
                    deferred.append(s.id)
                    return
                if any(k in log["status"] for k in INFRA_ERRORS):
                    # server problem, not a model failure: do not record (resume retries it)
                    infra_errors.append(log["status"])
                    print(f"[run] infra error on {s.id}: {log['status'][:200]}", flush=True)
                    if len(infra_errors) >= 5:
                        print("[run] too many infra errors, aborting", flush=True)
                        os._exit(3)
                    return
                letter = scoring.extract_choice(log["pred"], s.options)
                rec = {"id": s.id, "category": s.category, "answer": s.answer, "pred_letter": letter,
                       "correct": letter == s.answer, **log}
            rec["cond"] = cond_name(a)
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            n_done += 1
            if n_done % 20 == 0 or n_done == len(todo):
                el = time.time() - t0
                print(f"[run] {n_done}/{len(todo)}  {el / n_done:.2f}s/sample", flush=True)

    await asyncio.gather(*[one(s) for s in todo])
    fout.close()
    if deferred:
        print(f"[run] {len(deferred)} episodes deferred (restorations queued in {a.defer_queue})", flush=True)
    recs = [json.loads(l) for l in open(out_path)]
    acc, lo, hi = scoring.bootstrap_ci([r["correct"] for r in recs])
    if a.policy == "decide":
        unparsed = sum(not r["decide_parsed"] for r in recs) / len(recs)
    else:
        unparsed = sum(r["pred_letter"] is None for r in recs) / len(recs)
    extra = ""
    if a.policy == "decide":
        extra = f" restore_rate={sum(r['restore'] for r in recs) / len(recs) * 100:.1f}%"
    elif a.policy != "probe":
        nz = sum(sum(c.get("name") == "image_zoom_in_tool" for c in r["tool_calls"]) for r in recs) / len(recs)
        nr = sum(sum(c.get("name") == "image_restore_tool" for c in r["tool_calls"]) for r in recs) / len(recs)
        err = sum(r["status"] != "success" for r in recs)
        extra = f" zoom/sample={nz:.2f} restore/sample={nr:.2f} errors={err}"
        if a.policy == "self_global":
            extra += f" restore_rate={sum(bool(r.get('restore')) for r in recs) / len(recs) * 100:.1f}%"
        if a.policy == "hybrid_global":
            extra += (f" size_rule={sum(bool(r.get('size_rule')) for r in recs) / len(recs) * 100:.1f}%"
                      f" restore_rate={sum(bool(r.get('global_tool')) for r in recs) / len(recs) * 100:.1f}%")
    print(f"[result] {cond_name(a)} n={len(recs)} acc={acc * 100:.2f} [{lo * 100:.1f},{hi * 100:.1f}] "
          f"unparsed={unparsed * 100:.1f}%{extra}", flush=True)


def check_args(a):
    """Argument combinations argparse cannot express; returns an error message or None."""
    if a.policy in ("self_global", "hybrid_global") and a.tool in (None, "identity"):
        return f"--policy {a.policy} requires --tool (e.g. deblur_motion)"
    if (a.severity and a.degradation not in (None, "clean", "none") and not a.degradation.startswith("mixed")
            and a.degradation.split("+")[0] not in agent.degrade.FUNCS and not a.image_root):
        return f"--degradation {a.degradation} has no synthesiser here: give --image_root (pre-made images)"
    if a.policy == "hybrid_global" and not a.rules_path:
        return "--policy hybrid_global requires --rules_path (its short_side_max is the size rule)"
    return None


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--bench", default="vstar")
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--keep_order", action="store_true", help="original option order (V*: answer always A)")
    p.add_argument("--degradation", default="clean")
    p.add_argument("--severity", type=int, default=0)
    p.add_argument("--policy", default="none",
                   choices=["none", "forced", "oracle", "rule", "clean_crop", "global", "prompt_generic", "prompt_typed",
                            "placebo", "probe", "rule_global", "probe_global", "prompt_typed7",
                            "prompt_typed7_global", "placebo7",
                            "self_global", "decide", "hybrid_global", "prompt_global"])
    p.add_argument("--ids", default=None, help="file with one sample id per line: run only these")
    p.add_argument("--decisions", default=None, help="probe_global: json {id|cond: family or null}")
    p.add_argument("--tool", default="identity")
    p.add_argument("--sr_tool", default="bicubic", help="hybrid_global: restorer when the size rule fires")
    p.add_argument("--restore_impl", default="oracle", help="implementation behind the generic restore tool")
    p.add_argument("--return_both", action="store_true", help="return original + restored crop")
    p.add_argument("--rules_path", default=None)
    p.add_argument("--crop_tool", default=None,
                   help="also restore every zoom crop (from the degraded image) with this tool; 'clean' = ceiling")
    p.add_argument("--box_from", default=None,
                   help="result file whose first zoom box replaces the model's first zoom box (e.g. the clean run)")
    p.add_argument("--probe_region", default="full", choices=["full", "target"])
    p.add_argument("--decide_prompt", default="yn", choices=list(agent.DECIDE_VARIANTS),
                   help="stage-1 decision prompt for self_global / decide")
    p.add_argument("--decide_threshold", type=float, default=0.5,
                   help="e6any4 / e6gen: restore iff p(yes) > threshold")
    p.add_argument("--image_root", default=None,
                   help="read degraded images from <root>/<bench>/<deg><sev>/<id>.png instead of synthesising them")
    p.add_argument("--ids_file", default=None, help="only run the sample ids listed in this file (one per line)")
    p.add_argument("--agent", default="deepeyes", choices=["deepeyes", "plain"],
                   help="plain: single-turn answer, no system prompt, no tools (base models)")
    p.add_argument("--max_turns", type=int, default=10)
    p.add_argument("--max_tokens", type=int, default=4096)
    p.add_argument("--keep_images", action="store_true")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--api_url", default="http://localhost:18900/v1")
    p.add_argument("--model", default=None)
    p.add_argument("--tag", default="debug")
    return p


if __name__ == "__main__":
    p = build_parser()
    a = p.parse_args()
    if (err := check_args(a)):
        p.error(err)
    # short name of the box source for the output file name, e.g. results/e1/mmerw_ocr__clean__none... -> e1clean
    a.box_from_name = None
    if a.box_from:
        parts = os.path.normpath(a.box_from).split(os.sep)
        a.box_from_name = parts[-2] + os.path.basename(a.box_from).split("__")[1]
    asyncio.run(main(a))
