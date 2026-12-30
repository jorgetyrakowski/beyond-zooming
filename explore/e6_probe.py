"""E6: can the model detect more degradation types? One record per (question image, condition).

For each image version it asks F1 (11-way naming, greedy, as E5a) and F2 (one yes/no question per type;
p(yes) from the first token's top logprobs). The image comes first in every message, so the first F2 query
fills vLLM's prefix cache and the other queries reuse the image tokens.

  python explore/e6_probe.py --bench vstar --conds clean haze_veil1 haze_veil2 ... --tag e6
Results: results/<tag>/<bench>__probe__<model>.jsonl (resumable on (id, cond)).
"""
import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from openai import AsyncOpenAI
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import agent, data, degrade, prompts, scoring  # noqa: E402

INFRA_ERRORS = ("APIConnectionError", "APITimeoutError", "InternalServerError", "ConnectError")


def parse_cond(c):
    if c == "clean":
        return "clean", 0
    m = re.fullmatch(r"([a-z_]+)(\d)", c)
    return m.group(1), int(m.group(2))


def make_input(image_path, sid, cond, out_path):
    """Degrade the whole image, resize it like the Qwen2.5-VL processor, save it. Runs in a worker process."""
    deg, sev = parse_cond(cond)
    img = degrade.apply(Image.open(image_path).convert("RGB"), deg, sev, key=sid)
    img = agent.to_model_size(img)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img.save(out_path, compress_level=1)
    return img.size


def p_yes(choice):
    """P(yes) / (P(yes) + P(no)) over the first token's top logprobs (case and spaces ignored)."""
    import math
    y = n = 0.0
    for t in choice.logprobs.content[0].top_logprobs:
        w = t.token.strip().lower()
        if w == "yes":
            y += math.exp(t.logprob)
        elif w == "no":
            n += math.exp(t.logprob)
    return (y / (y + n) if y + n > 0 else None), y + n


async def ask(client, model, url, text, **kw):
    return await client.chat.completions.create(
        model=model, temperature=0.0,
        messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "file://" + url}},
                                               {"type": "text", "text": text}]}], **kw)


async def probe_one(client, model, sid, url, formats):
    rec = {"yn": {}}
    yn_kw = dict(max_tokens=1, logprobs=True, top_logprobs=20)
    qs = (list(prompts.YN_QUESTIONS.items()) if "yn" in formats else []) + \
        (list(prompts.YN_LISTED.items()) if "listed" in formats else [])
    t0 = time.time()
    first = None
    if qs:  # first query alone: it fills the prefix cache for the others
        k, q = qs[0]
        first = await ask(client, model, url, q + prompts.YN_SUFFIX, **yn_kw)
        rec["prompt_tokens"] = first.usage.prompt_tokens
    jobs = [ask(client, model, url, q + prompts.YN_SUFFIX, **yn_kw) for _, q in qs[1:]]
    if "mc11" in formats:
        order = list(range(len(prompts.PROBE11)))
        random.Random(int(hashlib.md5(("probe11" + sid).encode()).hexdigest()[:8], 16)).shuffle(order)
        opts = [prompts.PROBE11[i][0] for i in order]
        labels = [prompts.PROBE11[i][1] for i in order]
        jobs.append(ask(client, model, url, prompts.PROBE_QUESTION + "\nOptions:" + prompts.format_options(opts),
                        max_tokens=64))
    resps = await asyncio.gather(*jobs)
    yn_resps = [first] + list(resps[:len(qs) - 1]) if qs else []
    for (k, _), r in zip(qs, yn_resps):
        p, mass = p_yes(r.choices[0])
        rec["yn"][k] = {"p_yes": p, "mass": mass, "tok": r.choices[0].message.content}
    if "mc11" in formats:
        txt = resps[-1].choices[0].message.content or ""
        letter = scoring.extract_choice(txt, opts)
        rec.update(mc_text=txt, mc_letter=letter, mc_pred=labels[ord(letter) - 65] if letter else None,
                   mc_order=labels)
        rec.setdefault("prompt_tokens", resps[-1].usage.prompt_tokens)
    rec["llm_time"] = time.time() - t0
    return rec


async def main(a):
    client = AsyncOpenAI(api_key="EMPTY", base_url=a.api_url, timeout=1800)
    model = a.model or (await client.models.list()).data[0].id
    samples = data.load_mmerw_ocr(n=a.n) if a.bench == "mmerw_ocr" else data.load(a.bench, n=a.n)
    if a.ids:
        keep = set(open(a.ids).read().split())
        samples = [s for s in samples if s.id in keep]
    out_dir = os.path.join(ROOT, "results", a.tag)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{a.bench}__probe__{os.path.basename(model.rstrip('/'))}.jsonl")
    done = set()
    if os.path.exists(out_path):
        done = {(r["id"], r["cond"]) for r in map(json.loads, open(out_path))}
    todo = [(s, c) for c in a.conds for s in samples if (s.id, c) not in done]
    print(f"[e6] {out_path}: {len(done)} done, {len(todo)} to go", flush=True)
    fout = open(out_path, "a")
    loop = asyncio.get_running_loop()
    pool = ProcessPoolExecutor(a.workers)
    sem = asyncio.Semaphore(a.concurrency)
    t0, n_done, errors = time.time(), 0, []

    async def one(s, c):
        nonlocal n_done
        async with sem:
            p = os.path.join(ROOT, "tmp", a.tag, re.sub(r"[^\w]", "_", f"{a.bench}_{c}_{s.id}") + ".png")
            size = await loop.run_in_executor(pool, make_input, s.image_path, s.id, c, p)
            try:
                rec = await probe_one(client, model, s.id, p, a.formats)
            except Exception as e:
                if any(k in type(e).__name__ for k in INFRA_ERRORS):
                    errors.append(str(e))
                    print(f"[e6] infra error {e}", flush=True)
                    if len(errors) >= 5:
                        os._exit(3)
                    return
                raise
            finally:
                if os.path.exists(p):
                    os.remove(p)
            deg, sev = parse_cond(c)
            rec.update(id=s.id, bench=a.bench, category=s.category, cond=c, deg=deg, sev=sev,
                       family=degrade.FAMILY[deg], model_input_size=size)
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            n_done += 1
            if n_done % 50 == 0 or n_done == len(todo):
                el = time.time() - t0
                print(f"[e6] {n_done}/{len(todo)}  {el / n_done:.2f}s/item  eta {el / n_done * (len(todo) - n_done) / 60:.0f} min",
                      flush=True)

    await asyncio.gather(*[one(s, c) for s, c in todo])
    fout.close()
    pool.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--bench", default="vstar", choices=["vstar", "mmerw_ocr"])
    p.add_argument("--n", type=int, default=None, help="vstar: first n; mmerw_ocr: stratified n (300 is a subset of 1000)")
    p.add_argument("--ids", default=None, help="file of sample ids: probe only these")
    p.add_argument("--conds", nargs="+", required=True)
    p.add_argument("--formats", nargs="+", default=["mc11", "yn"], choices=["mc11", "yn", "listed"])
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--api_url", default="http://localhost:18900/v1")
    p.add_argument("--model", default=None)
    p.add_argument("--tag", default="e6")
    asyncio.run(main(p.parse_args()))
