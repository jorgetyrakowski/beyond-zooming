"""E8: find real degraded images in MME-RealWorld. Asks the E6 yes/no probes once per image (no added degradation).

  python explore/e8_scan.py --subtasks "OCR with Complex Context" Monitoring Autonomous_Driving
Results: results/e8/mmerw_scan__<model>.jsonl, one record per image (resumable). Summary: explore/e8_count.py.
"""
import argparse
import asyncio
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from openai import AsyncOpenAI

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "explore"))
from e6_probe import INFRA_ERRORS, make_input, probe_one  # noqa: E402


def images(subtasks):
    """{image path relative to data/mmerw: subtask} for the images on disk."""
    d = os.path.join(ROOT, "data", "mmerw")
    out = {}
    for it in json.load(open(os.path.join(d, "MME_RealWorld.json"))):
        if it["Subtask"] in subtasks and os.path.exists(os.path.join(d, it["Image"])):
            out[it["Image"]] = it["Subtask"]
    return out


async def main(a):
    client = AsyncOpenAI(api_key="EMPTY", base_url=a.api_url, timeout=1800)
    model = (await client.models.list()).data[0].id
    out_path = os.path.join(ROOT, "results", "e8", f"mmerw_scan__{os.path.basename(model.rstrip('/'))}.jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    done = {r["image"] for r in map(json.loads, open(out_path))} if os.path.exists(out_path) else set()
    todo = [(k, v) for k, v in sorted(images(a.subtasks).items()) if k not in done]
    print(f"[e8] {out_path}: {len(done)} done, {len(todo)} to go", flush=True)
    fout = open(out_path, "a")
    loop = asyncio.get_running_loop()
    pool = ProcessPoolExecutor(a.workers)
    sem = asyncio.Semaphore(a.concurrency)
    t0, n_done, errors = time.time(), 0, []

    async def one(img, subtask):
        nonlocal n_done
        async with sem:
            p = os.path.join(ROOT, "tmp", "e8", re.sub(r"[^\w]", "_", img) + ".png")
            await loop.run_in_executor(pool, make_input, os.path.join(ROOT, "data", "mmerw", img), img, "clean", p)
            try:
                rec = await probe_one(client, model, img, p, ["yn"])
            except Exception as e:
                if any(k in type(e).__name__ for k in INFRA_ERRORS):
                    errors.append(str(e))
                    if len(errors) >= 5:
                        os._exit(3)
                    return
                raise
            finally:
                if os.path.exists(p):
                    os.remove(p)
            rec.update(image=img, subtask=subtask)
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            n_done += 1
            if n_done % 100 == 0 or n_done == len(todo):
                el = time.time() - t0
                print(f"[e8] {n_done}/{len(todo)}  {el / n_done:.2f}s/image  "
                      f"eta {el / n_done * (len(todo) - n_done) / 60:.0f} min", flush=True)

    await asyncio.gather(*[one(k, v) for k, v in todo])
    fout.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--subtasks", nargs="+", default=["OCR with Complex Context", "Monitoring", "Autonomous_Driving"])
    p.add_argument("--api_url", default="http://127.0.0.1:18900/v1")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--workers", type=int, default=6)
    asyncio.run(main(p.parse_args()))
