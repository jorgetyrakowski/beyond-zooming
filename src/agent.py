"""DeepEyes-style multi-turn tool loop against a vLLM OpenAI server, with restoration policies.

Faithful to third_party/DeepEyes/eval/eval_vstar.py (prompts, temperature 0, crop of the input image
with absolute bbox, smart_resize of the crop with MIN_PIXELS only) but:
  * bboxes are mapped back to the full-resolution input when the model saw a resized image
    (eval_hrbench.py defines map_box but never uses it);
  * tool calls are parsed with json.loads instead of eval();
  * images are passed as file:// URLs (lossless PNG) instead of base64.

Policies (cfg.policy):
  none            DeepEyes as released (zoom only)
  forced          every zoom crop goes through cfg.tool
  oracle          every zoom crop goes through the tool matched to the true degradation family
  rule            every zoom crop is classified by rules.py and restored with the matched tool
  global          the whole input image is restored with cfg.tool before the episode
  rule_global     rules.py classifies the WHOLE degraded image; matched restorer applied globally
  prompt_generic  image_restore_tool exposed in the prompt; implementation = cfg.restore_impl
  prompt_typed    typed image_restore_tool (degradation arg) exposed; impl = FAMILY_TOOL[arg]
  placebo         image_restore_tool exposed but returns the crop unchanged
  probe_global    E7 design A: the E6 yes/no probes pick the type (cfg.decisions), its restorer runs on the whole image
  prompt_typed7   E7 design B1: typed tool over the E6 types; the called restorer runs on the boxed region
  prompt_typed7_global  E7 design B2: same tool; the call swaps in the whole restored image (precomputed cache;
                  a miss is queued to cfg.defer_queue and the episode is not recorded)
  placebo7        the typed-7 tool, returning the region unchanged
  clean_crop      upper bound for crop restoration: every zoom crop is replaced by the same region of the
                  CLEAN image at its original resolution (a perfect restorer)

Orthogonal options (OCR phase):
  cfg.crop_tool   restore every zoom crop with this tool on top of the policy (typically `global`): the crop is
                  taken from the DEGRADED image (the original evidence) at the zoomed region, while the model
                  navigates the globally restored image. `clean` = the same region of the clean image (ceiling).
  cfg.box_map     {id: (box, input_size)}: the FIRST zoom box is replaced by this box (e.g. where the model
                  zoomed on the clean image), mapped to the current input size. Separates "wrong place" from
                  "unreadable detail".
"""
import asyncio
import json
import math
import os
import re
import shutil
import time

from PIL import Image

from . import degrade, prompts, restorers, rules

IMAGE_FACTOR = 28
MIN_PIXELS = 4 * 28 * 28
MAX_PIXELS = 16384 * 28 * 28

_restore_lock = asyncio.Lock()
TYPED7 = ("prompt_typed7", "prompt_typed7_global", "placebo7")


class Deferred(Exception):
    """Design B2 needs a whole-image restoration that is not cached yet."""


def smart_resize(height, width, factor=IMAGE_FACTOR, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS):
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


GLOBAL_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "cache", "global")


def global_cache_path(sid, degradation, severity, tool):
    return os.path.join(GLOBAL_CACHE, tool, f"{degradation}{severity}", re.sub(r"[^\w]", "_", sid) + ".png")


CROP_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "cache", "crops")


def crop_cache_path(sid, degradation, severity, tool, box):
    """Restored crop of the DEGRADED image at `box` (degraded-image pixels); filled by scripts/precompute_crops.py."""
    tag = "_".join(str(int(v)) for v in box)
    return os.path.join(CROP_CACHE, tool, f"{degradation}{severity}", re.sub(r"[^\w]", "_", sid) + f"__{tag}.png")


def map_box(box, src_size, dst_size):
    fx, fy = dst_size[0] / src_size[0], dst_size[1] / src_size[1]
    b = (round(box[0] * fx), round(box[1] * fy), round(box[2] * fx), round(box[3] * fy))
    return (max(0, b[0]), max(0, b[1]), min(dst_size[0], max(b[2], b[0] + 1)), min(dst_size[1], max(b[3], b[1] + 1)))


def to_model_size(img):
    """Resize exactly like the Qwen2.5-VL processor would, so the server does not resize again."""
    w, h = img.size
    nh, nw = smart_resize(h, w)
    return img if (nw, nh) == (w, h) else img.resize((nw, nh), Image.BICUBIC)


def vis_tokens(img):
    return (img.size[0] // 28) * (img.size[1] // 28)


def parse_bbox(args, W, H, sx, sy):
    """Map a model bbox (model-input coords) to full-res input coords; mimic maybe_resize_bbox."""
    b = args.get("bbox_2d", args.get("bbox"))
    if b is None or len(b) != 4:
        raise ValueError("bbox_2d must have 4 numbers")
    l, t, r, btm = [float(v) for v in b]
    l, r = l * sx, r * sx
    t, btm = t * sy, btm * sy
    l, t, r, btm = max(0, l), max(0, t), min(W, r), min(H, btm)
    if not (l < r and t < btm):
        raise ValueError(f"invalid bbox {b}")
    w, h = r - l, btm - t
    min_side = 28
    if min(w, h) < min_side:  # enlarge around the centre like visual_toolbox_v2.maybe_resize_bbox
        cx, cy = (l + r) / 2, (t + btm) / 2
        ratio = min_side / min(w, h)
        nw, nh = min(W, 2 * math.ceil(w * ratio / 2)), min(H, 2 * math.ceil(h * ratio / 2))
        # keep the enlarged box inside the image by shifting it (not clipping it)
        l = min(max(0, math.floor(cx - nw / 2)), W - nw)
        t = min(max(0, math.floor(cy - nh / 2)), H - nh)
        r, btm = l + nw, t + nh
    return int(round(l)), int(round(t)), int(round(r)), int(round(btm))


def crop_for_model(img):
    """DeepEyes eval: smart_resize of the crop (only upsamples crops below MIN_PIXELS)."""
    w, h = img.size
    nh, nw = smart_resize(h, w)
    return img.resize((nw, nh), Image.BICUBIC)


async def _restore(tool, img, whole_image=False, kernel=None):
    async with _restore_lock:
        t0 = time.time()
        out = await asyncio.to_thread(restorers.apply, tool, img, whole_image, kernel)
        return out, time.time() - t0


class Episode:
    def __init__(self, client, model, sample, cfg, work_dir):
        self.client, self.model, self.s, self.cfg = client, model, sample, cfg
        self.dir = work_dir
        os.makedirs(self.dir, exist_ok=True)
        self.n_img = 0
        # per-sample degradation (differs from the run-level one only for the 'mixed' set)
        self.deg, self.sev = degrade.resolve(cfg.degradation, cfg.severity, sample.id)
        self._zoomed = False
        self.log = {"deg": self.deg, "sev": self.sev, "tool_calls": [], "assistant": [], "prompt_tokens": 0, "completion_tokens": 0,
                    "visual_tokens": 0, "restore_time": 0.0, "llm_time": 0.0}

    def _save(self, img):
        p = os.path.join(self.dir, f"{self.n_img}.png")
        self.n_img += 1
        img.save(p, compress_level=1)
        self.log["visual_tokens"] += vis_tokens(img)
        return {"type": "image_url", "image_url": {"url": "file://" + os.path.abspath(p)}}

    def _cond(self):
        return "clean" if self.deg in (None, "clean") or not self.sev else f"{self.deg}{self.sev}"

    def _family(self):
        return degrade.FAMILY.get(self.deg.split("+")[0], "clean") if self.deg else "clean"

    async def _restore_crop(self, tool, box, rec):
        """Restore the DEGRADED image's region `box` (degraded pixels) with `tool`, using the precomputed cache."""
        p = crop_cache_path(self.s.id, self.deg, self.sev, tool, box)
        if os.path.exists(p):
            rec["crop_cache"] = "hit"
            return Image.open(p).convert("RGB")
        rec["crop_cache"] = "miss"
        out, dt = await _restore(tool, self.degraded.crop(box), kernel=self.kernel)
        self.log["restore_time"] += dt
        return out

    async def _zoom_postprocess(self, crop, rec):
        pol = self.cfg.policy
        ct = getattr(self.cfg, "crop_tool", None)
        if ct:
            box = map_box(rec["box"], (self.W, self.H), self.degraded.size)
            if ct == "clean":
                rec["applied"] = "crop:clean"
                return [self.clean.crop(map_box(rec["box"], (self.W, self.H), self.clean.size))]
            rec["applied"] = f"crop:{ct}"
            return [await self._restore_crop(ct, box, rec)]
        tool = None
        if pol == "forced":
            tool = self.cfg.tool
        elif pol == "oracle":
            tool = restorers.FAMILY_TOOL[self._family()]
        elif pol == "clean_crop":
            fx, fy = self.clean.size[0] / self.W, self.clean.size[1] / self.H
            b = rec["box"]
            rec["applied"] = "clean_crop"
            return [self.clean.crop((round(b[0] * fx), round(b[1] * fy), round(b[2] * fx), round(b[3] * fy)))]
        elif pol == "rule":
            feat = rules.features(crop)
            fam = rules.classify(feat, self.cfg.rules)
            rec["rule_features"], rec["rule_family"] = feat, fam
            tool = restorers.FAMILY_TOOL[fam]
        if tool is None or tool == "identity":
            return [crop]
        if self.full is self.degraded:      # plain crop policies: the crop IS a degraded region -> cacheable
            restored = await self._restore_crop(tool, tuple(rec["box"]), rec)
        else:
            restored, dt = await _restore(tool, crop, kernel=self.kernel)
            self.log["restore_time"] += dt
        rec["applied"] = tool
        return [crop, restored] if self.cfg.return_both else [restored]

    async def _typed7(self, args, box, crop, rec):
        """E7 designs B1 / B2 / placebo7: the restorer named by the model's `degradation` argument."""
        arg = str(args.get("degradation", "")).strip().lower()
        fam = restorers.restorers_e7.TYPED7_ARG_FAMILY.get(arg)
        tool = None if self.cfg.policy == "placebo7" else restorers.restorers_e7.FAMILY_E7.get(fam)
        rec["typed_arg"], rec["applied"] = arg, tool or "identity"
        if tool is None:
            return [crop]
        if self.cfg.policy == "prompt_typed7":
            restored, dt = await _restore(tool, crop)
            self.log["restore_time"] += dt
            return [restored]
        cache = global_cache_path(self.s.id, self.deg, self.sev, tool)
        if not os.path.exists(cache):
            with open(self.cfg.defer_queue, "a") as f:
                f.write(json.dumps({"id": self.s.id, "image": self.s.image_path, "deg": self.deg, "sev": self.sev,
                                    "tool": tool}) + "\n")
            raise Deferred(tool)
        self.full = Image.open(cache).convert("RGB")  # later zooms crop the restored image
        return [self.full.crop(box)]

    async def _tool(self, name, args, rec):
        crop_box = parse_bbox(args, self.W, self.H, self.sx, self.sy)
        bm = getattr(self.cfg, "box_map", None)
        if bm and name == "image_zoom_in_tool" and not self._zoomed and self.s.id in bm:
            box, size = bm[self.s.id]
            rec["model_box"] = crop_box
            crop_box = map_box(box, size, (self.W, self.H))
            rec["box_override"] = True
        if name == "image_zoom_in_tool":
            self._zoomed = True
        rec["box"] = crop_box
        crop = self.full.crop(crop_box)
        rec["crop_size"] = crop.size
        if name == "image_zoom_in_tool":
            imgs = await self._zoom_postprocess(crop, rec)
        elif name == "image_restore_tool" and self.cfg.policy in TYPED7:
            imgs = await self._typed7(args, crop_box, crop, rec)
        elif name == "image_restore_tool" and self.cfg.policy in ("prompt_generic", "prompt_typed", "placebo"):
            tool = None
            if self.cfg.policy == "placebo":
                tool = "identity"
            elif self.cfg.policy == "prompt_typed":
                arg = str(args.get("degradation", "")).strip().lower()
                fam = restorers.TYPED_ARG_FAMILY.get(arg)
                rec["typed_arg"] = arg
                tool = restorers.FAMILY_TOOL[fam] if fam else None
            if tool is None:  # generic tool, or typed tool called with an invalid degradation
                impl = self.cfg.restore_impl
                tool = restorers.FAMILY_TOOL[self._family()] if impl == "oracle" else impl
            rec["applied"] = tool
            if tool == "identity":
                imgs = [crop]
            else:
                restored, dt = await _restore(tool, crop)
                self.log["restore_time"] += dt
                imgs = [crop, restored] if self.cfg.return_both else [restored]
        else:
            raise ValueError(f"Unknown tool name: {name}")
        return [crop_for_model(im) for im in imgs]

    async def run(self):
        cfg, s = self.cfg, self.s
        t_start = time.time()
        clean = Image.open(s.image_path).convert("RGB")
        full = degrade.apply(clean, self.deg, self.sev, key=s.id)
        self.degraded = full
        self.kernel = degrade.kernel(self.deg, self.sev, s.id, full.size)
        tool = None
        if cfg.policy == "global":
            tool = restorers.FAMILY_TOOL[self._family()] if cfg.tool == "oracle" else cfg.tool
        elif cfg.policy == "rule_global":
            feat = rules.features(full)
            fam = rules.classify(feat, cfg.rules)
            self.log["rule_features"], self.log["rule_family"] = feat, fam
            tool = restorers.FAMILY_TOOL[fam]
        elif cfg.policy == "probe_global":
            fam = cfg.decisions.get(f"{s.id}|{self._cond()}")
            self.log["probe_family"] = fam
            tool = restorers.restorers_e7.FAMILY_E7.get(fam)
        self.log["global_tool"] = tool
        if tool is not None and tool != "identity":
            cache = global_cache_path(s.id, self.deg, self.sev, tool)
            if os.path.exists(cache):
                full = Image.open(cache).convert("RGB")
            else:
                full, dt = await _restore(tool, full, whole_image=True, kernel=self.kernel)
                # global baseline restores the whole image back to its ORIGINAL resolution (never larger),
                # except KEEP_SIZE tools (bicubic_x2: deployable, the original size is unknown)
                full = restorers.fit_to(full, clean.size, tool)
                self.log["restore_time"] += dt
                os.makedirs(os.path.dirname(cache), exist_ok=True)
                full.save(cache + ".tmp.png", compress_level=1)
                os.replace(cache + ".tmp.png", cache)
        self.clean = clean if cfg.policy == "clean_crop" or getattr(cfg, "crop_tool", None) == "clean" else None
        del clean
        self.full = full
        self.W, self.H = full.size
        model_img = to_model_size(full)
        self.sx, self.sy = self.W / model_img.size[0], self.H / model_img.size[1]
        self.log["input_size"] = full.size
        self.log["model_input_size"] = model_img.size

        mode = {"prompt_generic": "restore_generic", "prompt_typed": "restore_typed", "placebo": "placebo",
                **{p: "restore_typed7" for p in TYPED7}}.get(cfg.policy, "zoom")
        system, user_suffix, resp_suffix = prompts.build(mode)
        q = prompts.QUESTION_TMPL.format(question=s.question, options=prompts.format_options(s.options)) + user_suffix
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": [self._save(model_img), {"type": "text", "text": q}]}]
        text, status = "", "success"
        try:
            for turn in range(cfg.max_turns + 1):
                t0 = time.time()
                resp = await self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=0.0, max_tokens=cfg.max_tokens,
                    stop=["</tool_call>"], extra_body={"include_stop_str_in_output": True, "skip_special_tokens": False})
                self.log["llm_time"] += time.time() - t0
                self.log["prompt_tokens"] += resp.usage.prompt_tokens
                self.log["completion_tokens"] += resp.usage.completion_tokens
                text = resp.choices[0].message.content or ""
                self.log["assistant"].append(text)
                if "<answer>" in text and "</answer>" in text:
                    break
                m = re.findall(r"<tool_call>(.*?)(?:</tool_call>|$)", text, re.S)
                if not m or turn == cfg.max_turns:
                    break
                rec = {"turn": turn}
                try:
                    call = json.loads(m[-1].strip())
                    name, args = call["name"], call.get("arguments", {})
                    rec.update(name=name, args=args)
                    imgs = await self._tool(name, args, rec)
                    content = [{"type": "text", "text": "<tool_response>"}] + [self._save(im) for im in imgs] + \
                              [{"type": "text", "text": resp_suffix}, {"type": "text", "text": "</tool_response>"}]
                except Deferred:
                    raise
                except Exception as e:  # malformed call -> error message, like the training env
                    rec["error"] = str(e)
                    content = f"Error: {e}"
                self.log["tool_calls"].append(rec)
                messages += [{"role": "assistant", "content": text}, {"role": "user", "content": content}]
        except Deferred:
            status = "deferred"
        except Exception as e:
            status = f"error: {type(e).__name__}: {str(e)[:300]}"
        ans = re.findall(r"<answer>(.*?)</answer>", text, re.S)
        pred = ans[-1].strip() if ans else text.strip()[-300:]
        self.log.update(status=status, pred=pred, has_answer=bool(ans), time=time.time() - t_start)
        if not cfg.keep_images:
            shutil.rmtree(self.dir, ignore_errors=True)
        return self.log


async def probe(client, model, sample, cfg, work_dir, region="full"):
    """E5a: ask the model which degradation affects the image (or the GT target crop)."""
    os.makedirs(work_dir, exist_ok=True)
    deg, sev = degrade.resolve(cfg.degradation, cfg.severity, sample.id)
    full = degrade.apply(Image.open(sample.image_path).convert("RGB"), deg, sev, key=sample.id)
    if region == "target" and sample.meta.get("bbox"):
        # V* bbox = [x, y, w, h] in original pixels; rescale if the image was downsampled
        x, y, w, h = sample.meta["bbox"][0]
        f = full.size[0] / Image.open(sample.image_path).size[0]
        pad = 0.5 * max(w, h)
        img = full.crop((max(0, (x - pad) * f), max(0, (y - pad) * f),
                         min(full.size[0], (x + w + pad) * f), min(full.size[1], (y + h + pad) * f)))
        img = crop_for_model(img)
    else:
        img = to_model_size(full)
    p = os.path.join(work_dir, "probe.png")
    img.save(p, compress_level=1)
    # shuffle the option order per sample to cancel position bias
    import hashlib
    import random
    order = list(range(len(prompts.PROBE_OPTIONS)))
    random.Random(int(hashlib.md5(("probe" + sample.id).encode()).hexdigest()[:8], 16)).shuffle(order)
    opts = [prompts.PROBE_OPTIONS[i] for i in order]
    q = prompts.PROBE_QUESTION + "\nOptions:" + prompts.format_options(opts)
    resp = await client.chat.completions.create(
        model=model, temperature=0.0, max_tokens=64,
        messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "file://" + p}},
                                               {"type": "text", "text": q}]}])
    shutil.rmtree(work_dir, ignore_errors=True)
    return resp.choices[0].message.content or "", opts, [prompts.PROBE_LABELS[i] for i in order]
