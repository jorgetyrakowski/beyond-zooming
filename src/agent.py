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
  self_global     stage 1: a separate single-turn query (decide()) asks the model whether the whole image
                  should be restored; if yes, cfg.tool is applied globally (Experiment B)
  hybrid_global   B3: a no-reference size rule first (short side < cfg.rules["short_side_max"] -> cfg.sr_tool,
                  low resolution is invisible to the model); otherwise the self_global stage-1 query decides
                  whether cfg.tool (deblurring) is applied globally
  prompt_generic  image_restore_tool exposed in the prompt; implementation = cfg.restore_impl
  prompt_typed    typed image_restore_tool (degradation arg) exposed; impl = FAMILY_TOOL[arg]
  placebo         image_restore_tool exposed but returns the crop unchanged
  probe_global    E7 design A: the E6 yes/no probes pick the type (cfg.decisions), its restorer runs on the whole image
  prompt_typed7   E7 design B1: typed tool over the E6 types; the called restorer runs on the boxed region
  prompt_typed7_global  E7 design B2: same tool; the call swaps in the whole restored image (precomputed cache;
                  a miss is queued to cfg.defer_queue and the episode is not recorded)
  placebo7        the typed-7 tool, returning the region unchanged
  prompt_global   RL pilot: argument-free image_restore_tool that replaces the WHOLE image with its restored version
                  (cfg.restore_impl, from the global cache); the observation is the restored full image and later
                  zooms crop it. Same behaviour as the training env (bz_toolbox.py in rl/patches/deepeyes.patch)
  clean_crop      upper bound for crop restoration: every zoom crop is replaced by the same region of the
                  CLEAN image at its original resolution (a perfect restorer)

Agent (cfg.agent): `deepeyes` (default) = the multi-turn zoom loop below; `plain` = one greedy single-turn answer
with no system prompt and no tools (no zoom), for base models (Qwen2.5-VL-7B-Instruct). The whole-image part of
the policy (global, rule_global, self_global, hybrid_global) runs unchanged before either agent.

Orthogonal options (OCR phase):
  cfg.crop_tool   restore every zoom crop with this tool on top of the policy (typically `global`): the crop is
                  taken from the DEGRADED image (the original evidence) at the zoomed region, while the model
                  navigates the globally restored image. `clean` = the same region of the clean image (ceiling).
  cfg.box_map     {id: (box, input_size)}: the FIRST zoom box is replaced by this box (e.g. where the model
                  zoomed on the clean image), mapped to the current input size. Separates "wrong place" from
                  "unreadable detail".
"""
import asyncio
import hashlib
import json
import math
import os
import random
import re
import shutil
import time

from PIL import Image

from . import degrade, prompts, restorers, rules, scoring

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


def degraded_path(image_root, bench, sid, degradation, severity):
    """Pre-made degraded image: <image_root>/<bench>/<deg><sev>/<id with non-word chars as _>.png (E6 export layout)."""
    return os.path.join(image_root, bench, f"{degradation}{severity}", re.sub(r"[^\w]", "_", sid) + ".png")


def load_degraded(sample, deg, sev, cfg, clean=None):
    """The degraded whole image: read from --image_root if given (and the version is not clean), else
    synthesised with degrade.apply. A pre-made image must have the clean image's size."""
    clean = clean if clean is not None else Image.open(sample.image_path).convert("RGB")
    root = getattr(cfg, "image_root", None)
    if root and deg not in (None, "clean", "none") and sev:
        img = Image.open(degraded_path(root, cfg.bench, sample.id, deg, sev)).convert("RGB")
        if img.size != clean.size:
            raise ValueError(f"pre-made image {img.size} != clean {clean.size} for {sample.id}")
        return img
    return degrade.apply(clean, deg, sev, key=sample.id)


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

    async def _restore_global(self, rec):
        """prompt_global: replace the whole image by its restored version (cached like the `global` policy)."""
        tool = self.cfg.restore_impl
        rec["applied"] = tool
        if not self._restored:
            cache = global_cache_path(self.s.id, self.deg, self.sev, tool)
            if os.path.exists(cache):
                img = Image.open(cache).convert("RGB")
            else:
                img, dt = await _restore(tool, self.degraded, whole_image=True, kernel=self.kernel)
                self.log["restore_time"] += dt
                if img.size != self.clean_size:
                    img = img.resize(self.clean_size, Image.LANCZOS)
            if img.size != self.full.size:   # as the training env: keep the coordinates of the input image
                img = img.resize(self.full.size, Image.LANCZOS)
            self.full, self._restored = img, True
        return [self.full]

    async def _tool(self, name, args, rec):
        if name == "image_restore_tool" and self.cfg.policy == "prompt_global":
            imgs = await self._restore_global(rec)
            return [crop_for_model(im) for im in imgs]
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
        full = load_degraded(s, self.deg, self.sev, cfg, clean)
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
        elif cfg.policy == "hybrid_global" and min(full.size) < cfg.rules["short_side_max"]:
            # = rules.features(full)["short_side"], without computing the other features
            self.log["size_rule"] = True
            tool = cfg.sr_tool
        elif cfg.policy in ("self_global", "hybrid_global"):
            if cfg.policy == "hybrid_global":
                self.log["size_rule"] = False
            # stage 1 on the degraded image as DeepEyes would see it; its tokens stay out of prompt_tokens
            try:
                d = await decide(self.client, self.model, s, cfg, to_model_size(full), self.dir)
            except Exception as e:
                self.log.update(status=f"error: {type(e).__name__}: {str(e)[:300]}", pred="", has_answer=False,
                                global_tool=None, time=time.time() - t_start)
                if not cfg.keep_images:
                    shutil.rmtree(self.dir, ignore_errors=True)
                return self.log
            self.log.update(d)
            tool = cfg.tool if d["restore"] else None
        self.log["global_tool"] = tool
        if tool is not None and tool != "identity":
            cache = global_cache_path(s.id, self.deg, self.sev, tool)
            if os.path.exists(cache):
                full = Image.open(cache).convert("RGB")
            elif tool in restorers.CACHE_ONLY:
                raise FileNotFoundError(f"{tool} runs out of process; missing cache {cache}")
            else:
                full, dt = await _restore(tool, full, whole_image=True, kernel=self.kernel)
                # global baseline restores the whole image back to its ORIGINAL resolution (never larger),
                # except KEEP_SIZE tools (bicubic_x2: deployable, the original size is unknown)
                full = restorers.fit_to(full, clean.size, tool)
                self.log["restore_time"] += dt
                os.makedirs(os.path.dirname(cache), exist_ok=True)
                full.save(cache + ".tmp.png", compress_level=1)
                os.replace(cache + ".tmp.png", cache)
        self.clean_size, self._restored = clean.size, False
        if cfg.policy == "prompt_global" and cfg.restore_impl == "oracle":
            raise ValueError("prompt_global needs an explicit --restore_impl (the tool the policy was trained with)")
        self.clean = clean if cfg.policy == "clean_crop" or getattr(cfg, "crop_tool", None) == "clean" else None
        del clean
        self.full = full
        self.W, self.H = full.size
        model_img = to_model_size(full)
        self.sx, self.sy = self.W / model_img.size[0], self.H / model_img.size[1]
        self.log["input_size"] = full.size
        self.log["model_input_size"] = model_img.size

        if getattr(cfg, "agent", "deepeyes") == "plain":
            return await self._plain(model_img, t_start)
        mode = {"prompt_generic": "restore_generic", "prompt_typed": "restore_typed", "placebo": "placebo",
                "prompt_global": "restore_global",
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


    async def _plain(self, model_img, t_start):
        """--agent plain: one greedy single-turn answer on the (possibly restored) whole image, no tools."""
        s = self.s
        q = prompts.QUESTION_TMPL.format(question=s.question, options=prompts.format_options(s.options)) + \
            prompts.PLAIN_SUFFIX
        messages = [{"role": "user", "content": [self._save(model_img), {"type": "text", "text": q}]}]
        text, status = "", "success"
        try:
            t0 = time.time()
            resp = await self.client.chat.completions.create(model=self.model, messages=messages, temperature=0.0,
                                                             max_tokens=min(self.cfg.max_tokens, 256))
            self.log["llm_time"] += time.time() - t0
            self.log["prompt_tokens"] += resp.usage.prompt_tokens
            self.log["completion_tokens"] += resp.usage.completion_tokens
            text = resp.choices[0].message.content or ""
            self.log["assistant"].append(text)
        except Exception as e:
            status = f"error: {type(e).__name__}: {str(e)[:300]}"
        self.log.update(status=status, pred=text.strip()[-300:], has_answer=bool(text.strip()),
                        time=time.time() - t_start)
        if not self.cfg.keep_images:
            shutil.rmtree(self.dir, ignore_errors=True)
        return self.log


def shuffled(options, labels, salt, sid):
    """Per-sample option order (md5 seed of salt + id) to cancel position bias."""
    order = list(range(len(options)))
    random.Random(int(hashlib.md5((salt + sid).encode()).hexdigest()[:8], 16)).shuffle(order)
    return [options[i] for i in order], [labels[i] for i in order]


async def ask_choice(client, model, img, path, question, options, max_tokens=64):
    """Single-turn multiple-choice query on one image (no system prompt, greedy). Saves `img` to `path`
    (must be under --allowed-local-media-path). Returns (text, response)."""
    img.save(path, compress_level=1)
    q = question + "\nOptions:" + prompts.format_options(options)
    resp = await client.chat.completions.create(
        model=model, temperature=0.0, max_tokens=max_tokens,
        messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "file://" + os.path.abspath(path)}},
                                               {"type": "text", "text": q}]}])
    return resp.choices[0].message.content or "", resp


async def probe(client, model, sample, cfg, work_dir, region="full"):
    """E5a: ask the model which degradation affects the image (or the GT target crop)."""
    os.makedirs(work_dir, exist_ok=True)
    deg, sev = degrade.resolve(cfg.degradation, cfg.severity, sample.id)
    full = load_degraded(sample, deg, sev, cfg)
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
    opts, labels = shuffled(prompts.PROBE_OPTIONS, prompts.PROBE_LABELS, "probe", sample.id)
    txt, _ = await ask_choice(client, model, img, os.path.join(work_dir, "probe.png"), prompts.PROBE_QUESTION, opts)
    shutil.rmtree(work_dir, ignore_errors=True)
    return txt, opts, labels


DECIDE_VARIANTS = ("yn", "qyn", "probe6", "yn_lr", "qyn_lr", "probe6_lr", "yn_c2048", "qyn_c2048", "e6any4", "e6gen")
# E6R variants: the same five yes/no queries; restore iff p(yes) > threshold for max(four types) or the generic one
E6R_VARIANTS = {"e6any4": "any4", "e6gen": "gen"}
# probe6 variants: the E5a 6-way probe; restore iff the predicted family is the target family
PROBE_TARGET = {"probe6": "blur", "probe6_lr": "lowres"}


def split_canon(variant):
    """'<base>_c<N>' -> (base, N): same query as <base>, but the image is first resized (bicubic) to long
    side N, so a low-resolution image is enlarged and looks blurry. Otherwise (variant, None)."""
    base, sep, side = variant.rpartition("_c")
    return (base, int(side)) if sep and side.isdigit() else (variant, None)


def canonical(img, side):
    """Bicubic resize to long side `side` (up or down), then to the model's 28-px grid."""
    w, h = img.size
    s = side / max(w, h)
    return to_model_size(img.resize((max(28, round(w * s)), max(28, round(h * s))), Image.BICUBIC))


def decide_query(variant, sample):
    """(question, options, labels) of the stage-1 decision query, options shuffled per sample."""
    variant, _ = split_canon(variant)
    if variant in PROBE_TARGET:   # the E5a probe as is (same question, same shuffle)
        opts, labels = shuffled(prompts.PROBE_OPTIONS, prompts.PROBE_LABELS, "probe", sample.id)
        return prompts.PROBE_QUESTION, opts, labels
    lr = variant.endswith("_lr")
    base = variant[:-3] if lr else variant
    opts, labels = shuffled(prompts.DECIDE_LR_OPTIONS if lr else prompts.DECIDE_YN_OPTIONS,
                            prompts.DECIDE_YN_LABELS, "decide", sample.id)
    if base == "yn":
        return (prompts.DECIDE_LR_QUESTION if lr else prompts.DECIDE_YN_QUESTION), opts, labels
    if base == "qyn":
        q = sample.question.strip()
        if q and q[-1] not in ".?!:":
            q += "."
        return (prompts.DECIDE_QLR_TMPL if lr else prompts.DECIDE_QYN_TMPL).format(question=q), opts, labels
    raise ValueError(f"unknown decide prompt {variant}")


def parse_decision(text, options, labels, variant):
    """Stage-1 answer -> (restore, parsed). Unparsable -> (False, False)."""
    variant, _ = split_canon(variant)
    letter = scoring.extract_choice(text, options)
    if letter is None or ord(letter) - 65 >= len(labels):
        return False, False
    label = labels[ord(letter) - 65]
    return (label == PROBE_TARGET[variant]) if variant in PROBE_TARGET else (label == "restore"), True


def p_yes(top_logprobs):
    """P(yes) / (P(yes) + P(no)) over the first token's top logprobs (case and spaces ignored), and the
    yes+no mass. None if neither appears. `top_logprobs` = [(token, logprob), ...]."""
    y = n = 0.0
    for tok, lp in top_logprobs:
        w = tok.strip().lower()
        if w == "yes":
            y += math.exp(lp)
        elif w == "no":
            n += math.exp(lp)
    return (y / (y + n) if y + n > 0 else None), y + n


def e6r_restore(p, rule, threshold=0.5):
    """E6R decision from the per-question p(yes) dict: any4 = max of the four types, gen = generic.
    Returns (restore, score, parsed); a missing p(yes) counts as 0 and marks the decision unparsed."""
    keys = ["lowlight", "blur", "haze", "rain"] if rule == "any4" else ["generic"]
    vals = [p.get(k) for k in keys]
    score = max(v or 0.0 for v in vals)
    return score > threshold, score, all(v is not None for v in vals)


async def decide_e6r(client, model, img, path, variant, threshold):
    """Five single-turn yes/no queries on the same image (image first, so queries 2-5 reuse the prefix cache)."""
    img.save(path, compress_level=1)
    url = "file://" + os.path.abspath(path)

    async def ask(q):
        return await client.chat.completions.create(
            model=model, temperature=0.0, max_tokens=1, logprobs=True, top_logprobs=20,
            messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                   {"type": "text", "text": q + prompts.E6R_YN_SUFFIX}]}])
    t0 = time.time()
    keys = list(prompts.E6R_YN_QUESTIONS)
    first = await ask(prompts.E6R_YN_QUESTIONS[keys[0]])
    rest = await asyncio.gather(*[ask(prompts.E6R_YN_QUESTIONS[k]) for k in keys[1:]])
    resps = [first] + list(rest)
    p, mass, text = {}, {}, {}
    for k, r in zip(keys, resps):
        c = r.choices[0]
        p[k], mass[k] = p_yes([(t.token, t.logprob) for t in c.logprobs.content[0].top_logprobs])
        text[k] = c.message.content or ""
    rule = E6R_VARIANTS[variant]
    restore, score, parsed = e6r_restore(p, rule, threshold)
    other = e6r_restore(p, "gen" if rule == "any4" else "any4", threshold)
    return {"decide_prompt": variant, "decide_text": text, "decide_p_yes": p, "decide_mass": mass,
            "decide_score": score, "decide_threshold": threshold, "decide_parsed": parsed, "restore": restore,
            "p_any4": e6r_restore(p, "any4")[1], "p_gen": e6r_restore(p, "gen")[1],
            "restore_other_rule": other[0],
            "decide_prompt_tokens": sum(r.usage.prompt_tokens for r in resps),
            "decide_first_prompt_tokens": first.usage.prompt_tokens,
            "decide_completion_tokens": sum(r.usage.completion_tokens for r in resps),
            "decide_time": time.time() - t0, "decide_input_size": list(img.size)}


async def decide(client, model, sample, cfg, img, work_dir):
    """Stage 1 of self_global: ask whether the whole image should be restored. `img` = the degraded whole
    image after to_model_size (what DeepEyes would see). The caller owns (and cleans up) work_dir."""
    variant = getattr(cfg, "decide_prompt", "yn")
    if variant in E6R_VARIANTS:
        os.makedirs(work_dir, exist_ok=True)
        return await decide_e6r(client, model, img, os.path.join(work_dir, "decide.png"), variant,
                                getattr(cfg, "decide_threshold", 0.5))
    question, opts, labels = decide_query(variant, sample)
    side = split_canon(variant)[1]
    if side:
        img = canonical(img, side)
    os.makedirs(work_dir, exist_ok=True)
    t0 = time.time()
    txt, resp = await ask_choice(client, model, img, os.path.join(work_dir, "decide.png"), question, opts)
    restore, parsed = parse_decision(txt, opts, labels, variant)
    return {"decide_prompt": variant, "decide_text": txt, "decide_letter": scoring.extract_choice(txt, opts),
            "decide_options": opts, "decide_parsed": parsed, "restore": restore,
            "decide_prompt_tokens": resp.usage.prompt_tokens, "decide_completion_tokens": resp.usage.completion_tokens,
            "decide_time": time.time() - t0, "decide_input_size": list(img.size)}


async def decide_only(client, model, sample, cfg, work_dir):
    """`decide` policy: stage 1 alone, no episode."""
    deg, sev = degrade.resolve(cfg.degradation, cfg.severity, sample.id)
    full = load_degraded(sample, deg, sev, cfg)
    try:
        return await decide(client, model, sample, cfg, to_model_size(full), work_dir)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
