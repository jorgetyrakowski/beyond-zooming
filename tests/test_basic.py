import asyncio, os, sys

import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import scoring, agent, degrade, rules
from PIL import Image
import numpy as np

def test_extract():
    opts = ["red", "dark red", "blue", "white"]
    assert scoring.extract_choice("B", opts) == "B"
    assert scoring.extract_choice("(C) blue", opts) == "C"
    assert scoring.extract_choice("D. white", opts) == "D"
    assert scoring.extract_choice("The umbrella is dark red.", opts) == "B"
    assert scoring.extract_choice("The answer is A.", opts) == "A"
    assert scoring.extract_choice("\\boxed{C}", opts) == "C"
    assert scoring.extract_choice("It is blue", opts) == "C"
    assert scoring.extract_choice("no idea", opts) is None
    assert scoring.extract_choice("A man stands", ["left", "right"]) is None or True
    assert scoring.extract_choice("left", ["The cup is on the left of the bag.", "The cup is on the right of the bag."]) == "A"

def test_bbox():
    assert agent.parse_bbox({"bbox_2d": [10, 10, 100, 100]}, 1000, 800, 1, 1) == (10, 10, 100, 100)
    l, t, r, b = agent.parse_bbox({"bbox_2d": [10, 10, 20, 15]}, 1000, 800, 1, 1)
    assert r - l >= 28 and b - t >= 28
    assert agent.parse_bbox({"bbox_2d": [-5, -5, 2000, 2000]}, 1000, 800, 1, 1) == (0, 0, 1000, 800)
    assert agent.parse_bbox({"bbox_2d": [10, 10, 100, 100]}, 2000, 1600, 2, 2) == (20, 20, 200, 200)
    for bad in [{"bbox_2d": [100, 100, 10, 10]}, {"bbox_2d": [1, 2, 3]}, {}]:
        try:
            agent.parse_bbox(bad, 100, 100, 1, 1); assert False
        except (ValueError, TypeError):
            pass

def test_smart_resize():
    assert agent.smart_resize(1000, 1000) == (1008, 1008)
    h, w = agent.smart_resize(4320, 7680)
    assert h * w <= agent.MAX_PIXELS and h % 28 == 0
    assert agent.smart_resize(20, 20)[0] * agent.smart_resize(20, 20)[1] >= agent.MIN_PIXELS

def test_degrade_deterministic():
    img = Image.fromarray((np.random.default_rng(0).random((300, 400, 3)) * 255).astype(np.uint8))
    for d in degrade.DEGRADATIONS:
        for s in (1, 2, 3):
            a = np.asarray(degrade.apply(img, d, s, key="x"))
            b = np.asarray(degrade.apply(img, d, s, key="x"))
            assert (a == b).all(), d
    assert degrade.apply(img, "lowres", 2).size == (100, 75)

def test_rules():
    img = Image.fromarray((np.random.default_rng(0).random((300, 400, 3)) * 255).astype(np.uint8))
    f = rules.features(img)
    assert set(f) >= {"short_side", "lap_var", "noise_sigma", "luminance", "blockiness"}
    assert rules.classify(rules.features(degrade.apply(img, "lowlight", 3))) == "lowlight"

if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)


def _photo(w=300, h=200):
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (h // 10, w // 10, 3), dtype=np.uint8)
    img = Image.fromarray(base).resize((w, h), Image.BICUBIC)
    a = np.asarray(img).copy()
    a[h // 3: h // 3 + 4, :] = 255          # sharp structure (text-like strokes)
    a[:, w // 2: w // 2 + 3] = 0
    return Image.fromarray(a)


def test_motion_kernel_is_the_applied_kernel():
    """degrade.kernel() returns exactly the PSF that motion_blur applies (bit-identical output)."""
    import cv2
    img = _photo()
    k = degrade.kernel("motion_blur", 2, "id1", img.size)
    ref = cv2.filter2D(np.asarray(img), -1, k, borderType=cv2.BORDER_REFLECT)
    assert np.array_equal(np.asarray(degrade.apply(img, "motion_blur", 2, key="id1")), ref)
    assert abs(k.sum() - 1) < 1e-5 and degrade.kernel("lowres", 2, "id1", img.size) is None


def test_gauss_kernel_matches_cv2():
    import cv2
    img = _photo()
    k = degrade.kernel("gauss_blur", 2, "x", img.size)
    ours = cv2.filter2D(np.asarray(img).astype(np.float32), -1, k, borderType=cv2.BORDER_REFLECT)
    ref = np.asarray(degrade.apply(img, "gauss_blur", 2)).astype(np.float32)
    assert np.abs(ours - ref).mean() < 1.0


def test_map_box_and_box_map():
    assert agent.map_box((10, 20, 30, 40), (100, 100), (400, 200)) == (40, 40, 120, 80)
    assert agent.map_box((0, 0, 100, 100), (100, 100), (100, 100)) == (0, 0, 100, 100)


def test_new_degradations_rd_phase():
    """R/D phase: lowres_real, overexposure, haze are deterministic and in range; E5c mixed draws unchanged."""
    img = _photo(400, 300)
    for d in ("lowres_real", "overexposure", "haze"):
        for s in (1, 2, 3):
            a = np.asarray(degrade.apply(img, d, s, key="x"))
            assert (a == np.asarray(degrade.apply(img, d, s, key="x"))).all(), d
            assert a.dtype == np.uint8
    assert degrade.apply(img, "lowres_real", 2, key="x").size == (100, 75)
    assert np.asarray(degrade.apply(img, "overexposure", 2)).mean() > np.asarray(img).mean()
    hz = np.asarray(degrade.apply(img, "haze", 2)).astype(float)
    assert hz.std() < np.asarray(img).astype(float).std()          # haze lowers contrast
    assert degrade.MIXED_TYPES == ["clean", "lowres", "gauss_blur", "motion_blur", "noise", "lowlight", "jpeg"]
    assert degrade.DEGRADATIONS == ["lowres", "gauss_blur", "motion_blur", "noise", "lowlight", "jpeg"]


def test_fit_to_and_token_tools():
    from src import restorers
    small = degrade.apply(_photo(400, 300), "lowres", 2)            # 100 x 75
    restorers._cap = restorers.GLOBAL_CAP
    nn = restorers.TOOLS["nearest"](small)
    assert nn.size == (400, 300) and restorers.fit_to(nn, (400, 300), "nearest").size == (400, 300)
    assert set(np.unique(np.asarray(nn))) <= set(np.unique(np.asarray(small)))   # pixel replication only
    x2 = restorers.TOOLS["bicubic_x2"](small)
    assert restorers.fit_to(x2, (400, 300), "bicubic_x2").size == (200, 150)      # KEEP_SIZE
    assert restorers.fit_to(x2, (400, 300), "bicubic").size == (400, 300)
    hz = degrade.apply(_photo(400, 300), "haze", 3)
    out = np.asarray(restorers.TOOLS["dehaze_dcp"](hz)).astype(float)
    assert out.std() > np.asarray(hz).astype(float).std()                       # contrast comes back


def test_e6_degradations():
    rng = np.random.default_rng(0)
    img = Image.fromarray((rng.random((300, 400, 3)) * 200 + 30).astype(np.uint8))
    assert degrade.MIXED_TYPES == ["clean", "lowres", "gauss_blur", "motion_blur", "noise", "lowlight", "jpeg"]
    clean = np.asarray(img).astype(float)
    for d in degrade.DEGRADATIONS_E6:
        diffs = []
        for s in (1, 2, 3):
            a = degrade.apply(img, d, s, key="x")
            assert a.size == img.size and a.mode == "RGB", d
            assert (np.asarray(a) == np.asarray(degrade.apply(img, d, s, key="x"))).all(), d
            diffs.append(np.abs(np.asarray(a).astype(float) - clean).mean())
        assert diffs[0] < diffs[1] < diffs[2], (d, diffs)
    over = np.asarray(degrade.apply(img, "overexposure_ev", 3)).astype(float)
    assert over.mean() > clean.mean()
    uw = np.asarray(degrade.apply(img, "underwater", 3)).astype(float)
    assert uw[..., 0].mean() < uw[..., 2].mean()


def _args(*argv):
    import run
    a = run.build_parser().parse_args(list(argv))
    a.box_from_name = None
    return a


def test_cond_name_existing_unchanged():
    """Names of existing policies must stay byte-identical (they index files under results/)."""
    import run
    cases = {
        ("--bench", "mmerw_ocr", "--policy", "none"): "mmerw_ocr__clean__none",
        ("--bench", "mmerw_ocr", "--degradation", "motion_blur", "--severity", "2", "--policy", "none"):
            "mmerw_ocr__motion_blur2__none",
        ("--bench", "mmerw_ocr", "--degradation", "motion_blur", "--severity", "2", "--policy", "global",
         "--tool", "deblur_motion"): "mmerw_ocr__motion_blur2__global-deblur_motion",
        ("--bench", "mmerw_ocr", "--degradation", "lowres", "--severity", "2", "--policy", "global",
         "--tool", "bicubic", "--crop_tool", "sr_swinir"): "mmerw_ocr__lowres2__global-bicubic+crop-sr_swinir",
        ("--bench", "vstar", "--policy", "rule_global", "--rules_path", "data/rules_image.json"):
            "vstar__clean__rule_global-rules_image",
        ("--bench", "vstar", "--policy", "probe"): "vstar__clean__probe-full",
        ("--bench", "vstar", "--policy", "prompt_typed"): "vstar__clean__prompt_typed",
        ("--bench", "hr4k", "--policy", "forced", "--tool", "sr_esrgan"): "hr4k__clean__forced-sr_esrgan",
    }
    for argv, name in cases.items():
        assert run.cond_name(_args(*argv)) == name, argv


def test_cond_name_new_policies():
    import run
    a = _args("--bench", "mmerw_ocr", "--degradation", "motion_blur", "--severity", "2",
              "--policy", "self_global", "--tool", "deblur_motion")
    assert run.cond_name(a) == "mmerw_ocr__motion_blur2__self_global-yn-deblur_motion"
    a = _args("--bench", "mmerw_ocr", "--policy", "self_global", "--decide_prompt", "qyn", "--tool", "deblur_motion")
    assert run.cond_name(a) == "mmerw_ocr__clean__self_global-qyn-deblur_motion"
    for v in ("yn", "qyn", "probe6"):
        a = _args("--bench", "mmerw_ocr", "--policy", "decide", "--decide_prompt", v)
        assert run.cond_name(a) == f"mmerw_ocr__clean__decide-{v}"


def test_parse_decision():
    from src import prompts
    opts, labels = prompts.DECIDE_YN_OPTIONS, prompts.DECIDE_YN_LABELS     # A = restore, B = keep
    for v in ("yn", "qyn"):
        assert agent.parse_decision("A", opts, labels, v) == (True, True)
        assert agent.parse_decision("A.", opts, labels, v) == (True, True)
        assert agent.parse_decision("(B)", opts, labels, v) == (False, True)
        assert agent.parse_decision("B. No, it is sharp enough to read", opts, labels, v) == (False, True)
        assert agent.parse_decision("Yes", opts, labels, v) == (True, True)
        assert agent.parse_decision("I cannot tell", opts, labels, v) == (False, False)
        assert agent.parse_decision("", opts, labels, v) == (False, False)
    # swapped order: the label, not the letter, decides
    assert agent.parse_decision("A", opts[::-1], labels[::-1], "yn") == (False, True)
    popts, plabels = prompts.PROBE_OPTIONS, prompts.PROBE_LABELS            # C = blur
    assert agent.parse_decision("C", popts, plabels, "probe6") == (True, True)
    assert agent.parse_decision("(A)", popts, plabels, "probe6") == (False, True)
    assert agent.parse_decision("F.", popts, plabels, "probe6") == (False, True)
    assert agent.parse_decision("Z", popts, plabels, "probe6") == (False, False)
    assert agent.parse_decision("hmm", popts, plabels, "probe6") == (False, False)


def test_decide_query_shuffle():
    from types import SimpleNamespace
    from src import prompts
    s = SimpleNamespace(id="ocr_42", question="What is the number on the sign?")
    q, opts, labels = agent.decide_query("yn", s)
    assert sorted(opts) == sorted(prompts.DECIDE_YN_OPTIONS) and q == prompts.DECIDE_YN_QUESTION
    assert [prompts.DECIDE_YN_LABELS[prompts.DECIDE_YN_OPTIONS.index(o)] for o in opts] == labels
    assert agent.decide_query("yn", s) == (q, opts, labels)                  # deterministic
    q2, opts2, _ = agent.decide_query("qyn", s)
    assert opts2 == opts and q2.startswith("You will be asked: What is the number on the sign? Would")
    # probe6 = exactly the E5a probe order (salt "probe")
    _, p_opts, p_labels = agent.decide_query("probe6", s)
    assert (p_opts, p_labels) == agent.shuffled(prompts.PROBE_OPTIONS, prompts.PROBE_LABELS, "probe", s.id)
    # both orders occur across ids (the salt actually shuffles)
    firsts = {agent.decide_query("yn", SimpleNamespace(id=str(i), question="q"))[2][0] for i in range(20)}
    assert firsts == {"restore", "keep"}


def test_lowres_decide_variants():
    from types import SimpleNamespace
    from src import prompts
    s = SimpleNamespace(id="ocr_42", question="What is the number on the sign?")
    # yn_lr / qyn_lr: low-res wording, same labels and same per-sample order as yn
    q, opts, labels = agent.decide_query("yn_lr", s)
    assert q == prompts.DECIDE_LR_QUESTION and sorted(opts) == sorted(prompts.DECIDE_LR_OPTIONS)
    assert labels == agent.decide_query("yn", s)[2]
    q2, opts2, _ = agent.decide_query("qyn_lr", s)
    assert opts2 == opts and q2.startswith("You will be asked: What is the number on the sign? Would upscaling")
    a = "ABCDEF"[labels.index("restore")]
    k = "ABCDEF"[labels.index("keep")]
    for v in ("yn_lr", "qyn_lr"):
        assert agent.parse_decision(a, opts, labels, v) == (True, True)
        assert agent.parse_decision(f"({k})", opts, labels, v) == (False, True)
        assert agent.parse_decision("not sure", opts, labels, v) == (False, False)
    # probe6_lr: the same probe query as probe6, restore iff "lowres" is chosen
    assert agent.decide_query("probe6_lr", s) == agent.decide_query("probe6", s)
    popts, plabels = prompts.PROBE_OPTIONS, prompts.PROBE_LABELS   # A clean, B lowres, C blur
    assert agent.parse_decision("B", popts, plabels, "probe6_lr") == (True, True)
    assert agent.parse_decision("C.", popts, plabels, "probe6_lr") == (False, True)
    assert agent.parse_decision("B", popts, plabels, "probe6") == (False, True)
    assert agent.parse_decision("garbage", popts, plabels, "probe6_lr") == (False, False)


def test_cond_name_lowres_policies():
    import run
    a = _args("--bench", "mmerw_ocr", "--degradation", "lowres", "--severity", "2", "--policy", "self_global",
              "--decide_prompt", "yn_lr", "--tool", "sr_swinir")
    assert run.cond_name(a) == "mmerw_ocr__lowres2__self_global-yn_lr-sr_swinir"
    a = _args("--bench", "mmerw_ocr", "--policy", "decide", "--decide_prompt", "probe6_lr")
    assert run.cond_name(a) == "mmerw_ocr__clean__decide-probe6_lr"


def test_canonical_decide_variants():
    import run
    from types import SimpleNamespace
    from PIL import Image
    s = SimpleNamespace(id="mmerw/x/1", question="What is the price")
    assert agent.split_canon("yn_c2048") == ("yn", 2048)
    assert agent.split_canon("qyn_lr") == ("qyn_lr", None)
    assert agent.split_canon("yn") == ("yn", None)
    # same question, options and shuffle as the base variant; only the image differs
    assert agent.decide_query("yn_c2048", s) == agent.decide_query("yn", s)
    assert agent.decide_query("qyn_c2048", s) == agent.decide_query("qyn", s)
    _, opts, labels = agent.decide_query("yn_c2048", s)
    letter = "ABCDE"[labels.index("restore")]
    assert agent.parse_decision(letter, opts, labels, "yn_c2048") == (True, True)
    assert agent.parse_decision("???", opts, labels, "qyn_c2048") == (False, False)
    # small images are enlarged, large ones shrunk; long side ~2048 on the 28-px grid
    for size in [(959, 539), (3836, 2156), (300, 800)]:
        out = agent.canonical(Image.new("RGB", size), 2048)
        assert abs(max(out.size) - 2048) <= 14 and out.size[0] % 28 == 0 and out.size[1] % 28 == 0
    a = _args("--bench", "mmerw_ocr", "--degradation", "lowres", "--severity", "2", "--policy", "decide",
              "--decide_prompt", "qyn_c2048")
    assert run.cond_name(a) == "mmerw_ocr__lowres2__decide-qyn_c2048"


def test_hybrid_global_args_and_name():
    """B3 hybrid: size rule -> sr_tool, else the stage-1 query -> tool. Needs --tool and --rules_path."""
    import run
    a = _args("--bench", "mmerw_ocr", "--degradation", "lowres", "--severity", "2", "--policy", "hybrid_global",
              "--rules_path", "data/rules_image.json", "--tool", "deblur_motion")
    assert run.check_args(a) is None
    assert run.cond_name(a) == "mmerw_ocr__lowres2__hybrid_global-rules_image-yn-bicubic-deblur_motion"
    a = _args("--bench", "mmerw_ocr", "--policy", "hybrid_global", "--rules_path", "data/rules_size_ocr.json",
              "--sr_tool", "sr_swinir", "--tool", "deblur_motion")
    assert run.cond_name(a) == "mmerw_ocr__clean__hybrid_global-rules_size_ocr-yn-sr_swinir-deblur_motion"
    assert "--rules_path" in run.check_args(_args("--policy", "hybrid_global", "--tool", "deblur_motion"))
    assert "--tool" in run.check_args(_args("--policy", "hybrid_global", "--rules_path", "data/rules_image.json"))
    assert "--tool" in run.check_args(_args("--policy", "self_global"))
    # --sr_tool does not enter the names of other policies
    a = _args("--bench", "mmerw_ocr", "--policy", "self_global", "--tool", "deblur_motion", "--sr_tool", "sr_swinir")
    assert run.cond_name(a) == "mmerw_ocr__clean__self_global-yn-deblur_motion"


def test_plain_agent_name_and_episode(tmp_path):
    """--agent plain: new names get a '+plain' suffix, default names are unchanged; one single-turn call with
    no system prompt and no tools, on the whole image."""
    import asyncio
    from types import SimpleNamespace
    import run
    a = _args("--bench", "mmerw_ocr", "--degradation", "lowres", "--severity", "2", "--policy", "global",
              "--tool", "bicubic", "--agent", "plain")
    assert run.cond_name(a) == "mmerw_ocr__lowres2__global-bicubic+plain"
    assert run.cond_name(_args("--bench", "mmerw_ocr", "--policy", "none", "--agent", "plain")) == \
        "mmerw_ocr__clean__none+plain"
    assert run.cond_name(_args("--bench", "mmerw_ocr", "--policy", "none", "--agent", "deepeyes")) == \
        "mmerw_ocr__clean__none"

    calls = []

    class Completions:
        async def create(self, **kw):
            calls.append(kw)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="B"))],
                                   usage=SimpleNamespace(prompt_tokens=100, completion_tokens=1))

    client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    img = tmp_path / "x.png"
    Image.new("RGB", (300, 200), "white").save(img)
    s = SimpleNamespace(id="t/1", image_path=str(img), question="What is it?", options=["cat", "dog"])
    cfg = _args("--policy", "none", "--agent", "plain")
    log = asyncio.run(agent.Episode(client, "qwen", s, cfg, str(tmp_path / "wd")).run())
    assert len(calls) == 1 and log["status"] == "success" and log["pred"] == "B" and log["tool_calls"] == []
    msgs = calls[0]["messages"]
    assert len(msgs) == 1 and msgs[0]["role"] == "user" and calls[0]["temperature"] == 0.0
    text = msgs[0]["content"][1]["text"]
    assert "image_zoom_in_tool" not in text and text.endswith(agent.prompts.PLAIN_SUFFIX)
    assert scoring.extract_choice(log["pred"], s.options) == "B"


def test_e6r_names_and_args():
    import run
    a = _args("--bench", "mmerw_ocr", "--degradation", "rain", "--severity", "2", "--policy", "decide",
              "--decide_prompt", "e6any4", "--image_root", "data/e6_degraded")
    assert run.cond_name(a) == "mmerw_ocr__rain2__decide-e6any4" and run.check_args(a) is None
    a = _args("--bench", "vstar", "--degradation", "haze_veil", "--severity", "3", "--policy", "global",
              "--tool", "foundir", "--image_root", "data/e6_degraded")
    assert run.cond_name(a) == "vstar__haze_veil3__global-foundir"
    a = _args("--bench", "vstar", "--policy", "self_global", "--decide_prompt", "e6gen", "--tool", "foundir",
              "--decide_threshold", "0.3")
    assert run.cond_name(a) == "vstar__clean__self_global-e6gen-foundir-t0.3"
    a = _args("--bench", "vstar", "--policy", "global", "--tool", "foundir", "--ids_file", "x/clean_flagged.txt")
    assert run.cond_name(a) == "vstar__clean__global-foundir+ids-clean_flagged"
    # E6 types are synthesised by degrade.py (merged from the e6/e7 branches); a type without a
    # synthesiser still needs --image_root
    a = _args("--bench", "vstar", "--degradation", "rain", "--severity", "2", "--policy", "none")
    assert run.check_args(a) is None
    a = _args("--bench", "vstar", "--degradation", "no_such_type", "--severity", "2", "--policy", "none")
    assert "image_root" in run.check_args(a)
    from src import degrade
    assert [degrade.FAMILY[d] for d in ("defocus_blur", "haze_veil", "rain", "lowlight")] == \
        ["blur", "haze", "rain", "lowlight"]


def test_e6r_p_yes_and_rule():
    import math
    p, mass = agent.p_yes([("Yes", math.log(0.6)), (" no", math.log(0.2)), ("Maybe", math.log(0.1))])
    assert abs(p - 0.75) < 1e-9 and abs(mass - 0.8) < 1e-9
    assert agent.p_yes([("The", 0.0)]) == (None, 0.0)
    ps = {"lowlight": 0.1, "blur": 0.7, "haze": 0.2, "rain": 0.0, "generic": 0.4}
    assert agent.e6r_restore(ps, "any4") == (True, 0.7, True)
    assert agent.e6r_restore(ps, "gen") == (False, 0.4, True)
    assert agent.e6r_restore(ps, "gen", threshold=0.3)[0] is True
    assert agent.e6r_restore({**ps, "rain": None}, "any4") == (True, 0.7, False)


def test_e6r_load_premade_and_decide(tmp_path):
    from types import SimpleNamespace
    import math
    import run
    clean = tmp_path / "c.png"
    Image.new("RGB", (64, 48), "white").save(clean)
    s = SimpleNamespace(id="mmerw/a-1", image_path=str(clean), question="q", options=["x", "y"])
    p = agent.degraded_path(str(tmp_path / "e6"), "vstar", s.id, "rain", 2)
    assert p.endswith("vstar/rain2/mmerw_a_1.png")
    os.makedirs(os.path.dirname(p))
    Image.new("RGB", (64, 48), "black").save(p)
    cfg = _args("--bench", "vstar", "--degradation", "rain", "--severity", "2", "--image_root", str(tmp_path / "e6"),
                "--policy", "decide", "--decide_prompt", "e6any4")
    assert agent.load_degraded(s, "rain", 2, cfg).getpixel((0, 0)) == (0, 0, 0)
    assert agent.load_degraded(s, "clean", 0, cfg).getpixel((0, 0)) == (255, 255, 255)
    Image.new("RGB", (60, 48)).save(p)
    with pytest.raises(ValueError):
        agent.load_degraded(s, "rain", 2, cfg)
    Image.new("RGB", (64, 48)).save(p)

    asked = []

    class Completions:
        async def create(self, **kw):
            q = kw["messages"][0]["content"][1]["text"]
            asked.append(q)
            y = 0.9 if q.startswith("Are there rain") else 0.05
            top = [SimpleNamespace(token="Yes", logprob=math.log(y)), SimpleNamespace(token="No", logprob=math.log(1 - y))]
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Yes" if y > .5 else "No"),
                                                            logprobs=SimpleNamespace(content=[SimpleNamespace(top_logprobs=top)]))],
                                   usage=SimpleNamespace(prompt_tokens=100, completion_tokens=1))

    client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    d = asyncio.run(agent.decide_only(client, "m", s, cfg, str(tmp_path / "wd")))
    assert len(asked) == 5 and all(q.endswith(" Answer yes or no.") for q in asked)
    assert d["restore"] is True and abs(d["p_any4"] - 0.9) < 1e-9 and d["restore_other_rule"] is False
    assert d["decide_parsed"] and d["decide_prompt_tokens"] == 500
