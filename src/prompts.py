"""Prompts. The DeepEyes ones are copied verbatim from third_party/DeepEyes/eval/eval_vstar.py
(including the `"required":["bbox"]` typo) so that the baseline matches the released evaluation."""

ZOOM_TOOL = ('{"type":"function","function":{"name":"image_zoom_in_tool","description":"Zoom in on a specific region of an image by cropping it based on a bounding box (bbox) and an optional object label.","parameters":{"type":"object","properties":{"bbox_2d":{"type":"array","items":{"type":"number"},"minItems":4,"maxItems":4,"description":"The bounding box of the region to zoom in, as [x1, y1, x2, y2], where (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner."},"label":{"type":"string","description":"The name or label of the object in the specified bounding box (optional)."}},"required":["bbox"]}}}')

_BBOX_PARAM = ('"bbox_2d":{"type":"array","items":{"type":"number"},"minItems":4,"maxItems":4,"description":"The bounding box of the region to restore, as [x1, y1, x2, y2], where (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner."}')

# Generic restoration tool (points 2/3: the model only decides *when*).
RESTORE_TOOL_GENERIC = ('{"type":"function","function":{"name":"image_restore_tool","description":"Restore a region of the image whose visual quality is too poor to answer the question (e.g. too small, low-resolution, blurry or noisy). It crops the region given by the bounding box and returns an enhanced version with recovered details. Use it when a zoomed-in region is still unclear.","parameters":{"type":"object","properties":{' + _BBOX_PARAM + ',"label":{"type":"string","description":"The name or label of the object in the specified bounding box (optional)."}},"required":["bbox_2d"]}}}')

DEGRADATION_TYPES = ["low_resolution", "blur", "noise", "low_light", "jpeg_artifacts"]

# Typed restoration tool (point 5: the model also decides *which* restoration).
RESTORE_TOOL_TYPED = ('{"type":"function","function":{"name":"image_restore_tool","description":"Restore a region of the image whose visual quality is too poor to answer the question. It crops the region given by the bounding box and removes the specified type of degradation, returning an enhanced version with recovered details. Use it when a zoomed-in region is still unclear.","parameters":{"type":"object","properties":{' + _BBOX_PARAM + ',"degradation":{"type":"string","enum":["low_resolution","blur","noise","low_light","jpeg_artifacts"],"description":"The type of degradation affecting the region: low_resolution (too few pixels, pixelated), blur (out of focus or motion blur), noise (grainy random speckles), low_light (too dark, underexposed), jpeg_artifacts (blocky compression artifacts)."},"label":{"type":"string","description":"The name or label of the object in the specified bounding box (optional)."}},"required":["bbox_2d","degradation"]}}}')

# E7: the typed tool over the E6 degradation types (descriptions follow the E6 probe options).
RESTORE_TOOL_TYPED7 = ('{"type":"function","function":{"name":"image_restore_tool","description":"Restore a region of the image whose visual quality is too poor to answer the question. It crops the region given by the bounding box and removes the specified type of degradation, returning an enhanced version with recovered details. Use it when a zoomed-in region is still unclear.","parameters":{"type":"object","properties":{' + _BBOX_PARAM + ',"degradation":{"type":"string","enum":["low_light","overexposure","blur","haze","rain","snow","underwater"],"description":"The type of degradation affecting the image: low_light (too dark, underexposed), overexposure (too bright, washed-out highlights), blur (out of focus or motion blur), haze (grey, low-contrast veil of haze or fog), rain (rain streaks over the image), snow (snowflakes over the image), underwater (blue-green color cast, red colors lost)."},"label":{"type":"string","description":"The name or label of the object in the specified bounding box (optional)."}},"required":["bbox_2d","degradation"]}}}')


# RL pilot (rl/): whole-image restore tool without arguments; the model only decides *when*.
# The trained policy saw exactly this text, so do not edit it.
RESTORE_TOOL_GLOBAL = ('{"type":"function","function":{"name":"image_restore_tool","description":"Deblur the whole '
                       'image when it is too blurry to answer the question (motion blur or camera shake). It returns '
                       'a sharpened version of the full image; later zoom-ins are taken from the restored image.",'
                       '"parameters":{"type":"object","properties":{},"required":[]}}}')

def system_prompt(tools):
    return """You are a helpful assistant.

# Tools
You may call one or more functions to assist with the user query.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
""" + "\n".join(tools) + """
</tools>

# How to call a tool
Return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>

**Example**:
<tool_call>
{"name": "image_zoom_in_tool", "arguments": {"bbox_2d": [10, 20, 100, 200], "label": "the apple on the desk"}}
</tool_call>"""


USER_PROMPT_V2 = "\nThink first, call **image_zoom_in_tool** if needed, then answer. Format strictly as:  <think>...</think>  <tool_call>...</tool_call> (if tools needed)  <answer>...</answer> "
USER_PROMPT_RESTORE = "\nThink first, call **image_zoom_in_tool** or **image_restore_tool** if needed, then answer. Format strictly as:  <think>...</think>  <tool_call>...</tool_call> (if tools needed)  <answer>...</answer> "

QUESTION_TMPL = "Question: {question}\nOptions: {options}\n"

# Plain single-turn answer (--agent plain): no system prompt, no tools, no zoom. For base models such as
# Qwen2.5-VL-7B-Instruct; the DeepEyes prompts above are not used on this path.
PLAIN_SUFFIX = "Answer with the option's letter from the given choices directly."

ABC = "ABCDEFGHIJK"


def format_options(options):
    s = "\n"
    for i, o in enumerate(options):
        s += f"{ABC[i]}. {o}\n"
    return s


def build(mode):
    """mode: 'zoom' (DeepEyes original), 'restore_generic', 'restore_typed', 'restore_typed7', 'placebo',
    'restore_global'.
    Returns (system, user_suffix, tool_response_suffix)."""
    if mode == "zoom":
        return system_prompt([ZOOM_TOOL]), USER_PROMPT_V2, USER_PROMPT_V2
    if mode in ("restore_generic", "placebo"):
        return system_prompt([ZOOM_TOOL, RESTORE_TOOL_GENERIC]), USER_PROMPT_RESTORE, USER_PROMPT_RESTORE
    if mode == "restore_typed":
        return system_prompt([ZOOM_TOOL, RESTORE_TOOL_TYPED]), USER_PROMPT_RESTORE, USER_PROMPT_RESTORE
    if mode == "restore_typed7":
        return system_prompt([ZOOM_TOOL, RESTORE_TOOL_TYPED7]), USER_PROMPT_RESTORE, USER_PROMPT_RESTORE
    if mode == "restore_global":
        return system_prompt([ZOOM_TOOL, RESTORE_TOOL_GLOBAL]), USER_PROMPT_RESTORE, USER_PROMPT_RESTORE
    raise ValueError(mode)


# Probe for degradation identification (E5a).
PROBE_OPTIONS = ["No visible degradation (clean image)", "Low resolution (pixelated, too few pixels)",
                 "Blur (out of focus or motion blur)", "Noise (grainy random speckles)",
                 "Low light (too dark, underexposed)", "JPEG compression artifacts (blocky)"]
PROBE_LABELS = ["clean", "lowres", "blur", "noise", "lowlight", "jpeg"]
PROBE_QUESTION = ("Which type of image quality degradation most affects this image? "
                  "Answer with the option's letter from the given choices directly.")


# E6: 11-way naming probe (F1) and per-type yes/no probes (F2).
PROBE11 = [("No visible degradation (clean image)", "clean"),
           ("Low resolution (pixelated, too few pixels)", "lowres"),
           ("Blur (out of focus or motion blur)", "blur"),
           ("Noise (grainy random speckles)", "noise"),
           ("JPEG compression artifacts (blocky)", "jpeg"),
           ("Low light (too dark, underexposed)", "lowlight"),
           ("Overexposure (too bright, washed-out highlights)", "overexposure"),
           ("Haze or fog (grey, low-contrast veil)", "haze"),
           ("Rain (rain streaks over the image)", "rain"),
           ("Snow (snowflakes over the image)", "snow"),
           ("Underwater color cast (blue-green tint, red colors lost)", "underwater")]
YN_SUFFIX = " Answer yes or no."
YN_QUESTIONS = {
    "lowlight": "Is this image too dark or underexposed?",
    "overexposure": "Is this image overexposed, too bright with washed-out highlights?",
    "blur": "Is this image blurry or out of focus?",
    "haze": "Is this image covered by haze or fog, a grey low-contrast veil?",
    "rain": "Are there rain streaks over this image?",
    "snow": "Are there snowflakes over this image?",
    "underwater": "Does this image have an underwater color cast, a blue-green tint with red colors lost?",
    "degraded": "Is the visual quality of this image degraded?",
}
# One yes/no question that lists the seven types (the E6R generic question lists four).
YN_LISTED = {"listed": ("Is this image affected by any of these degradations: low light (too dark), overexposure "
                        "(too bright), blur (out of focus), haze or fog, rain streaks, snowflakes, or an underwater "
                        "color cast?")}

# Stage-1 decision for Experiment B (self_global): should the whole image be deblurred before the
# unchanged DeepEyes episode? Separate single-turn query, so the DeepEyes prompt above stays untouched.
DECIDE_YN_OPTIONS = ["Yes, it is blurry and should be deblurred first", "No, it is sharp enough to read"]
DECIDE_YN_LABELS = ["restore", "keep"]
DECIDE_YN_QUESTION = ("Is this image too blurry to read its text reliably? "
                      "Answer with the option's letter from the given choices directly.")
# question-aware variant: the question the model will have to answer, without its answer options
DECIDE_QYN_TMPL = ("You will be asked: {question} Would deblurring the image first help you answer it? "
                   "Answer with the option's letter from the given choices directly.")

# Experiment B2: the same two-stage decision, worded for low resolution (restorer = super-resolution)
DECIDE_LR_OPTIONS = ["Yes, it is low-resolution and should be upscaled first", "No, its resolution is high enough to read"]
DECIDE_LR_QUESTION = ("Is this image too low in resolution to read its text reliably? "
                      "Answer with the option's letter from the given choices directly.")
DECIDE_QLR_TMPL = ("You will be asked: {question} Would upscaling the image to a higher resolution first help you "
                   "answer it? Answer with the option's letter from the given choices directly.")

# E6R: four per-type yes/no questions (the E6 wording) and one generic question listing the four types.
# p(yes) is read from the first token's logprobs; any4 = max over the four types, gen = the generic one.
E6R_YN_SUFFIX = " Answer yes or no."
E6R_YN_QUESTIONS = {
    "lowlight": "Is this image too dark or underexposed?",
    "blur": "Is this image blurry or out of focus?",
    "haze": "Is this image covered by haze or fog, a grey low-contrast veil?",
    "rain": "Are there rain streaks over this image?",
    "generic": ("Is this image affected by any of these degradations: low light (too dark), blur (out of focus), "
                "haze or fog, or rain streaks?"),
}
