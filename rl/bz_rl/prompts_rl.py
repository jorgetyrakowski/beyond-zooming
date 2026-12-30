"""Prompts for the RL pilot, taken from src/prompts.py so that training and evaluation see the same text: variant C1 is
the DeepEyes 'zoom' prompt, variant A adds the whole-image restore tool (the model only decides *when* to restore).
"""
import os
import sys

REPO = os.environ.get("BZ_UPSTREAM") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from src import prompts  # noqa: E402

ENV_NAME = {"A": "bz_restore_toolbox", "C1": "bz_zoom_toolbox"}
MODE = {"A": "restore_global", "C1": "zoom"}


def training_prompt(variant):
    """(system prompt, user suffix); the suffix is also what the tool response ends with."""
    return prompts.build(MODE[variant])[:2]


def question_text(question, options):
    return prompts.QUESTION_TMPL.format(question=question, options=prompts.format_options(options))
