"""Selects the language of the text the model reads: HARNESS_PROMPT_LANG=pt (default, the measured protocol) or en.

The English version exists to measure whether the prompt language matters (it is a separate experiment; every
result in the paper not labeled otherwise uses Portuguese).
"""
import os

from harness import prompts_en, prompts_pt

LANGUAGE = os.environ.get("HARNESS_PROMPT_LANG", "pt")
if LANGUAGE not in ("pt", "en"):
    raise ValueError(f"HARNESS_PROMPT_LANG must be 'pt' or 'en', not {LANGUAGE!r}")
P = prompts_pt if LANGUAGE == "pt" else prompts_en
