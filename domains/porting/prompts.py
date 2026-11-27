"""Porting-domain text in the language chosen by HARNESS_PROMPT_LANG (see harness/prompts.py)."""
from domains.porting import prompts_en, prompts_pt
from harness.prompts import LANGUAGE

P = prompts_pt if LANGUAGE == "pt" else prompts_en
