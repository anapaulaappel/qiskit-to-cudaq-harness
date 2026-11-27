"""Pins the Portuguese text the model reads in the measured runs.

The digests were taken after checking, scenario by scenario, that the translated code sends the model exactly the
same messages as the code that produced the paper's results. If a digest changes, the protocol changed: the old
results are no longer comparable with new runs.
"""
import hashlib
import json

import domains.porting.prompts_en as domain_en
import domains.porting.prompts_pt as domain_pt
import harness.prompts_en as harness_en
import harness.prompts_pt as harness_pt


def _constants(module):
    return {k: v for k, v in vars(module).items() if k.isupper()}


def _digest(module):
    return hashlib.sha256(json.dumps(_constants(module), ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def test_portuguese_protocol_text_is_unchanged():
    assert _digest(harness_pt) == "abe9c7fdc68aad04d5acef7f077d90d6e220e21c3fa0a3f87ba0138f1744c915"
    assert _digest(domain_pt) == "97a1bc0ca110e11c57e4ca092dcac5b47635eeae2db97750fc3f662654ffb665"


def test_english_version_has_the_same_constants_and_placeholders():
    import string
    for pt, en in [(harness_pt, harness_en), (domain_pt, domain_en)]:
        a, b = _constants(pt), _constants(en)
        assert a.keys() == b.keys()
        for k, v in a.items():
            if isinstance(v, str):
                fields = lambda s: {f for _, f, _, _ in string.Formatter().parse(s) if f}
                assert fields(v) == fields(b[k]), k
            elif isinstance(v, dict):
                assert v.keys() == b[k].keys(), k


def test_english_task_header_replaces_only_the_header(monkeypatch):
    from domains.porting import tasks
    monkeypatch.setattr(tasks, "LANGUAGE", "en")
    monkeypatch.setattr(tasks, "P", domain_en)
    t = {"id": "x", "prompt": domain_pt.TASK_HEADER + "```python\nqc = 1\n```"}
    assert tasks._in_language(t)["prompt"] == domain_en.TASK_HEADER + "```python\nqc = 1\n```"
