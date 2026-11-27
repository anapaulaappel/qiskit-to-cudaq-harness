"""The agent loop.

    messages = [system instructions, task]
    repeat up to the turn limit:
        reply = model(messages, tools)
        if it did not request a tool -> that is the final answer, stop
        otherwise -> run each tool and send the result back as a "tool" message

Components with an on/off switch in `LoopConfig` (the ablation turns each one on and off):
  stage 3 (stopping rules)   force_final_answer, max_empty_turns, detect_repetition
  stage 4 (context)          clean_output
In-loop verification (stage 2) is a domain tool, not part of the loop.

Every step becomes an event in the trace, with time and tokens.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Callable

from harness.prompts import P
from harness.model import ModelConfig, TransientError, chat
from harness.tools import Tool, clean, run_call, truncate


@dataclass
class LoopConfig:
    max_turns: int = 8                   # how many times the model may answer (not counting the final request)
    tool_output_limit: int = 2000        # characters of each tool result the model gets to see
    # stage 3: stopping rules
    force_final_answer: bool = False     # at the limit, ask for the final answer without tools
    max_empty_turns: int = 0             # how many times to ask the model to continue after an empty turn
    detect_repetition: bool = False      # warn when the same call (same arguments) is repeated
    # stage 4: context
    clean_output: bool = False           # strip ANSI colors and temporary paths; shorten tracebacks
    # Automatic check of the final answer: the harness checks before accepting it and returns the result to the
    # model. Takes the answer and returns (passed, message). Does not depend on the model choosing to verify.
    check_answer: Callable[[str], tuple[bool, str]] | None = None
    max_corrections: int = 2             # how many times the harness returns a failed answer
    # Requires a tool to have been called before accepting the final answer (e.g. "verificar_kernel").
    require_tool: str | None = None
    max_insistences: int = 2


@dataclass
class Result:
    final_answer: str
    stop_reason: str                     # "final_answer", "forced_answer", "turn_limit", "model_error"
    turns: int
    tool_calls: int
    input_tokens: int
    output_tokens: int
    seconds: float
    events: list[dict] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)

    def summary(self) -> dict:
        d = asdict(self)
        d.pop("messages")
        d.pop("events")
        return d


def run_agent(system: str, task: str, tools: list[Tool],
              model_cfg: ModelConfig, cfg: LoopConfig | None = None,
              examples: list[dict] | None = None) -> Result:
    """examples: conversation turns (user/assistant) inserted between the system prompt and the task (few-shot)."""
    cfg = cfg or LoopConfig()
    table = {t.name: t for t in tools}
    api = [t.to_api() for t in tools] or None
    messages = [{"role": "system", "content": system}, *(examples or []), {"role": "user", "content": task}]
    events: list[dict] = []
    tok = {"in": 0, "out": 0}
    n_calls, empty, corrections, insistences = 0, 0, 0, 0
    tools_called: set[str] = set()
    already_run: set[str] = set()
    t0 = time.monotonic()
    final_answer, stop_reason, turn = "", "turn_limit", 0

    def call_model(turn: int, with_tools: bool):
        try:
            r = chat(messages, api if with_tools else None, model_cfg)
        except Exception as e:
            events.append({"turn": turn, "type": "model_error", "error": str(e)[:500],
                           "infrastructure": isinstance(e, TransientError)})
            return None
        tok["in"] += r.input_tokens
        tok["out"] += r.output_tokens
        messages.append(r.raw_message)
        events.append({"turn": turn, "type": "model", "text": r.text, "calls": r.calls,
                       "recovered_format": r.recovered_format, "retries": r.retries,
                       "finish_reason": r.finish_reason, "reasoning_chars": r.reasoning_chars,
                       "seconds": round(r.seconds, 2),
                       "input_tokens": r.input_tokens, "output_tokens": r.output_tokens})
        return r

    turn = 0
    while turn < cfg.max_turns:
        turn += 1
        r = call_model(turn, True)
        if r is None:
            stop_reason = "model_error"
            break

        if not r.calls:
            truncated = r.finish_reason == "length" and not r.text.strip()
            if truncated:                                 # always: a truncated reply is not a final answer
                messages.append({"role": "user", "content": P.TRUNCATED_REQUEST})
                events.append({"turn": turn, "type": "harness", "action": "truncated_answer"})
                continue
            if not r.text.strip() and empty < cfg.max_empty_turns:          # stage 3: empty turn
                empty += 1
                messages.append({"role": "user", "content": P.CONTINUE_REQUEST})
                events.append({"turn": turn, "type": "harness", "action": "asked_to_continue"})
                continue
            if (cfg.require_tool and cfg.require_tool not in tools_called
                    and insistences < cfg.max_insistences and turn < cfg.max_turns):
                insistences += 1
                messages.append({"role": "user", "content": P.REQUIRE_TOOL.format(tool=cfg.require_tool)})
                events.append({"turn": turn, "type": "harness", "action": "required_tool"})
                continue
            if cfg.check_answer is not None and corrections < cfg.max_corrections and turn < cfg.max_turns:
                passed, msg = cfg.check_answer(r.text)
                events.append({"turn": turn, "type": "harness", "action": "checked_answer", "passed": passed,
                               "message": msg})
                if not passed:
                    corrections += 1
                    messages.append({"role": "user", "content": P.ANSWER_FAILED_CHECK.format(message=msg)})
                    continue
            final_answer, stop_reason = r.text, "final_answer"
            break

        for c in r.calls:
            n_calls += 1
            tools_called.add(c["name"])
            ti = time.monotonic()
            output = run_call(table, c["name"], c["arguments"])
            if cfg.clean_output:                                            # stage 4
                output = clean(output)
            seen = truncate(output, cfg.tool_output_limit)
            signature = c["name"] + json.dumps(c["arguments"], sort_keys=True, ensure_ascii=False)
            repeated = signature in already_run
            already_run.add(signature)
            if cfg.detect_repetition and repeated:                          # stage 3
                seen += P.REPETITION_WARNING
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": seen})
            events.append({"turn": turn, "type": "tool", "name": c["name"], "arguments": c["arguments"],
                           "output": seen, "repeated": repeated, "seconds": round(time.monotonic() - ti, 2)})

    if stop_reason == "turn_limit" and cfg.force_final_answer:              # stage 3: forced answer
        messages.append({"role": "user", "content": P.FINAL_ANSWER_REQUEST})
        events.append({"turn": turn + 1, "type": "harness", "action": "asked_for_final_answer"})
        r = call_model(turn + 1, False)
        if r is not None:
            final_answer, stop_reason = r.text, "forced_answer"

    return Result(final_answer=final_answer, stop_reason=stop_reason, turns=turn, tool_calls=n_calls,
                  input_tokens=tok["in"], output_tokens=tok["out"], seconds=round(time.monotonic() - t0, 2),
                  events=events, messages=messages)
