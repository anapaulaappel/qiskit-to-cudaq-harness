"""Runs the porting agent on tasks and scores each answer with the paper's verifier.

    .venv/bin/python run.py --split teste_tamanho --limit 3
    .venv/bin/python run.py --split teste_estilo --ids 3a1d9ce3e17d3636 --model llama3.2:3b
    .venv/bin/python run.py --split teste_tamanho --sample 20 --full --label full

Model and endpoint: --model/--base-url/--key-var or the HARNESS_* environment variables (see harness/model.py).
Prompt language: HARNESS_PROMPT_LANG=pt (default, the measured protocol) or en.
Each task writes its full trace to traces/<run>/<id>.json (the folder is not in git).
"""
import argparse
import json
import time
from pathlib import Path

from domains.porting.tasks import fewshot_examples, load, sample
from domains.porting.tools import API_REFERENCE, PARAM_REFERENCE, RUN_PYTHON, SYSTEM, VERIFY_LEVELS, verify_tool
from domains.porting.prompts import P as pt
from domains.porting.verifier.verify import extract_code, verify
from harness.loop import LoopConfig, run_agent
from harness.model import ModelConfig
from harness.prompts import LANGUAGE

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="teste_tamanho")
ap.add_argument("--limit", type=int, default=3)
ap.add_argument("--ids", nargs="*")
ap.add_argument("--model"); ap.add_argument("--base-url"); ap.add_argument("--key-var")
ap.add_argument("--max-turns", type=int, default=8)
ap.add_argument("--no-tools", action="store_true", help="baseline: a single attempt, no code execution")
ap.add_argument("--verify", choices=VERIFY_LEVELS,
                help="stage 2: verificar_kernel tool ('compile' = only says whether it compiles and runs)")
ap.add_argument("--stopping", action="store_true", help="stage 3: forced answer, empty-turn nudge, repetition warning")
ap.add_argument("--clean", action="store_true", help="stage 4: clean tool output")
ap.add_argument("--reference", action="store_true", help="CUDA-Q API reference in the system prompt")
ap.add_argument("--full", action="store_true", help="turns on verify=fidelity, stopping, clean and reference")
ap.add_argument("--no-verify", action="store_true", help="with --full: turn verification off")
ap.add_argument("--no-stopping", action="store_true", help="with --full: turn stopping rules off")
ap.add_argument("--no-clean", action="store_true", help="with --full: turn output cleaning off")
ap.add_argument("--sample", type=int, help="draw N tasks (fixed seed, balanced by circuit family)")
ap.add_argument("--autocheck", action="store_true", help="the harness checks the final answer and returns it if it fails")
ap.add_argument("--require-verify", action="store_true", help="accept a final answer only after verificar_kernel was called")
ap.add_argument("--examples", type=int, default=0, help="N solved examples before the task (the previous paper's 4-shot)")
ap.add_argument("--label", default="", help="short configuration name, used in the trace folder name")
a = ap.parse_args()
if a.full:
    a.verify, a.stopping, a.clean, a.reference = a.verify or "fidelity", True, True, True
    if a.no_verify: a.verify = None
    if a.no_stopping: a.stopping = False
    if a.no_clean: a.clean = False

mc = ModelConfig()
if a.model: mc.model = a.model
if a.base_url: mc.base_url = a.base_url
if a.key_var: mc.key_var = a.key_var
turns = (3 if a.autocheck else 1) if a.no_tools else a.max_turns
cfg = LoopConfig(max_turns=turns,
                 force_final_answer=a.stopping, max_empty_turns=2 if a.stopping else 0,
                 detect_repetition=a.stopping, clean_output=a.clean,
                 require_tool=pt.VERIFY_NAME if a.require_verify else None)
system = SYSTEM + (API_REFERENCE if a.reference else "")
examples = fewshot_examples(a.examples) if a.examples else None
config = {"model": mc.model, "no_tools": a.no_tools, "verify": a.verify, "stopping": a.stopping, "clean": a.clean,
          "reference": a.reference, "autocheck": a.autocheck, "examples": a.examples,
          "require_verify": a.require_verify, "max_turns": cfg.max_turns, "language": LANGUAGE}

run_name = time.strftime("%Y%m%d-%H%M%S") + f"-{mc.model.split('/')[-1].replace(':', '_')}" + (f"-{a.label}" if a.label else "")
folder = Path("traces") / run_name
folder.mkdir(parents=True, exist_ok=True)
tasks = sample(a.split, a.sample) if a.sample else load(a.split, a.limit, a.ids)
print(f"split={a.split} tasks={len(tasks)} config={config}")
correct = 0
for t in tasks:
    tools = [] if a.no_tools else [RUN_PYTHON] + ([verify_tool(t, a.verify)] if a.verify else [])
    if a.autocheck:
        checker = verify_tool(t, "binary")
        cfg.check_answer = lambda answer, v=checker: (lambda m: (m.startswith(pt.VERIFY_PASSED.split(":")[0]), m))(
            v.function(**{pt.CODE_ARG: extract_code(answer)}))
    sys_prompt = system + (PARAM_REFERENCE if a.reference and "args" in t else "")   # parametric functions
    r = run_agent(sys_prompt, t["prompt"], tools, mc, cfg, examples)
    if r.stop_reason == "model_error":          # server failure: wait and retry the whole task once
        time.sleep(60)
        r = run_agent(sys_prompt, t["prompt"], tools, mc, cfg, examples)
    score = verify(t, r.final_answer)
    correct += score["correct"]
    (folder / f"{t['id']}.json").write_text(json.dumps({"task": t["id"], "split": a.split, "config": config,
                                                        "score": score, **r.summary(),
                                                        "events": r.events, "messages": r.messages},
                                                       ensure_ascii=False, indent=1))
    print(f"  {t['id']}  correct={score['correct']!s:5}  status={score['status']:<16} turns={r.turns} "
          f"tools={r.tool_calls} stop={r.stop_reason} {r.seconds:.0f}s")
print(f"correct: {correct}/{len(tasks)}   traces in {folder}")
