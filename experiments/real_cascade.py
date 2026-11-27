"""Real cascade (W5): the fine-tuned model tries first; if the verifier rejects its answer, the full harness takes
over, receiving the rejected kernel and the verification result.

    .venv/bin/python experiments/real_cascade.py --first qwen7_lora-base [--suffix 640]

Reads the first-stage traces, runs the second stage (Nemotron Cascade 2 + full harness, on the MaaS endpoint) only
on the rejected tasks, and writes its traces to traces/<date>-nemotron-cascade-2-30b-real_cascade<suffix>/.
Summary: final accuracy (first stage right, or second stage right) and the compute of both stages added up.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from domains.porting.prompts import P as pt  # noqa: E402
from domains.porting.tasks import load as load_tasks  # noqa: E402
from domains.porting.tools import API_REFERENCE, RUN_PYTHON, SYSTEM, verify_tool  # noqa: E402
from domains.porting.verifier.verify import extract_code, verify  # noqa: E402
from experiments.traces import MAIN_SPLITS, ROOT, load, read  # noqa: E402
from harness.loop import LoopConfig, run_agent  # noqa: E402
from harness.model import ModelConfig  # noqa: E402

ACTIVE = {"qwen7_lora": 7.6, "qiskit2cudaq": 4.0, "nemotron-cascade-2-30b": 3.0}
SECOND = "nemotron-cascade-2-30b"

ap = argparse.ArgumentParser()
ap.add_argument("--first", default="qwen7_lora-base", help="<model>-<label> of the first-stage traces")
ap.add_argument("--suffix", default="", help="suffix for the output folder label (e.g. 640)")
a = ap.parse_args()

model1, label1 = a.first.rsplit("-", 1)
first = load(model1, label1)
tasks = {s + "/" + t["id"]: t for s in sorted(MAIN_SPLITS) for t in load_tasks(s)}
rejected = [k for k, x in first.items() if not x["score"]["correct"]]
print(f"first stage {a.first}: {len(first)} tasks, {len(rejected)} rejected -> second stage", flush=True)

mc = ModelConfig()            # endpoint, model and key from the HARNESS_* variables
cfg = LoopConfig(max_turns=8, force_final_answer=True, max_empty_turns=2, detect_repetition=True, clean_output=True)
folder = ROOT / "traces" / (time.strftime("%Y%m%d-%H%M%S") + f"-{SECOND}-real_cascade{a.suffix}")
folder.mkdir(parents=True, exist_ok=True)
for key in rejected:
    t = tasks[key]
    code = extract_code(first[key]["final_answer"])
    result = verify_tool(t, "fidelity").function(**{pt.CODE_ARG: code})
    request = pt.CASCADE_REQUEST.format(prompt=t["prompt"], code=code, result=result)
    tools = [RUN_PYTHON, verify_tool(t, "fidelity")]
    r = run_agent(SYSTEM + API_REFERENCE, request, tools, mc, cfg)
    if r.stop_reason == "model_error":
        time.sleep(60)
        r = run_agent(SYSTEM + API_REFERENCE, request, tools, mc, cfg)
    score = verify(t, r.final_answer)
    split = key.split("/")[0]
    (folder / f"{t['id']}.json").write_text(json.dumps({"task": t["id"], "split": split, "first_stage": a.first,
                                                        "score": score, **r.summary(), "events": r.events,
                                                        "messages": r.messages}, ensure_ascii=False, indent=1))
    print(f"  {t['id']}  second stage correct={score['correct']}  turns={r.turns}  stop={r.stop_reason}", flush=True)

second = {x["split"] + "/" + x["task"]: x for x in (read(f) for f in folder.glob("*.json"))}
n = len(first)
ok = sum(x["score"]["correct"] for x in first.values()) + sum(
    s["score"]["correct"] for s in second.values() if s["stop_reason"] != "model_error")
cost = sum(2 * ACTIVE[model1] * (x["input_tokens"] + x["output_tokens"]) / 1000 for x in first.values()) + sum(
    2 * ACTIVE[SECOND] * (s["input_tokens"] + s["output_tokens"]) / 1000 for s in second.values())
print(f"real cascade: accuracy {ok}/{n} = {100 * ok / n:.1f}%  TFLOP/task {cost / n:.1f}  "
      f"second stage on {100 * len(rejected) / n:.1f}% of the tasks", flush=True)
