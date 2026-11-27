"""Compute cost per configuration: accuracy, tokens and approximate compute per task and per solved task.

    .venv/bin/python experiments/cost.py [--csv results/cost.csv]

Inference compute is approximated as 2 x active parameters x tokens processed (input + output, summed over all
turns). It is an upper bound: each turn's input repeats the previous context, which a server with prefix caching
does not recompute. Active and total parameters come from the official model cards (see the paper). Runs
interrupted by a model error are left out, as everywhere else in the project.
"""
import csv
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.traces import MAIN_SPLITS, ROOT, label_of, read  # noqa: E402

# model name in the trace folder -> (display name, active parameters, total parameters), in billions
MODELS = {
    "nemotron": ("Nemotron 3 Nano 4B (base)", 4.0, 4.0),
    "qiskit2cudaq": ("Nemotron 3 Nano 4B + LoRA", 4.0, 4.0),
    "qwen7": ("Qwen2.5-Coder 7B (base)", 7.6, 7.6),
    "qwen7_lora": ("Qwen2.5-Coder 7B + LoRA", 7.6, 7.6),
    "nemotron-cascade-2-30b": ("Nemotron Cascade 2 30B-A3B", 3.0, 31.6),
    "glm-53-flash": ("GLM-5.3 Flash (320B-A18B)", 18.0, 321.0),
    "llama-4-scout-17b-16e-w4a16": ("Llama 4 Scout 17B-16E (W4A16)", 17.0, 109.0),
}


def rows():
    out = []
    for folder in sorted(set(Path(p).parent for p in glob.glob(str(ROOT / "traces/2026*/*.json")))):
        rest = folder.name.split("-", 2)[2]       # YYYYMMDD-HHMMSS-<model>-<label>
        if "-" not in rest:                       # early runs without a configuration label
            continue
        model = rest.rsplit("-", 1)[0]
        if model not in MODELS:
            continue
        for f in folder.glob("*.json"):
            d = read(f)
            if d.get("split") in MAIN_SPLITS and d["stop_reason"] != "model_error":
                out.append((model, label_of(folder), d))
    return out


def main():
    groups = {}
    for model, label, d in rows():
        groups.setdefault((model, label), {})[d["task"] + d["split"]] = d   # latest run of each task
    table = []
    for (model, label), runs in sorted(groups.items()):
        runs = list(runs.values())
        n = len(runs)
        if n < 20:
            continue
        acc = sum(d["score"]["correct"] for d in runs) / n
        tin = sum(d["input_tokens"] for d in runs) / n
        tout = sum(d["output_tokens"] for d in runs) / n
        name, active, total = MODELS[model]
        gflop = 2 * active * (tin + tout)          # billions of parameters x tokens x 2 = GFLOP
        table.append({"model": name, "config": label, "tasks": n, "accuracy": round(acc, 3),
                      "input_tokens": round(tin), "output_tokens": round(tout),
                      "active_params_B": active, "total_params_B": total,
                      "TFLOP_per_task": round(gflop / 1000, 2),
                      "TFLOP_per_solved_task": round(gflop / 1000 / acc, 2) if acc else None})
    base = next((r for r in table if r["model"].startswith("Nemotron 3 Nano 4B + LoRA") and r["config"] == "base"), None)
    for r in table:
        r["relative_cost"] = round(r["TFLOP_per_task"] / base["TFLOP_per_task"], 1) if base else None
    print(f"{'model':30s} {'config':14s} {'n':>4s} {'acc':>7s} {'tok_in':>7s} {'tok_out':>7s} {'active':>7s} "
          f"{'TFLOP/task':>10s} {'TFLOP/solved':>12s} {'rel.':>5s}")
    for r in sorted(table, key=lambda r: r["TFLOP_per_task"]):
        print(f"{r['model']:30s} {r['config']:14s} {r['tasks']:4d} {100*r['accuracy']:6.1f}% {r['input_tokens']:7d} "
              f"{r['output_tokens']:7d} {r['active_params_B']:6.1f}B {r['TFLOP_per_task']:10.2f} "
              f"{(r['TFLOP_per_solved_task'] or 0):12.2f} {(r['relative_cost'] or 0):5.1f}")
    if "--csv" in sys.argv:
        target = Path(sys.argv[sys.argv.index("--csv") + 1])
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(table[0].keys()))
            w.writeheader()
            w.writerows(table)
        print("csv:", target)


if __name__ == "__main__":
    main()
