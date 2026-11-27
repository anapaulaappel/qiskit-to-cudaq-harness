"""Offline "fine-tuning or harness" analyses, computed from the traces.

    .venv/bin/python experiments/analysis_ft_vs_harness.py [--640]

A2  task-by-task comparison: Qwen 7B + LoRA (single attempt) vs Cascade + harness, on the same tasks.
A6/W5  simulated cascade: the fine-tuned model tries first; if the verifier rejects its answer, the harness takes over.
       Correct = LoRA right, or LoRA wrong and harness right. Cost = LoRA cost + (if rejected) the harness cost on
       that task. Simulation: the harness starts from scratch, not from the LoRA's kernel (see real_cascade.py).
W2  accuracy vs turn budget (1, 2, 4, 8), estimated from the traces: counts as correct whoever was right within k turns.
A5  break-even with LoRA training: training compute ~ 6 x parameters x training tokens (upper bound; LoRA does not
    compute gradients for the frozen weights).
W7  tool-call rate per model x configuration.

Inference compute ~ 2 x active parameters x tokens (input + output), as in experiments/cost.py.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.traces import load  # noqa: E402

ACTIVE = {"qiskit2cudaq": 4.0, "nemotron": 4.0, "qwen7": 7.6, "qwen7_lora": 7.6,
          "nemotron-cascade-2-30b": 3.0, "glm-53-flash": 18.0}
# training tokens and time, from qiskit-to-cudaq/results/treino_*_historico.json
TRAINING = {"qiskit2cudaq": (4.0, 1_224_640, 29.4), "qwen7_lora": (7.6, 1_184_070, 36.0)}
C, G = "nemotron-cascade-2-30b", "glm-53-flash"


def tflop(model, x):
    return 2 * ACTIVE[model] * (x["input_tokens"] + x["output_tokens"]) / 1000


def mcnemar(g, p):
    n = g + p
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(g, p) + 1)) / 2 ** n)


def a2_and_cascade(lora_label, harness_label, title):
    print(f"\n=== {title} ===")
    for lora_model, label in [("qwen7_lora", lora_label), ("qiskit2cudaq", "base" if lora_label == "base" else None)]:
        if label is None:
            continue
        L, H = load(lora_model, label), load(C, harness_label)
        common = sorted(set(L) & set(H))
        if not common:
            print(f"   ({lora_model}: no tasks in common with the harness)")
            continue
        only_l = [t for t in common if L[t]["score"]["correct"] and not H[t]["score"]["correct"]]
        only_h = [t for t in common if H[t]["score"]["correct"] and not L[t]["score"]["correct"]]
        both = sum(L[t]["score"]["correct"] and H[t]["score"]["correct"] for t in common)
        neither = sum(not L[t]["score"]["correct"] and not H[t]["score"]["correct"] for t in common)
        n = len(common)
        print(f"-- {lora_model} (single attempt) vs Cascade + harness, {n} tasks")
        print(f"   both right {both}, neither {neither}, only the LoRA {len(only_l)}, only the harness {len(only_h)}; "
              f"McNemar p={mcnemar(len(only_l), len(only_h)):.3g}")
        per_split = lambda lst: {s.replace("teste_", ""): sum(t.startswith(s) for t in lst)
                                 for s in ["teste_estilo", "teste_estrutura", "teste_tamanho"]}
        print(f"   only the LoRA per split: {per_split(only_l)} | only the harness per split: {per_split(only_h)}")
        for name, right, cost in [
                ("always LoRA", lambda t: L[t]["score"]["correct"], lambda t: tflop(lora_model, L[t])),
                ("always harness", lambda t: H[t]["score"]["correct"], lambda t: tflop(C, H[t])),
                ("cascade LoRA -> harness", lambda t: L[t]["score"]["correct"] or H[t]["score"]["correct"],
                 lambda t: tflop(lora_model, L[t]) + (0 if L[t]["score"]["correct"] else tflop(C, H[t])))]:
            acc = sum(right(t) for t in common) / n
            c = sum(cost(t) for t in common) / n
            print(f"   {name:24s} accuracy {100 * acc:5.1f}%  TFLOP/task {c:6.1f}  TFLOP/solved {c / acc:6.1f}")
        rejected = sum(not L[t]["score"]["correct"] for t in common) / n
        print(f"   the second stage runs on {100 * rejected:.1f}% of the tasks")


def w2():
    print("\n=== W2: accuracy vs turn budget (estimated from the traces, 60 tasks) ===")
    for m in (C, G):
        D = load(m, "full")
        n = len(D)
        line = []
        for k in (1, 2, 4, 8):
            ok = sum(x["score"]["correct"] and x["turns"] <= k for x in D.values())
            tok = sum(e["input_tokens"] + e["output_tokens"]
                      for x in D.values() for e in [e for e in x["events"] if e["type"] == "model"][:k])
            line.append(f"k={k}: {100 * ok / n:5.1f}% ({2 * ACTIVE[m] * tok / n / 1000:5.1f} TFLOP)")
        print(f"   {m:24s} " + "  ".join(line))


def a5(harness_label, title):
    print(f"\n=== A5: break-even with training ({title}) ===")
    H = load(C, harness_label)
    ch = sum(tflop(C, x) for x in H.values()) / len(H)
    for m, (params, tokens, minutes) in TRAINING.items():
        L = load(m, "base640" if harness_label == "full640" and m == "qwen7_lora" else "base")
        if not L:
            continue
        cl = sum(tflop(m, x) for x in L.values()) / len(L)
        training = 6 * params * tokens / 1000          # TFLOP (billions x tokens x 6 / 1000)
        n_eq = training / (ch - cl) if ch > cl else float("inf")
        print(f"   {m:14s} training ~ {training:9,.0f} TFLOP ({minutes} min on one L4); inference {cl:5.1f} vs harness "
              f"{ch:5.1f} TFLOP/task -> training pays off after ~ {n_eq:,.0f} tasks")


def w7():
    print("\n=== W7: tool calls per model x configuration (60 tasks) ===")
    for m, label in [("nemotron", "ref"), ("nemotron", "full"), ("nemotron", "fewshot_full"), ("qiskit2cudaq", "full"),
                     ("qwen7", "full"), ("qwen7_lora", "full"), ("qwen7", "full_require"),
                     ("qwen7_lora", "full_require"), (C, "full"), (C, "ref_exec"), (G, "full")]:
        D = load(m, label)
        if not D:
            continue
        n = len(D)
        some = sum(x["tool_calls"] > 0 for x in D.values())
        mean = sum(x["tool_calls"] for x in D.values()) / n
        verified = sum(any(e["type"] == "tool" and e["name"] == "verificar_kernel" for e in x["events"])
                       for x in D.values())
        print(f"   {m:24s} {label:14s} tasks with a tool call {100 * some / n:5.1f}%  calls/task {mean:4.1f}  "
              f"called the verifier {100 * verified / n:5.1f}%")


a2_and_cascade("base", "full", "A2 + simulated cascade, 60 tasks")
if "--640" in sys.argv:
    a2_and_cascade("base640", "full640", "A2 + simulated cascade, 640 tasks")
w2()
a5("full", "60 tasks")
if "--640" in sys.argv:
    a5("full640", "640 tasks")
w7()
