"""Figure: accuracy vs compute per task (60 tasks), one point per system.

    python3 experiments/fig_cost.py   ->  results/fig_cost.pdf and .png (PAPER_DIR=...: also a copy there)

Compute ~ 2 x active parameters x tokens (input + output), as in experiments/cost.py. The simulated cascade is as in
experiments/analysis_ft_vs_harness.py; the real cascade reads the second-stage traces of experiments/real_cascade.py.
Categorical palette validated for color-vision deficiencies; identity is also carried by marker shape and a direct
label on each point. Points without traces are skipped.
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.traces import ROOT, load  # noqa: E402

ACTIVE = {"qiskit2cudaq": 4.0, "nemotron": 4.0, "qwen7": 7.6, "qwen7_lora": 7.6,
          "nemotron-cascade-2-30b": 3.0, "glm-53-flash": 18.0, "llama-4-scout-17b-16e-w4a16": 17.0}
C = "nemotron-cascade-2-30b"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
TEXT, TEXT2, GRID, BACKGROUND = "#2b2b29", "#6b6b66", "#e6e5e0", "#fcfcfb"


def tf(m, x):
    return 2 * ACTIVE[m] * (x["input_tokens"] + x["output_tokens"]) / 1000


def point(m, label):
    D = load(m, label)
    if not D:
        return None
    return 100 * sum(x["score"]["correct"] for x in D.values()) / len(D), sum(tf(m, x) for x in D.values()) / len(D)


def simulated_cascade(m_ft):
    L, H = load(m_ft, "base"), load(C, "full")
    t = sorted(set(L) & set(H))
    acc = 100 * sum(L[k]["score"]["correct"] or H[k]["score"]["correct"] for k in t) / len(t)
    c = sum(tf(m_ft, L[k]) + (0 if L[k]["score"]["correct"] else tf(C, H[k])) for k in t) / len(t)
    return acc, c


def real_cascade(m_ft, suffix=""):
    L, S = load(m_ft, "base"), load(C, "real_cascade" + suffix)
    if not S:
        return None
    acc = 100 * sum(L[k]["score"]["correct"] or (k in S and S[k]["score"]["correct"]) for k in L) / len(L)
    c = (sum(tf(m_ft, x) for x in L.values()) + sum(tf(C, x) for x in S.values())) / len(L)
    return acc, c


# (label, (accuracy, TFLOP), category, label offset in points)
points = [
    ("Nemotron 4B + LoRA", point("qiskit2cudaq", "base"), "single", (6, -10)),
    ("Qwen 7B + LoRA", point("qwen7_lora", "base"), "single", (-8, -7)),
    ("Nemotron 4B + 4 examples", point("nemotron", "fewshot"), "single", (6, -10)),
    ("Cascade 2 + reference", point(C, "ref"), "single", (6, 2)),
    ("Cascade 2 (3B active) + harness", point(C, "full"), "harness", (7, -9)),
    ("GLM-5.3 Flash (18B active) + harness", point("glm-53-flash", "full"), "harness", (8, -11)),
    ("Llama 4 Scout + reference", point("llama-4-scout-17b-16e-w4a16", "ref"), "single", (7, 4)),
    ("Llama 4 Scout (17B active) + harness", point("llama-4-scout-17b-16e-w4a16", "full_pyparse"), "harness", (7, -4)),
    ("Qwen 7B + harness", point("qwen7", "full"), "harness", (7, -4)),
    ("Nemotron 4B + harness", point("nemotron", "full"), "harness", (7, -4)),
    ("Qwen 7B + LoRA → harness", real_cascade("qwen7_lora"), "cascade", (-8, 1)),
    ("Nemotron 4B + LoRA → harness (simulated)", simulated_cascade("qiskit2cudaq"), "cascade", (6, 10)),
]
points = [p for p in points if p[1] is not None]
style = {"single": (BLUE, "o", "Single attempt (fine-tuned or prompted)"),
         "harness": (ORANGE, "s", "Full harness"),
         "cascade": (AQUA, "D", "Verifier-gated cascade")}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
fig, ax = plt.subplots(figsize=(7.0, 4.8), dpi=200)
fig.patch.set_facecolor(BACKGROUND)
ax.set_facecolor(BACKGROUND)
for cat, (color, marker, name) in style.items():
    xs = [p[1][1] for p in points if p[2] == cat]
    ys = [p[1][0] for p in points if p[2] == cat]
    ax.scatter(xs, ys, s=58, c=color, marker=marker, label=name, zorder=3, edgecolors=BACKGROUND, linewidths=2)
for label, (y, x), cat, (dx, dy) in points:
    ax.annotate(label, (x, y), textcoords="offset points", xytext=(dx, dy), fontsize=7.5, color=TEXT,
                ha="center" if dx == 0 else ("right" if dx < 0 else "left"), va="center", zorder=4)
ax.set_xscale("log")
ax.set_xlim(3, 400)
ax.set_ylim(15, 107)
ax.set_xlabel("Estimated inference compute per task (TFLOP, log scale)", color=TEXT2)
ax.set_ylabel("Tasks correct (%)", color=TEXT2)
ax.grid(True, which="major", color=GRID, linewidth=0.8, zorder=0)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color(GRID)
ax.tick_params(colors=TEXT2)
# legend below the plot area, so it never covers the points
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=8, labelcolor=TEXT)
fig.tight_layout()
targets = [ROOT / "results/fig_cost.pdf", ROOT / "results/fig_cost.png"]
if os.environ.get("PAPER_DIR"):                       # optional copy next to the paper's LaTeX source
    targets.append(Path(os.environ["PAPER_DIR"]) / "fig_cost.pdf")
for target in targets:
    fig.savefig(target, facecolor=BACKGROUND, bbox_inches="tight")
print("ok:", [(p[0], round(p[1][0], 1), round(p[1][1], 1)) for p in points])
