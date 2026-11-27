"""Collects the traces of several runs into one table per configuration.

    .venv/bin/python experiments/summarize.py traces/2026*-nemotron-cascade-2-30b-* [--ref full]

Groups by the folder's run label (the text after the last "-", older Portuguese labels translated) and shows, per
configuration: correct answers with a Wilson 95% interval, mean turns and tool calls, tokens, time and why the agent
stopped. With --ref, compares each configuration with the reference one on the same tasks (exact McNemar test, on
the tasks whose outcome changed).

A run interrupted by a model-call error is never the agent's fault: it is left out of the counts and shown apart.
"""
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.traces import label_of, read  # noqa: E402

args = sys.argv[1:]
ref = None
if "--ref" in args:
    i = args.index("--ref")
    ref = args[i + 1]
    args = args[:i] + args[i + 2:]

groups = defaultdict(list)
for folder in args:
    p = Path(folder)
    for f in sorted(p.glob("*.json")):
        groups[label_of(p)].append(read(f))


def infra(d):
    return d["stop_reason"] == "model_error"


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - r), min(1.0, mid + r)


def mcnemar(b, c):
    """Exact two-sided p: b and c are the tasks only one of the two configurations got right."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


order = ["base", "ref", "exec", "ref_exec", "stop_clean", "verify", "full", "full_noverify", "full_nostop", "full_noclean"]
valid = {label: {d["split"] + "/" + d["task"]: d for d in runs if not infra(d)} for label, runs in groups.items()}
print(f"{'config':14s} {'correct':>9s} {'95% CI':>13s} {'turns':>6s} {'tools':>6s} {'tok_in':>8s} {'tok_out':>8s} {'sec':>5s}"
      + ("   vs " + ref + " (gained/lost, p)" if ref else ""))
for label in sorted(groups, key=lambda r: order.index(r) if r in order else 99):
    dropped = sum(infra(d) for d in groups[label])
    runs = list(valid[label].values())
    n = len(runs)
    if not n:
        print(f"{label:14s} all {dropped} runs failed with a model error")
        continue
    ok = sum(d["score"]["correct"] for d in runs)
    lo, hi = wilson(ok, n)
    mean = lambda k: sum(d[k] for d in runs) / n
    line = (f"{label:14s} {ok:>4d}/{n:<4d} {100*ok/n:3.0f}% [{100*lo:2.0f}-{100*hi:3.0f}] {mean('turns'):6.1f} "
            f"{mean('tool_calls'):6.1f} {mean('input_tokens'):8.0f} {mean('output_tokens'):8.0f} {mean('seconds'):5.0f}")
    if ref and label != ref and ref in valid:
        common = set(valid[label]) & set(valid[ref])
        gained = sum(valid[label][t]["score"]["correct"] and not valid[ref][t]["score"]["correct"] for t in common)
        lost = sum(valid[ref][t]["score"]["correct"] and not valid[label][t]["score"]["correct"] for t in common)
        line += f"   +{gained}/-{lost}, p={mcnemar(gained, lost):.3g}"
    print(line)
    right = Counter(d.get("split", "?") for d in runs if d["score"]["correct"])
    total = Counter(d.get("split", "?") for d in runs)
    failures = Counter(d["score"]["status"] for d in runs if not d["score"]["correct"])
    print(f"{'':14s} per split: " + ", ".join(f"{s.replace('teste_', '')} {right[s]}/{total[s]}" for s in sorted(total))
          + f" | failures: {dict(failures)}" + (f" | dropped (model error): {dropped}" if dropped else ""))
