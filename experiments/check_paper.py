"""Checks the paper's numbers against the traces.

    .venv/bin/python experiments/check_paper.py [path/to/main.tex]

For every number in the tables and in the main sentences, recomputes it from the traces, formats it as in the LaTeX
source and looks for the exact snippet in main.tex. Prints OK or MISMATCH with the recomputed value. Runs
interrupted by a model error are left out, as everywhere else in the project.
"""
import glob
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.traces import ROOT, load, read  # noqa: E402

if len(sys.argv) < 2 and "PAPER_TEX" not in os.environ:
    sys.exit("usage: check_paper.py path/to/main.tex   (or set PAPER_TEX)")
TEX = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ["PAPER_TEX"]).read_text()
BUDGET_2048 = ROOT / "traces" / "orcamento2048"      # runs with a 2048-token output budget (Section "pitfall")
results = []


def correct(d):
    return sum(x["score"]["correct"] for x in d.values()), len(d)


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0, mid - r), min(1, mid + r)


def mcnemar(a, b):
    common = set(a) & set(b)
    g = sum(a[t]["score"]["correct"] and not b[t]["score"]["correct"] for t in common)
    p = sum(b[t]["score"]["correct"] and not a[t]["score"]["correct"] for t in common)
    n = g + p
    pv = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(g, p) + 1)) / 2 ** n)
    return g, p, pv


def mean_input_tokens(d):
    return round(sum(x["input_tokens"] for x in d.values()) / len(d))


def pct(k, n, digits=0):
    return f"{100 * k / n:.{digits}f}"


def ci(k, n):
    lo, hi = wilson(k, n)
    return f"{100 * lo:.0f}--{100 * hi:.0f}"


def thousands(x):
    return f"{x:,}".replace(",", "{,}")


def pval(pv):
    """Two decimals, or the exact three-decimal value when it ends in 5 (0.625, 0.125): no ambiguous rounding."""
    return "1" if pv == 1 else (f"{pv:.3f}" if round(pv * 1000) % 10 == 5 else f"{pv:.2f}")


def _flat(text):
    return " ".join(text.split())


TEX_FLAT = _flat(TEX)


def check(description, snippet):
    ok = _flat(snippet) in TEX_FLAT                   # line breaks and spacing in the LaTeX source do not matter
    results.append(ok)
    print(f"{'OK      ' if ok else 'MISMATCH'} {description}: {snippet}")


# ---------------------------------------------------------------- Ablation table (Cascade, 60 tasks, 8192 tokens)
C = "nemotron-cascade-2-30b"
full = load(C, "full")
k, n = correct(full)
check("ablation: full", f"\\textbf{{{pct(k, n)}\\%}} & {ci(k, n)} & --- & {thousands(mean_input_tokens(full))}")
for label, tex_label in [("base", "Single attempt, no reference"), ("ref", "Single attempt + API reference"),
                         ("ref_exec", "Reference + execute"), ("full_noverify", "Full without verification"),
                         ("full_nostop", "Full without stopping rules"), ("full_noclean", "Full without output cleaning"),
                         ("full_noref", "Full without API reference"), ("full_autocheck", "Full + final-answer check")]:
    d = load(C, label)
    k, n = correct(d)
    g, p, _ = mcnemar(d, full)
    check(f"ablation: {label}", f"{tex_label} & {pct(k, n)}\\% & {ci(k, n)} &")
    check(f"ablation: {label} McNemar", f"+{g}/-{p}" if g else f"-{p}")
    check(f"ablation: {label} tokens", f"{thousands(mean_input_tokens(d))}\\\\")

# ---------------------------------------------------------------- Repetition
rep = load(C, "full_repeat")
k, n = correct(rep)
g, p, _ = mcnemar(rep, full)
check("repetition", f"({k} of {n}, no task\nchanged outcome)" if g == p == 0 else f"{k} of {n}")

# ---------------------------------------------------------------- 2048-token budget
b = {label: load(C, label, root=BUDGET_2048) for label in ["full", "full_nostop", "ref_exec"]}
k, n = correct(b["full"])
check("2048: full", f"full harness reached {pct(k, n)}\\%")
_, pp, pv = mcnemar(b["full_nostop"], b["full"])
check("2048: without stopping rules", f"cost {round(100 * pp / n)} points ($p={pv:.2f}$)")
k, n = correct(b["ref_exec"])
check("2048: reference + execute", f"fell to {pct(k, n)}\\%")
empty = [e["output_tokens"] for f in glob.glob(str(BUDGET_2048 / f"2026*-{C}-*/*.json"))
         for e in read(f)["events"] if e["type"] == "model" and not e["text"].strip() and not e["calls"]]
check("2048: empty turns", f"{sum(t >= 2040 for t in empty)} of {len(empty)} empty turns")

# ---------------------------------------------------------------- GLM
G = "glm-53-flash"
for label, text in [("base", "{p}\\% [{ci}] in a single attempt without the reference"), ("ref", "{p}\\% with it"),
                    ("ref_exec", "{p}\\% with\nexecution"), ("full", "{p}\\% [{ci}] with the full harness")]:
    k, n = correct(load(G, label))
    check(f"GLM: {label}", text.format(p=pct(k, n), ci=ci(k, n)))

# ---------------------------------------------------------------- 2x2 on Nemotron 4B
rows_2x2 = [("nemotron", "base", "Base model, no knowledge & {p}\\% [{ci}]"),
            ("nemotron", "ref", "Base model + API reference & {p}\\% [{ci}]"),
            ("nemotron", "full", "& {p}\\% [{ci}]\\\\\nBase model + the previous"),
            ("nemotron", "fewshot", "4 examples & \\textbf{{{p}\\%}} [{ci}]"),
            ("nemotron", "fewshot_full", "[72--91] & {p}\\% [{ci}]"),
            ("qiskit2cudaq", "base", "LoRA adapter & {p}\\% [{ci}]"),
            ("qiskit2cudaq", "full", "[70--89] & {p}\\% [{ci}]")]
for m, label, text in rows_2x2:
    k, n = correct(load(m, label))
    check(f"2x2: {m}/{label}", text.format(p=pct(k, n), ci=ci(k, n)))
g, p, pv = mcnemar(load("qiskit2cudaq", "base"), load("nemotron", "full"))
check("2x2: LoRA vs base+harness", f"($+{p}/-{g}$, $p<10^{{-8}}$)")
g, p, pv = mcnemar(load("qiskit2cudaq", "full"), load("qiskit2cudaq", "base"))
check("2x2: LoRA+harness vs LoRA", f"($+{g}/-{p}$, $p={pv:.2f}$)")

# ---------------------------------------------------------------- Binary feedback
d = load(C, "full_binary")
k, n = correct(d)
g, p, _ = mcnemar(d, full)
check("binary feedback", f"give the same {pct(k, n)}\\% ($+{g}/-{p}$)")

# ---------------------------------------------------------------- Hard tasks
for m, name in [(G, "GLM-5.3 Flash"), (C, "Nemotron Cascade 2 30B-A3B")]:
    for split, tex_label in [("teste_converter_hard", "48 parametric functions"), ("teste_qedc", "27 QED-C kernels")]:
        (k0, n0), (k1, n1), (k2, n2) = [correct(load(m, label, {split})) for label in ["base", "ref", "full"]]
        check(f"hard: {m}/{split}", f"{name} & {tex_label} & {pct(k0, n0)}\\% & {pct(k1, n1)}\\% & "
                                    f"\\textbf{{{pct(k2, n2)}\\%}} [{ci(k2, n2)}]")
for m, text in [(G, "GLM still translates\n{k} of {n} QED-C kernels"), (C, "Nemotron Cascade 2 30B-A3B translates {k} of {n}")]:
    k, n = correct(load(m, "full_noqiskit", {"teste_qedc"}))
    check(f"QED-C without Qiskit: {m}", text.format(k=k, n=n))

# ---------------------------------------------------------------- All 640 tasks
for m, name in [(G, "GLM-5.3 Flash, full harness"), (C, "Nemotron Cascade 2 30B, full harness")]:
    d = load(m, "full640")
    k, n = correct(d)
    lo, hi = wilson(k, n)
    per_split = [correct({t: x for t, x in d.items() if x["split"] == s})
                 for s in ["teste_tamanho", "teste_estrutura", "teste_estilo"]]
    cells = " & ".join("100\\%" if a == b else f"{100 * a / b:.1f}\\%" for a, b in per_split)
    check(f"640: {m} total", f"{100 * k / n:.1f}\\%")
    check(f"640: {m} CI", f"[{100 * lo:.1f}--{100 * hi:.1f}]".replace("100.0", "100"))
    check(f"640: {m} per split", cells)
    check(f"640: {m} tokens", thousands(mean_input_tokens(d)))

# ---------------------------------------------------------------- Cost table (2 x active parameters x tokens)
ACTIVE = {"qiskit2cudaq": 4.0, "nemotron": 4.0, C: 3.0, G: 18.0, "qwen7": 7.6, "qwen7_lora": 7.6}
reference = None
for m, label, tex_label in [("qiskit2cudaq", "base", "Nemotron 4B + LoRA, single attempt"),
                            ("nemotron", "fewshot", "Nemotron 4B base + 4 examples, single attempt"),
                            (C, "ref", "Nemotron Cascade 2, single attempt + reference"),
                            (C, "full", "Nemotron Cascade 2, full harness &"),
                            (C, "full640", "Nemotron Cascade 2, full harness (640 tasks)"),
                            ("nemotron", "full", "Nemotron 4B base, full harness"),
                            (G, "full640", "GLM-5.3 Flash, full harness (640 tasks)"),
                            ("qwen7_lora", "base", "Qwen2.5-Coder 7B + LoRA, single attempt"),
                            ("qwen7_lora", "full", "Qwen2.5-Coder 7B + LoRA, full harness"),
                            ("qwen7", "full", "Qwen2.5-Coder 7B base, full harness")]:
    d = load(m, label)
    k, n = correct(d)
    tf = 2 * ACTIVE[m] * sum(x["input_tokens"] + x["output_tokens"] for x in d.values()) / n / 1000
    reference = reference or tf
    per_solved = tf / (k / n)
    accuracy = f"{100 * k / n:.1f}" if n == 640 else f"{100 * k / n:.0f}"
    fmt = lambda v: f"{v:.0f}" if v >= 100 and "4B base, full" in tex_label else f"{v:.1f}"
    check(f"cost: {tex_label}", f"{accuracy}\\% & {tf:.1f} & {fmt(per_solved)}")
    rel = tf / reference
    check(f"relative cost: {tex_label}", f"{rel:.1f}$\\times$" if rel < 10 or rel % 1 else f"{rel:.0f}$\\times$")

# ---------------------------------------------------------------- Weak verifier (compiles and runs)
d = load(C, "full_compile")
k, n = correct(d)
g, p, pv = mcnemar(d, full)
check("weak verifier row", f"Full, weak verifier (compiles and runs) & {pct(k, n)}\\% & {ci(k, n)} & $+{g}/-{p}$, "
                           f"$p={pv:.2f}$ & {thousands(mean_input_tokens(d))}")

# ---------------------------------------------------------------- Prompt language
for m, pt_label, en_label, text in [
        (C, "full_pt", "full_en", "full harness went from {a}\\% to {b}\\% ($+{g}/-{p}$, $p={pv}$)"),
        ("nemotron", "ref", "ref_en", "single attempt from {a}\\% to {b}\\% ($+{g}/-{p}$, $p={pv}$)"),
        ("qiskit2cudaq", "base", "base_en", "from {a}\\% to {b}\\% ($+{g}/-{p}$, $p={pv}$)")]:
    a, b = load(m, pt_label), load(m, en_label)
    g, p, pv = mcnemar(b, a)
    check(f"language: {m}", text.format(a=pct(*correct(a)), b=pct(*correct(b)), g=g, p=p,
                                        pv=pval(pv)))
same = sum(load(C, "full_pt")[t]["final_answer"] == full[t]["final_answer"] for t in full)
check("language: control identical", f"({same} of {len(full)} identical final answers)")

# ---------------------------------------------------------------- Llama 4 Scout
L4 = "llama-4-scout-17b-16e-w4a16"
ref_l, old_l, new_l = load(L4, "ref"), load(L4, "full"), load(L4, "full_pyparse")
check("Llama: single attempt", f"solves {pct(*correct(ref_l))}\\% [{ci(*correct(ref_l))}]")
check("Llama: first harness", f"first scored {pct(*correct(old_l))}\\%")
check("Llama: no kernel", f"({sum(x['score']['status'] == 'no_kernel' for x in old_l.values())} tasks ended without a kernel)")
called = sum(any(e["type"] == "tool" and e["name"] == "verificar_kernel" for e in x["events"]) for x in new_l.values())
g, p, pv = mcnemar(new_l, ref_l)
check("Llama: parsed harness", f"called the verifier in {called}\nof {len(new_l)} tasks and reached "
                               f"{pct(*correct(new_l))}\\% [{ci(*correct(new_l))}]")
check("Llama: vs single attempt", f"($+{g}/-{p}$, $p={pval(pv)}$)")

# ---------------------------------------------------------------- 7B adapter re-measured and cascades (640)
ACTIVE["llama-4-scout-17b-16e-w4a16"] = 17.0
tflop = lambda m, d: 2 * ACTIVE[m] * sum(x["input_tokens"] + x["output_tokens"] for x in d.values()) / len(d) / 1000
q640 = load("qwen7_lora", "base640")
k, n = correct(q640)
lo, hi = wilson(k, n)
cells = " & ".join("100\\%" if a == b else f"{100 * a / b:.1f}\\%" for a, b in
                   [correct({t: x for t, x in q640.items() if x["split"] == s_}) for s_ in
                    ["teste_tamanho", "teste_estrutura", "teste_estilo"]])
check("640: Qwen LoRA row", f"Qwen2.5-Coder 7B, LoRA (re-measured) & {100 * k / n:.1f}\\% [{100 * lo:.1f}--{100 * hi:.1f}] "
                            f"& {cells}\\\\")
check("640: Qwen LoRA input tokens (text)", f"against {mean_input_tokens(q640)} for the 7B adapter's single attempt")
for suffix, first_label, harness_label in [("", "base", "full"), ("640", "base640", "full640")]:
    F, S = load("qwen7_lora", first_label), load(C, "real_cascade" + suffix)
    ok = {t: F[t]["score"]["correct"] or (t in S and S[t]["score"]["correct"]) for t in F}
    k, n = sum(ok.values()), len(F)
    cost = (sum(2 * 7.6 * (x["input_tokens"] + x["output_tokens"]) for x in F.values()) +
            sum(2 * 3.0 * (x["input_tokens"] + x["output_tokens"]) for x in S.values())) / n / 1000
    rejected = sum(not x["score"]["correct"] for x in F.values())
    acc = "100\\%" if k == n else f"{100 * k / n:.1f}\\%"
    label = "Cascade: Qwen 7B + LoRA, then harness, real" if not suffix else "All 640: \\textbf{cascade, real}"
    acc_cell = acc if not suffix else f"\\textbf{{{acc}}}"
    check(f"real cascade {suffix or 60}", f"{label} & {acc_cell} & {cost:.1f} & {100 * rejected / n:.1f}\\%")
    rel = cost / 5.23
    row = "Cascade: Qwen 7B + LoRA, then harness" + (" (640)" if suffix else "")
    check(f"cost row cascade {suffix or 60}", f"{row} & 7.6B, 3B & {acc} & {cost:.1f} & {cost / (k / n):.1f} & {rel:.1f}$\\times$")
    if suffix:
        H = load(C, harness_label)
        common = set(F) & set(H)
        only_f = sum(F[t]["score"]["correct"] and not H[t]["score"]["correct"] for t in common)
        only_h = sum(H[t]["score"]["correct"] and not F[t]["score"]["correct"] for t in common)
        neither = sum(not F[t]["score"]["correct"] and not H[t]["score"]["correct"] for t in common)
        check("640: complementary errors", f"{only_f} are solved only by the adapter, {only_h} only by the harness, and "
                                           f"{neither} by\nneither")
        check("640: second stage", f"The verifier rejects {rejected} adapter kernels "
                                   f"({100 * rejected / n:.1f}\\%); the harness fixes {sum(x['score']['correct'] for x in S.values())} of them")
        sim_k = sum(F[t]["score"]["correct"] or H[t]["score"]["correct"] for t in common)
        sim_c = sum(2 * 7.6 * (F[t]["input_tokens"] + F[t]["output_tokens"]) / 1000 + (0 if F[t]["score"]["correct"] else
                    2 * 3.0 * (H[t]["input_tokens"] + H[t]["output_tokens"]) / 1000) for t in common) / len(common)
        check("640: simulated cascade", f"All 640: cascade, simulated & {100 * sim_k / len(common):.1f}\\% & {sim_c:.1f} &")
for m, label, tex_label in [("qwen7_lora", "base640", "Qwen 7B + LoRA, 1 attempt (640)"),
                            (L4, "ref", "Llama 4 Scout, 1 attempt + reference"),
                            (L4, "full_pyparse", "Llama 4 Scout, full harness")]:
    d = load(m, label)
    k, n = correct(d)
    tf = tflop(m, d)
    acc = f"{100 * k / n:.1f}" if n == 640 else f"{100 * k / n:.0f}"
    per_solved = f"{tf / (k / n):.0f}" if tf / (k / n) >= 100 else f"{tf / (k / n):.1f}"
    check(f"cost: {tex_label}", f"{tex_label} & {'7.6B / 7.6B' if m == 'qwen7_lora' else '17B / 109B'} & {acc}\\% & "
                                f"{tf:.1f} & {per_solved} & {tf / 5.23:.1f}$\\times$")

# ---------------------------------------------------------------- A3: forcing the verifier call on Qwen 7B
req = {m: (load(m, "full"), load(m, "full_require")) for m in ["qwen7", "qwen7_lora"]}
verified = sum(any(e["type"] == "tool" and e["name"] == "verificar_kernel" for e in x["events"])
               for x in req["qwen7"][1].values())
check("A3: verifies", f"verifies in {verified} of {len(req['qwen7'][1])} tasks")
texts = {"qwen7": "from {a}\\% to {b}\\% for the base model ($+{g}/-{p}$, $p={pv}$)",
         "qwen7_lora": "from {a}\\% to {b}\\% for the adapter ($+{g}/-{p}$, $p={pv}$)"}
ratios = []
for m, (before, after) in req.items():
    g, p, pv = mcnemar(after, before)
    check(f"A3: {m}", texts[m].format(a=pct(*correct(before)), b=pct(*correct(after)), g=g, p=p,
                                      pv="1" if pv == 1 else f"{pv:.2f}"))
    ratios.append(tflop(m, after) / tflop(m, before))
check("A3: compute", f"{ratios[0]:.1f}$\\times$ and {ratios[1]:.1f}$\\times$ the compute")

# ---------------------------------------------------------------- Cascade with the weak (runs-only) gate, 640 tasks
F, S = load("qwen7_lora", "base640"), load(C, "real_cascade640")
weak = [t for t in F if F[t]["score"]["status"] != "ok"]
slipped = sum(F[t]["score"]["status"] == "ok" and not F[t]["score"]["correct"] for t in F)
acc = (sum(x["score"]["correct"] for x in F.values()) + sum(S[t]["score"]["correct"] for t in weak)) / len(F)
cost = (sum(2 * 7.6 * (x["input_tokens"] + x["output_tokens"]) for x in F.values()) +
        sum(2 * 3.0 * (S[t]["input_tokens"] + S[t]["output_tokens"]) for t in weak)) / len(F) / 1000
check("weak-gate cascade", f"escalates {len(weak)} tasks,\nlets {slipped} wrong kernels through, and reaches "
                           f"{100 * acc:.1f}\\% at {cost:.1f} TFLOP")


# ---------------------------------------------------------------- Real cascade: repairing the draft vs from scratch
F, R, H = load("qwen7_lora", "base640"), load(C, "real_cascade640"), load(C, "full640")
esc = [t for t in F if not F[t]["score"]["correct"]]
def _mean(D, key):
    return sum(D[t][key] for t in esc) / len(esc)
tok_r = _mean(R, "input_tokens") + _mean(R, "output_tokens")
tok_h = _mean(H, "input_tokens") + _mean(H, "output_tokens")
check("repair vs scratch", f"on the {len(esc)} escalated tasks, fixing the\nrejected kernel took {_mean(R, 'turns'):.1f} "
      f"turns and {tok_r / 1000:.1f}k tokens on average, against {_mean(H, 'turns'):.1f} turns and {tok_h / 1000:.1f}k "
      f"tokens from scratch (about {2 * 3.0 * tok_r / 1000:.0f}\nagainst {2 * 3.0 * tok_h / 1000:.0f} TFLOP per "
      f"escalated task), and solved one task fewer ({sum(R[t]['score']['correct'] for t in esc)} against "
      f"{sum(H[t]['score']['correct'] for t in esc)})")

# ---------------------------------------------------------------- Qwen 7B adapter: this study vs the previous one
import json as _json
_prev = Path(os.environ.get("Q2C_RESULTS", Path.home() / "Development/Github/qiskit-to-cudaq/results")) / "qwen7_lora_traducao.json"
if _prev.exists():
    a1 = {t["id"]: t["amostras"][0] for t in _json.load(open(_prev))["por_tarefa"]}
    a2 = {k.split("/")[-1]: v for k, v in F.items()}
    gained = [t for t in a1 if a2[t]["score"]["correct"] and not a1[t]["equivalente"]]
    lost = [t for t in a1 if not a2[t]["score"]["correct"] and a1[t]["equivalente"]]
    syn = sum(a1[t]["status"] == "erro_sintaxe" for t in gained)
    longest = max(a2[t]["output_tokens"] for t in gained)
    over = sum(v["output_tokens"] > 1024 for v in a2.values())
    check("Qwen re-measure", f"The difference is {len(gained)} tasks gained and {len(lost)} lost")
    check("Qwen re-measure syntax", f"{syn} of the gained tasks had failed with a syntax error before")
    check("Qwen re-measure tokens", f"(under {100 * (longest // 100 + 1)} tokens; {over} of the 640 answers exceed 1024)")

print(f"\n{sum(results)}/{len(results)} checked; mismatches: {len(results) - sum(results)}")
