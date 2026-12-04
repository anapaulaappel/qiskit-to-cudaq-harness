# quantum-agent-harness

An agent harness written from scratch to measure what each part of a harness contributes, applied to porting
quantum programs from Qiskit to CUDA-Q with an exact, execution-based verifier. The main question is **harness or
fine-tuning?** Compare a mid-size model wrapped in a harness with a small model fine-tuned for the task: which is
more accurate, and which costs less compute?

Paper: *Harness or Fine-Tuning? Execution-Verified Agents for Qiskit-to-CUDA-Q Porting*,
[arXiv:2612.04403](https://arxiv.org/abs/2612.04403).
It builds on [qiskit-to-cudaq](https://github.com/anapaulaappel/qiskit-to-cudaq)
([arXiv:2611.29793](https://arxiv.org/abs/2611.29793)), which provides the tasks, the verifier protocol and the
fine-tuned LoRA adapters used for comparison.

## What is in the harness

| Component | Where | What it does |
|---|---|---|
| Loop | `harness/loop.py` | sends the conversation and tools to the model; runs tool calls; stops on a final answer |
| Model client | `harness/model.py` | OpenAI-compatible chat API (vLLM, Ollama, model-as-a-service); native tool calls or tools described in the prompt |
| Sandbox | `harness/executor.py` | runs untrusted code in a subprocess with time and memory limits (memory is sampled, because macOS ignores `RLIMIT_AS`) |
| Execute tool | `domains/porting/tools.py` | runs a Python program and returns stdout, stderr and the exit code |
| Verify tool | `domains/porting/tools.py` | compares the kernel's state with the Qiskit circuit's (levels `binary`, `fidelity`, or the weak `compile`) |
| API reference | `domains/porting/prompts_pt.py` | a short, tested summary of CUDA-Q kernel syntax added to the system prompt |
| Stopping rules | `harness/loop.py` | forced final answer at the turn limit, nudge after an empty turn, warning on repeated calls |
| Output cleaning | `harness/tools.py` | strips ANSI codes and temporary paths, keeps the end of tracebacks |
| Final-answer check | `harness/loop.py` | the harness verifies the final answer itself and sends failures back |

Every component is a switch, so the ablations turn them on and off one at a time (see `run.py --help`).

## The model reads Portuguese

All the text the model reads is in Portuguese. That covers the task statements (inherited from the qiskit-to-cudaq
dataset, whose fine-tuning data is also in Portuguese), the system prompt, the API reference, the tool names and
descriptions (`executar_python`, `verificar_kernel`), and the messages the harness and tools send back. These
strings are the experimental protocol behind the paper's numbers, so they are kept verbatim:

- `harness/prompts_pt.py` and `domains/porting/prompts_pt.py` hold every model-facing string, with English glosses
  in the comments;
- `tests/test_protocol_text.py` pins their digests.

Everything else (code, comments, CLI, traces, docs) is in English.

To measure whether the language matters, `HARNESS_PROMPT_LANG=en` swaps in an English version of the same text
(`prompts_en.py`), including the task statements. `experiments/run_prompt_language.sh` runs that comparison.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # cudaq 0.16, qiskit 2.6, numpy, psutil, pytest
git clone https://github.com/anapaulaappel/qiskit-to-cudaq ../qiskit-to-cudaq   # task data (or set QISKIT_TO_CUDAQ_DATA)
.venv/bin/python -m pytest -q tests
```

For the shortcut check, an optional second environment `.venv-no-qiskit/` has CUDA-Q but no Qiskit (see
`HARNESS_EXECUTOR_NO_QISKIT`).

## Running

```bash
export HARNESS_BASE_URL=http://localhost:8000/v1 HARNESS_MODEL=<model id>   # any OpenAI-compatible endpoint
export HARNESS_KEY_VAR=MY_API_KEY        # name of the variable holding the key, if the endpoint needs one
.venv/bin/python run.py --split teste_tamanho --sample 20 --full --label full
```

- `--split` selects one of the dataset splits: `teste_tamanho` (larger circuits), `teste_estrutura` (an unseen
  family), `teste_estilo` (Qiskit idioms), `teste_converter_hard` (parametric functions) or `teste_qedc` (real QED-C
  kernels). The split names come from the dataset.
- `--sample 20` draws a fixed, family-balanced sample of 20 tasks per split, which gives the 60 tasks of the
  ablations.
- `--full` turns on verification, the stopping rules, output cleaning and the API reference.
- Each task writes a complete trace (every turn, tool call, token count and the full conversation) to
  `traces/<date>-<model>-<label>/<task>.json`.
- Other variables:
  - `HARNESS_MAX_TOKENS` (default 8192; reasoning models need room);
  - `HARNESS_TOOLS_IN_PROMPT=1` for servers without native tool calls;
  - `HARNESS_EXTRA_JSON` for extra request fields.

The scripts in `experiments/run_*.sh` are the exact commands behind each experiment in the paper. Scripts for the
model-as-a-service endpoint read `MAAS_BASE_URL`, `MAAS_API_KEY` (the key) and `MAAS_MODEL_PREFIX` (prepended to
model names such as `nemotron-cascade-2-30b`); scripts for self-hosted vLLM servers expect them on `localhost`
ports 18000 (Nemotron 3 Nano 4B and its LoRA adapter) and 18002 (Qwen2.5-Coder 7B and its LoRA adapter).

## Reproducing the paper's tables

```bash
.venv/bin/python experiments/summarize.py traces/2026*-nemotron-cascade-2-30b-* --ref full   # accuracy, CI, McNemar
.venv/bin/python experiments/cost.py --csv results/cost.csv            # accuracy vs compute (2 x active params x tokens)
.venv/bin/python experiments/analysis_ft_vs_harness.py --640           # LoRA vs harness, cascade, turn budget, break-even
python3 experiments/fig_cost.py                                         # accuracy-vs-compute figure (needs matplotlib)
.venv/bin/python experiments/check_paper.py path/to/main.tex           # recomputes every number in the paper
```

`experiments/traces.py` loads traces under one English schema. Runs recorded before 27 Nov 2026 were written by an
earlier, Portuguese-language version of this code, with Portuguese keys (`nota`, `parou_por`...) and run labels
(`tudo`, `colaso`...). The loader translates them on read and maps the English labels (`full`, `ref`...) to the old
folder names, so all analysis code works on both. The traces themselves are not part of this repository.

## Layout

```
harness/            loop, model client, tools, sandbox, model-facing text (prompts_pt.py / prompts_en.py)
domains/porting/    tasks, tools, model-facing text and verifier for Qiskit -> CUDA-Q
experiments/        run scripts (run_*.sh), analyses, the cost figure and the paper checker
results/            cost table and figure
tests/              plumbing tests with a fake model, protocol-text pins
run.py              command-line entry point
```

## Citation

```bibtex
@misc{appel2026harness,
  title         = {Harness or Fine-Tuning? Execution-Verified Agents for {Qiskit}-to-{CUDA-Q} Porting},
  author        = {Appel, Ana Paula},
  year          = {2026},
  eprint        = {2612.04403},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.04403}
}
```

## License

Apache License 2.0.
