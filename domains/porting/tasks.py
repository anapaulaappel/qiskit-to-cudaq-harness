"""Qiskit -> CUDA-Q porting tasks, read from the qiskit-to-cudaq dataset.

The files live in $QISKIT_TO_CUDAQ_DATA (default: ../qiskit-to-cudaq/data, next to this repository). Split names and
task fields come from that dataset and keep its (Portuguese) names: id, familia (circuit family), n (qubits), qiskit
(source code), cudaq (reference kernel, never shown to the agent) and prompt (the task statement used in the paper,
in Portuguese).
"""
from __future__ import annotations

import json
import os
import random
from collections import defaultdict
from pathlib import Path

from domains.porting import prompts_pt
from domains.porting.prompts import LANGUAGE, P

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("QISKIT_TO_CUDAQ_DATA", ROOT.parent / "qiskit-to-cudaq" / "data"))
SPLITS = ("teste_tamanho", "teste_estrutura", "teste_estilo")   # larger circuits, unseen family, Qiskit idioms
HARD_SPLITS = ("teste_converter_hard", "teste_qedc")            # parametric functions; real QED-C code


def load(split: str, limit: int | None = None, ids: list[str] | None = None) -> list[dict]:
    path = DATA / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist (set QISKIT_TO_CUDAQ_DATA)")
    tasks = [json.loads(l) for l in open(path, encoding="utf8") if l.strip()]
    # The hard splits keep their task statements in tarefas_<name>.jsonl.
    statements = DATA / f"tarefas_{split.removeprefix('teste_')}.jsonl"
    if statements.exists() and any("prompt" not in t for t in tasks):
        prompts = {json.loads(l)["id"]: json.loads(l)["prompt"] for l in open(statements, encoding="utf8") if l.strip()}
        for t in tasks:
            t.setdefault("prompt", prompts[t["id"]])
    if ids:
        tasks = [t for t in tasks if t["id"] in set(ids)]
    tasks = tasks[:limit] if limit else tasks
    return [_in_language(t) for t in tasks]


def _in_language(task: dict) -> dict:
    """With HARNESS_PROMPT_LANG=en, replaces the Portuguese header of the statement (the code is unchanged)."""
    if LANGUAGE == "pt":
        return task
    if not task["prompt"].startswith(prompts_pt.TASK_HEADER):
        raise NotImplementedError(f"task {task['id']}: no English statement for this split")
    return {**task, "prompt": P.TASK_HEADER + task["prompt"][len(prompts_pt.TASK_HEADER):]}


def fewshot_examples(n: int = 4) -> list[dict]:
    """The same examples as the previous paper's 4-shot prompt (eval/gerar_vllm.py, set 0): the first training pair of
    each family, in the order random (3 qubits), GHZ (3), QFT (2), Grover (3), W (3)."""
    order = [("aleatorio", 3), ("ghz", 3), ("qft", 2), ("grover", 3), ("w", 3)]
    pairs = [json.loads(l) for l in open(DATA / "sft_treino.jsonl", encoding="utf8") if l.strip()]
    msgs = []
    for family, nq in order[:n]:
        p = next(x for x in pairs if x["familia"] == family and x["n"] == nq and not x["id"].startswith("inv_"))
        msgs += [{**p["prompt"][0], "content": _in_language({"id": p["id"], "prompt": p["prompt"][0]["content"]})["prompt"]},
                 p["completion"][0]]
    return msgs


def sample(split: str, n: int, seed: int = 0) -> list[dict]:
    """Draws n tasks with a fixed seed, balancing circuit families (one of each family in turn).
    The same n and seed always give the same tasks, in every configuration."""
    rng = random.Random(f"{split}-{seed}")
    by_family = defaultdict(list)
    for t in load(split):
        by_family[t["familia"]].append(t)
    for tasks in by_family.values():
        rng.shuffle(tasks)
    families = sorted(by_family)
    chosen, i = [], 0
    while len(chosen) < n and any(by_family.values()):
        family = families[i % len(families)]
        if by_family[family]:
            chosen.append(by_family[family].pop())
        i += 1
    return chosen
