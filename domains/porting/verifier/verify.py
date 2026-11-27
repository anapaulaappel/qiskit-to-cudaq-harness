"""Final score of a porting answer, with the same protocol as the qiskit-to-cudaq paper (arXiv:2611.29793).

1. Extract the code: the first fenced block that mentions cudaq; otherwise the first block; otherwise the whole text.
2. Sanitize it (keep only definitions; remove mz).
3. Run _worker.py in an isolated subprocess, with memory and time limits, and read the state vector.
4. Compare with the state of the Qiskit circuit: correct if the fidelity is >= 0.999.

_worker.py, sanitize.py and equivalence.py are translated copies of the qiskit-to-cudaq verifier, with the same logic.
The agent never sees this verifier at stage 1: it only produces the final score.
"""
from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from equivalence import fidelity             # noqa: E402
from sanitize import sanitize                # noqa: E402

from domains.porting.environment import PYTHON_PROJECT  # noqa: E402
from harness.executor import run             # noqa: E402
from harness.prompts import P                # noqa: E402

THRESHOLD = 0.999
BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def extract_code(text: str) -> str:
    blocks = BLOCK.findall(text or "")
    return next((b for b in blocks if "cudaq" in b), blocks[0] if blocks else (text or ""))


def reference_state(task: dict) -> np.ndarray:
    from qiskit.quantum_info import Statevector
    # In the style split the statement rewrites the code (including the circuit's variable name); the reference comes
    # from the canonical circuit, which the generator already checked gives the same state. Same as the paper.
    ns: dict = {}
    exec(task.get("qiskit_canonico", task["qiskit"]), ns)   # dataset code, not model code
    return Statevector(ns["qc"]).data


def _run_worker(worker: str, source: str, out_name: str, extra: list[str], timeout: int):
    """Runs a worker on the sanitized source. Returns (status dict or None, output path, temp dir handle)."""
    tmp = tempfile.TemporaryDirectory()
    path, out = Path(tmp.name) / P.CANDIDATE_FILE, Path(tmp.name) / out_name
    path.write_text(source, encoding="utf8")
    r = run([PYTHON_PROJECT, "-I", "-W", "ignore", str(HERE / worker), str(path), str(out), *extra], tmp.name,
            timeout=timeout)
    if r.status in ("memory", "timeout"):
        return {"status": r.status, "correct": False, "fidelity": None}, out, tmp
    try:
        res = json.loads(r.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        return {"status": "process_failure", "correct": False, "fidelity": None, "error": r.stderr[-200:]}, out, tmp
    if res.get("status") != "ok":
        return {"status": res.get("status"), "correct": False, "fidelity": None, "error": res.get("error")}, out, tmp
    return None, out, tmp


def _verify_with_arguments(task: dict, source: str) -> dict:
    """Parametric functions (teste_converter_hard): the kernel takes arguments and is compared with the Qiskit function
    at each argument set of the task; correct only if all pass. Like eval/avalia_args.py in the paper."""
    from qiskit.quantum_info import Statevector
    failed, out, tmp = _run_worker("_worker_args.py", source, "estados.npz", [json.dumps(task["args"])], 120)
    with tmp:
        if failed:
            return failed
        z = np.load(out)
        states = [z[f"arr_{i}"] for i in range(len(task["args"]))]
    ns: dict = {}
    exec(task["qiskit"], ns)                 # dataset code, not model code
    fs = [fidelity(s, Statevector(ns[task["funcao"]](*a)).data) for s, a in zip(states, task["args"])]
    return {"status": "ok", "correct": min(fs) >= THRESHOLD, "fidelity": round(float(min(fs)), 6),
            "fidelities": [round(float(f), 6) for f in fs]}


def verify(task: dict, answer: str) -> dict:
    code = extract_code(answer)
    try:
        source = sanitize(code)
    except (SyntaxError, ValueError) as e:
        return {"status": "syntax_error", "correct": False, "fidelity": None, "error": str(e)[:200]}
    if "args" in task:
        return _verify_with_arguments(task, source)
    failed, out, tmp = _run_worker("_worker.py", source, "estado.npy", [], 60)
    with tmp:
        if failed:
            return failed
        psi = np.load(out)
    f = fidelity(psi, reference_state(task))
    return {"status": "ok", "correct": f >= THRESHOLD, "fidelity": round(float(f), 6)}
