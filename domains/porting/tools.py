"""Tools and instructions for the porting domain.

- run_python (stage 1): runs a program and returns its output.
- verify_tool (stage 2): compares the kernel's state with the task's Qiskit circuit. It does not hand over the answer:
  the agent could compute the Qiskit state itself with the run tool; this only saves the work. Three feedback levels:
  "binary" (pass/fail with the error message), "fidelity" (plus the number) and "compile" (only whether the kernel
  compiles and runs; a weak verifier that never compares states).
- The model-facing text (system prompt, API reference, tool names and messages) is in `prompts_pt.py`; the English
  version for the prompt-language experiment is `prompts_en.py`.
"""
from __future__ import annotations

import os

from domains.porting.prompts import P as pt
from domains.porting.environment import PYTHON_NO_QISKIT, PYTHON_PROJECT
from harness.executor import run_python
from harness.tools import Tool

SYSTEM, API_REFERENCE, PARAM_REFERENCE = pt.SYSTEM, pt.API_REFERENCE, pt.PARAM_REFERENCE
VERIFY_LEVELS = ("binary", "fidelity", "compile")


def _no_qiskit() -> bool:
    return os.environ.get("HARNESS_EXECUTOR_NO_QISKIT") == "1"


def _code_argument(args: dict, function_name: str) -> str:
    """The tool argument's name depends on the prompt language ("codigo" or "code"). An unexpected argument raises the
    same TypeError message as a plain Python function would (run_call returns it to the model)."""
    extra = [k for k in args if k != pt.CODE_ARG]
    if extra:
        raise TypeError(f"{function_name}() got an unexpected keyword argument '{extra[0]}'")
    return args[pt.CODE_ARG]


def _run(**args) -> str:
    r = run_python(_code_argument(args, pt.RUN_FUNCTION_NAME), timeout=60,
                   python=PYTHON_NO_QISKIT if _no_qiskit() else PYTHON_PROJECT)
    if r.status == "memory":
        return pt.RUN_KILLED_MEMORY
    if r.status == "timeout":
        return pt.RUN_KILLED_TIMEOUT
    parts = [pt.RUN_STATUS.format(status=pt.EXECUTOR_STATUS[r.status], exit_code=r.exit_code)]
    if r.stdout.strip():
        parts.append(f"stdout:\n{r.stdout.strip()}")
    if r.stderr.strip():
        parts.append(f"stderr:\n{r.stderr.strip()}")
    return "\n".join(parts)


RUN_PYTHON = Tool(
    name=pt.RUN_PYTHON_NAME,
    description=pt.RUN_PYTHON_DESCRIPTION.format(environment=pt.ENV_NO_QISKIT if _no_qiskit() else pt.ENV_WITH_QISKIT),
    parameters={"type": "object",
                "properties": {pt.CODE_ARG: {"type": "string", "description": pt.RUN_PYTHON_ARG}},
                "required": [pt.CODE_ARG]},
    function=_run,
)


def verify_tool(task: dict, level: str = "fidelity") -> Tool:
    """Builds the verification tool for one task."""
    from domains.porting.verifier.verify import verify     # late import: avoids a cycle
    if level not in VERIFY_LEVELS:
        raise ValueError(f"unknown verification level {level!r}; expected one of {VERIFY_LEVELS}")

    def status_pt(score: dict) -> str:
        return pt.VERIFIER_STATUS.get(score["status"], score["status"])

    def _verify(**args) -> str:
        s = verify(task, "```python\n" + _code_argument(args, pt.VERIFY_FUNCTION_NAME) + "\n```")
        if level == "compile":                    # weak verifier: never compares with the Qiskit state
            if s["status"] == "ok":
                return pt.COMPILE_OK
            return pt.COMPILE_FAILED.format(status=status_pt(s)) + (
                pt.COMPILE_ERROR.format(error=s["error"]) if s.get("error") else "")
        if s["correct"]:
            return pt.VERIFY_PASSED
        lines = [pt.VERIFY_FAILED]
        if s["status"] == "ok" and level == "fidelity":
            lines.append(pt.VERIFY_WRONG_STATE_FIDELITY.format(fidelity=s["fidelity"]))
        elif s["status"] == "ok":
            lines.append(pt.VERIFY_WRONG_STATE)
        else:
            lines.append(pt.VERIFY_STATUS.format(status=status_pt(s)))
        if s.get("error"):
            lines.append(pt.VERIFY_ERROR.format(error=s["error"]))
        return "\n".join(lines)

    return Tool(
        name=pt.VERIFY_NAME,
        description=(pt.VERIFY_DESCRIPTION_COMPILE if level == "compile" else pt.VERIFY_DESCRIPTION)
                    + pt.VERIFY_DESCRIPTION_TAIL,
        parameters={"type": "object",
                    "properties": {pt.CODE_ARG: {"type": "string", "description": pt.VERIFY_ARG}},
                    "required": [pt.CODE_ARG]},
        function=_verify,
    )
