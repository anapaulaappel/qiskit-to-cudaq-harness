"""English version of `domains/porting/prompts_pt.py`, for the prompt-language experiment (HARNESS_PROMPT_LANG=en).
Same constants and placeholders; a test checks that both modules define the same names."""

RUN_PYTHON_NAME = "run_python"
VERIFY_NAME = "verify_kernel"
CODE_ARG = "code"
RUN_FUNCTION_NAME = "_run"
VERIFY_FUNCTION_NAME = "verify_tool.<locals>._verify"

# Header of every task statement in the three main splits (the Qiskit code that follows is unchanged).
TASK_HEADER = ("Translate this Qiskit circuit into an equivalent CUDA-Q kernel. Write a kernel named `kernel`, with no "
               "arguments, that prepares the same state, with no measurement.\n\n")

SYSTEM = (
    "You translate Qiskit circuits into CUDA-Q kernels. You can use the available tools to test your code before "
    "answering. When you are done, answer with the final kernel in a single ```python block, containing the imports "
    "and the definition of a kernel named `kernel`, with no arguments and no measurement."
)

API_REFERENCE = """

CUDA-Q kernel syntax in Python (tested on CUDA-Q 0.16):

```python
import cudaq

@cudaq.kernel
def kernel():
    q = cudaq.qvector(3)        # 3 qubits in |0>
    h(q[0])                     # inside the kernel, gates are free functions (not cudaq.h or q.h())
    x(q[1]); y(q[2]); z(q[0]); s(q[0]); t(q[0])
    s.adj(q[0]); t.adj(q[0])    # Qiskit sdg and tdg
    rx(0.5, q[0]); ry(0.5, q[1]); rz(0.5, q[2]); r1(0.5, q[0])   # rotations: the angle comes first
    x.ctrl(q[0], q[1])          # cx(0, 1): control, target
    z.ctrl(q[0], q[1])          # cz
    r1.ctrl(0.5, q[0], q[1])    # cp(0.5, 0, 1)
    ry.ctrl(0.5, q[0], q[1])    # cry
    x.ctrl(q[0], q[1], q[2])    # ccx / mcx: controls first, target last
    swap(q[0], q[1])
```

`cudaq.get_state(kernel)` returns the state vector, in the same amplitude order as Qiskit.
"""

PARAM_REFERENCE = """
Kernels with parameters (tested on CUDA-Q 0.16): annotate the types; loops and conditionals work inside the kernel.

```python
@cudaq.kernel
def kernel(n: int, theta: float, angles: list[float], active: bool):
    q = cudaq.qvector(n)
    for i in range(n - 1):
        x.ctrl(q[i], q[i + 1])
    ry(theta, q[0])
    for i in range(len(angles)):
        rz(angles[i], q[i % n])
    if active:
        x(q[n - 1])
```

`cudaq.get_state(kernel, 3, 0.4, [0.1, 0.2], True)` runs the kernel with these arguments.
"""

RUN_PYTHON_DESCRIPTION = ("Runs a complete Python program and returns stdout, stderr and the exit code. "
                          "{environment}"
                          "Use it to test whether a CUDA-Q kernel compiles and runs, for example by calling "
                          "cudaq.get_state(kernel) and printing the result.")
ENV_WITH_QISKIT = "The environment has cudaq 0.16 and qiskit 2.6 installed. "
ENV_NO_QISKIT = "The environment has cudaq 0.16 installed (qiskit is not available). "
RUN_PYTHON_ARG = "complete Python program"
RUN_KILLED_MEMORY = "The process was stopped: it exceeded the memory limit (3 GB)."
RUN_KILLED_TIMEOUT = "The process was stopped: it ran longer than 60 seconds."
RUN_STATUS = "status: {status} (exit code {exit_code})"
EXECUTOR_STATUS = {"ok": "ok", "error": "error", "timeout": "timeout", "memory": "memory"}

VERIFY_DESCRIPTION = "Checks whether a CUDA-Q kernel prepares the same state as the task's Qiskit circuit. "
VERIFY_DESCRIPTION_COMPILE = ("Checks whether a CUDA-Q kernel compiles and runs (does not compare the state with the "
                              "Qiskit circuit). ")
VERIFY_DESCRIPTION_TAIL = ("Pass the complete code (imports and the definition of `kernel`, with no arguments and no "
                           "measurement).")
VERIFY_ARG = "CUDA-Q kernel code"
VERIFY_PASSED = "PASSED: the state prepared by the kernel equals the Qiskit circuit's state."
VERIFY_FAILED = "DID NOT PASS."
VERIFY_WRONG_STATE_FIDELITY = "The kernel runs, but the state is different: fidelity {fidelity:.4f} (needs >= 0.999)."
VERIFY_WRONG_STATE = "The kernel runs, but the state is different from the Qiskit circuit's."
VERIFY_STATUS = "Status: {status}."
VERIFY_ERROR = "Error: {error}"
COMPILE_OK = "The kernel compiles and runs. (This check does not compare the state with the Qiskit circuit.)"
COMPILE_FAILED = "The kernel does not run. Status: {status}."
COMPILE_ERROR = "\nError: {error}"
VERIFIER_STATUS = {k: k for k in ("ok", "syntax_error", "compile_error", "runtime_error", "no_kernel",
                                  "needs_arguments", "wrong_signature", "process_failure", "memory", "timeout")}

CASCADE_REQUEST = ("{prompt}\n\nA previous attempt produced this kernel, which failed verification:\n\n"
                   "```python\n{code}\n```\n\nVerification result:\n{result}\n\nFix the kernel.")
