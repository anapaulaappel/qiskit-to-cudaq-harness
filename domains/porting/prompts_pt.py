"""Every piece of text the porting domain sends to the model.

In Portuguese on purpose, like `harness/prompts_pt.py`: the system prompt, the API reference, the tool names, tool
descriptions and tool feedback are part of the measured protocol (the task statements, also in Portuguese, come from
the qiskit-to-cudaq dataset). They are byte-for-byte identical to the runs reported in the paper. English glosses are
in the comments.
"""

# Tool names and the argument name are protocol too: the model sees and writes them.
RUN_PYTHON_NAME = "executar_python"       # "run_python"
VERIFY_NAME = "verificar_kernel"          # "verify_kernel"
CODE_ARG = "codigo"                       # "code"
# Python names of the tool functions in the measured code: an unexpected argument produced a TypeError whose message
# (returned to the model) contains them. Never happened in the measured runs; kept so the behavior is identical.
RUN_FUNCTION_NAME = "_executar"
VERIFY_FUNCTION_NAME = "ferramenta_verificar.<locals>._verificar"

# Header of every task statement in the three main splits, as stored in the dataset ("Translate this Qiskit
# circuit into an equivalent CUDA-Q kernel. Write a kernel named `kernel`, with no arguments, that prepares the same
# state, with no measurement.").
TASK_HEADER = ("Traduza este circuito Qiskit para um kernel CUDA-Q equivalente. Escreva um kernel chamado `kernel`, sem "
               "argumentos, que prepare o mesmo estado, sem medição.\n\n")

# System prompt: "You translate Qiskit circuits into CUDA-Q kernels. You may use the available tools to test your code
# before answering. When done, answer with the final kernel in a single ```python block, with the imports and the
# definition of a kernel named `kernel`, with no arguments and no measurement."
SYSTEM = (
    "Você traduz circuitos Qiskit para kernels CUDA-Q. Você pode usar as ferramentas disponíveis para testar seu "
    "código antes de responder. Quando terminar, responda com o kernel final num único bloco ```python, contendo "
    "os imports e a definição de um kernel chamado `kernel`, sem argumentos e sem medição."
)

# API reference ("cola"): CUDA-Q kernel syntax, every line tested on CUDA-Q 0.16. Appended to the system prompt.
API_REFERENCE = """

Sintaxe de kernels CUDA-Q em Python (testada no CUDA-Q 0.16):

```python
import cudaq

@cudaq.kernel
def kernel():
    q = cudaq.qvector(3)        # 3 qubits em |0>
    h(q[0])                     # dentro do kernel as portas são funções soltas (não cudaq.h nem q.h())
    x(q[1]); y(q[2]); z(q[0]); s(q[0]); t(q[0])
    s.adj(q[0]); t.adj(q[0])    # sdg e tdg do Qiskit
    rx(0.5, q[0]); ry(0.5, q[1]); rz(0.5, q[2]); r1(0.5, q[0])   # rotações: o ângulo vem primeiro
    x.ctrl(q[0], q[1])          # cx(0, 1): controle, alvo
    z.ctrl(q[0], q[1])          # cz
    r1.ctrl(0.5, q[0], q[1])    # cp(0.5, 0, 1)
    ry.ctrl(0.5, q[0], q[1])    # cry
    x.ctrl(q[0], q[1], q[2])    # ccx / mcx: controles primeiro, alvo por último
    swap(q[0], q[1])
```

`cudaq.get_state(kernel)` devolve o vetor de estado, na mesma ordem de amplitudes do Qiskit.
"""

# Extra reference section for the parametric tasks (kernels with typed arguments).
PARAM_REFERENCE = """
Kernels com parâmetros (testado no CUDA-Q 0.16): anote os tipos; laços e condicionais funcionam dentro do kernel.

```python
@cudaq.kernel
def kernel(n: int, theta: float, angulos: list[float], ativo: bool):
    q = cudaq.qvector(n)
    for i in range(n - 1):
        x.ctrl(q[i], q[i + 1])
    ry(theta, q[0])
    for i in range(len(angulos)):
        rz(angulos[i], q[i % n])
    if ativo:
        x(q[n - 1])
```

`cudaq.get_state(kernel, 3, 0.4, [0.1, 0.2], True)` executa o kernel com esses argumentos.
"""

# --- run_python tool -------------------------------------------------------------------------------------------------
# "Runs a complete Python program and returns stdout, stderr and the exit code. The environment has cudaq 0.16
# [and qiskit 2.6] installed. Use it to test whether a CUDA-Q kernel compiles and runs, e.g. by calling
# cudaq.get_state(kernel) and printing the result."
RUN_PYTHON_DESCRIPTION = ("Executa um programa Python completo e devolve stdout, stderr e o código de saída. "
                          "{environment}"
                          "Use para testar se um kernel CUDA-Q compila e roda, por exemplo chamando "
                          "cudaq.get_state(kernel) e imprimindo o resultado.")
ENV_WITH_QISKIT = "O ambiente tem cudaq 0.16 e qiskit 2.6 instalados. "
ENV_NO_QISKIT = "O ambiente tem cudaq 0.16 instalado (qiskit não está disponível). "
RUN_PYTHON_ARG = "programa Python completo"                                   # "complete Python program"
RUN_KILLED_MEMORY = "O processo foi interrompido: passou do limite de memória (3 GB)."
RUN_KILLED_TIMEOUT = "O processo foi interrompido: passou de 60 segundos."
RUN_STATUS = "status: {status} (código de saída {exit_code})"                 # "(exit code N)"
# The executor's status values as the model saw them in the measured runs.
EXECUTOR_STATUS = {"ok": "ok", "error": "erro", "timeout": "timeout", "memory": "memoria"}

# --- verificar_kernel tool -------------------------------------------------------------------------------------------
# "Checks whether a CUDA-Q kernel prepares the same state as the task's Qiskit circuit." / weak level: "Checks whether
# a CUDA-Q kernel compiles and runs (does not compare the state with the Qiskit circuit)." Then: "Pass the full code
# (imports and the definition of `kernel`, with no arguments and no measurement)."
VERIFY_DESCRIPTION = "Verifica se um kernel CUDA-Q prepara o mesmo estado que o circuito Qiskit da tarefa. "
VERIFY_DESCRIPTION_COMPILE = ("Verifica se um kernel CUDA-Q compila e roda (não compara o estado com o circuito "
                              "Qiskit). ")
VERIFY_DESCRIPTION_TAIL = ("Passe o código completo (imports e a definição de `kernel`, sem argumentos e sem "
                           "medição).")
VERIFY_ARG = "código do kernel CUDA-Q"                                        # "CUDA-Q kernel code"
VERIFY_PASSED = "PASSOU: o estado preparado pelo kernel é igual ao do circuito Qiskit."   # "PASSED: same state"
VERIFY_FAILED = "NÃO PASSOU."                                                 # "DID NOT PASS."
VERIFY_WRONG_STATE_FIDELITY = ("O kernel roda, mas o estado é diferente: fidelidade {fidelity:.4f} "
                               "(precisa ≥ 0,999).")                          # "runs, but the state differs"
VERIFY_WRONG_STATE = "O kernel roda, mas o estado é diferente do circuito Qiskit."
VERIFY_STATUS = "Status: {status}."
VERIFY_ERROR = "Erro: {error}"
COMPILE_OK = "O kernel compila e roda. (Esta verificação não compara o estado com o circuito Qiskit.)"
COMPILE_FAILED = "O kernel não roda. Status: {status}."                       # "The kernel does not run."
COMPILE_ERROR = "\nErro: {error}"
# The verifier's status values as the model saw them in the measured runs.
VERIFIER_STATUS = {"ok": "ok", "syntax_error": "erro_sintaxe", "compile_error": "erro_compilacao",
                   "runtime_error": "erro_execucao", "no_kernel": "sem_kernel", "needs_arguments": "exige_argumentos",
                   "wrong_signature": "assinatura_errada", "process_failure": "falha_processo",
                   "memory": "memoria", "timeout": "timeout"}

# --- real cascade (second stage) -------------------------------------------------------------------------------------
# "A previous attempt produced this kernel, which failed verification: ... Verification result: ... Fix the kernel."
CASCADE_REQUEST = ("{prompt}\n\nUma tentativa anterior produziu este kernel, que foi reprovado na verificação:\n\n"
                   "```python\n{code}\n```\n\nResultado da verificação:\n{result}\n\nCorrija o kernel.")
