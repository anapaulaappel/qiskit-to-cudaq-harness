"""Project Python interpreters used to run the agent's code and the verifier."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_venv = ROOT / ".venv" / "bin" / "python"
PYTHON_PROJECT = str(_venv) if _venv.exists() else sys.executable      # with cudaq and qiskit
# CUDA-Q only, no Qiskit: to test whether the agent depends on running the Qiskit code
PYTHON_NO_QISKIT = str(ROOT / ".venv-no-qiskit" / "bin" / "python")
