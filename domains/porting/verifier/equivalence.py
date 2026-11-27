"""State fidelity between Qiskit and CUDA-Q, with qubit-ordering correction."""
import numpy as np


def fidelity(psi_a, psi_b):
    """|<a|b>|^2, which ignores global phase."""
    if np.size(psi_a) != np.size(psi_b):      # different number of qubits: not equivalent
        return 0.0
    return float(abs(np.vdot(psi_a, psi_b)) ** 2)


def equivalent(psi_a, psi_b, threshold=0.999):
    return fidelity(psi_a, psi_b) >= threshold


def reverse_bits(psi):
    """Switches between conventions: each n-bit index is read back to front."""
    psi = np.asarray(psi)
    n = int(np.log2(psi.size))
    if 2 ** n != psi.size:
        raise ValueError(f"size {psi.size} is not a power of 2")
    return psi.reshape([2] * n).transpose(*reversed(range(n))).reshape(-1)
