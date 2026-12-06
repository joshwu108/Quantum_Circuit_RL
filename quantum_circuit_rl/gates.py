"""Quantum gate matrices and the unitary-fidelity success metric.

Conventions (chosen to match arXiv:2501.16509, eqs. (2), (4), (5)):

* An ``n``-qubit operator is a ``2**n x 2**n`` complex matrix.
* Qubit 0 is the **left-most Kronecker factor** (most-significant bit of the
  basis-state index). So a single-qubit gate ``G`` on qubit 0 of a 2-qubit
  register is ``G (x) I``, and on qubit 1 it is ``I (x) G``.
* ``cnot(control=0, target=1)`` therefore flips the least-significant bit when
  the most-significant bit is 1, giving ``[[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]]``.
* Composition is by left-multiplication: applying gate ``A`` after circuit ``S``
  gives ``A @ S`` (the operator that acts last is written left-most).

All functions return fresh arrays; nothing is mutated in place.
"""
from __future__ import annotations

from functools import reduce

import numpy as np

_S2 = 1.0 / np.sqrt(2.0)

SINGLE_QUBIT_GATES: dict[str, np.ndarray] = {
    "I": np.eye(2, dtype=np.complex128),
    "H": _S2 * np.array([[1, 1], [1, -1]], dtype=np.complex128),
    "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
    "S": np.array([[1, 0], [0, 1j]], dtype=np.complex128),
    "T": np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=np.complex128),
}


def embed_single_qubit_gate(name: str, qubit: int, n_qubits: int) -> np.ndarray:
    """Return the ``2**n x 2**n`` matrix of single-qubit gate ``name`` acting on ``qubit``.

    Qubit 0 is the left-most Kronecker factor, so the result is
    ``I (x) ... (x) G (x) ... (x) I`` with ``G`` in slot ``qubit``.
    """
    if name not in SINGLE_QUBIT_GATES:
        raise ValueError(f"unknown single-qubit gate {name!r}; known: {sorted(SINGLE_QUBIT_GATES)}")
    if not 0 <= qubit < n_qubits:
        raise ValueError(f"qubit {qubit} out of range for {n_qubits} qubits")
    factors = [SINGLE_QUBIT_GATES["I"]] * n_qubits
    factors[qubit] = SINGLE_QUBIT_GATES[name]
    return reduce(np.kron, factors)


def cnot(control: int, target: int, n_qubits: int) -> np.ndarray:
    """Return the CNOT matrix with the given control and target qubits.

    Built as a permutation of computational basis states: basis index ``i`` maps
    to ``i`` with the target bit flipped whenever the control bit of ``i`` is 1.
    Bit positions follow the "qubit 0 = most-significant" convention.
    """
    if control == target:
        raise ValueError("control and target qubits must differ")
    for q in (control, target):
        if not 0 <= q < n_qubits:
            raise ValueError(f"qubit {q} out of range for {n_qubits} qubits")
    dim = 2**n_qubits
    control_bit = 1 << (n_qubits - 1 - control)
    target_bit = 1 << (n_qubits - 1 - target)
    matrix = np.zeros((dim, dim), dtype=np.complex128)
    for i in range(dim):
        j = i ^ target_bit if i & control_bit else i
        matrix[j, i] = 1.0
    return matrix


def unitary_fidelity(u: np.ndarray, v: np.ndarray) -> float:
    """Global-phase-invariant overlap ``|Tr(U^dagger V)| / dim`` in ``[0, 1]``.

    This is the paper's success statistic (Appendix "Reward Calculation"):
    success iff ``unitary_fidelity(current, target) > 0.99``. Equals 1 iff
    ``V = e^{i phi} U`` for some phase ``phi``.
    """
    dim = u.shape[0]
    return float(abs(np.trace(u.conj().T @ v)) / dim)
