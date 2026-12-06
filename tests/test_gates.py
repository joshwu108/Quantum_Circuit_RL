"""Tests for single/two-qubit gate matrices and the fidelity-based success metric.

Ground truth comes from arXiv:2501.16509, eqs. (2), (4), (5):
  * H0 = H (x) I on 2 qubits has qubit 0 as the LEFT Kronecker factor.
  * CNOT01 has control = qubit 0 (most-significant bit), target = qubit 1.
  * U_target = CNOT01 . (H (x) I) = (1/sqrt2) [[1,0,1,0],[0,1,0,1],[0,1,0,-1],[1,0,-1,0]].
"""
import numpy as np
import pytest

from quantum_circuit_rl import gates

S2 = 1 / np.sqrt(2)


def test_single_qubit_gates_are_unitary():
    for name in ["I", "H", "X", "Y", "Z", "S", "T"]:
        g = gates.SINGLE_QUBIT_GATES[name]
        assert g.shape == (2, 2)
        np.testing.assert_allclose(g.conj().T @ g, np.eye(2), atol=1e-12)


def test_hadamard_values():
    np.testing.assert_allclose(gates.SINGLE_QUBIT_GATES["H"], S2 * np.array([[1, 1], [1, -1]]))


def test_t_gate_phase():
    T = gates.SINGLE_QUBIT_GATES["T"]
    np.testing.assert_allclose(T, np.diag([1, np.exp(1j * np.pi / 4)]))


def test_embed_single_qubit_gate_qubit0_is_left_kron_factor():
    """Paper eq. (4): H0 = H (x) I."""
    h0 = gates.embed_single_qubit_gate("H", qubit=0, n_qubits=2)
    expected = S2 * np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, -1, 0], [0, 1, 0, -1]])
    np.testing.assert_allclose(h0, expected, atol=1e-12)


def test_embed_single_qubit_gate_qubit1_is_right_kron_factor():
    h1 = gates.embed_single_qubit_gate("H", qubit=1, n_qubits=2)
    np.testing.assert_allclose(h1, np.kron(np.eye(2), gates.SINGLE_QUBIT_GATES["H"]), atol=1e-12)


def test_cnot01_control_is_most_significant_bit():
    """Paper eq. (5): CNOT01 = [[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]]."""
    cnot01 = gates.cnot(control=0, target=1, n_qubits=2)
    expected = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
    np.testing.assert_allclose(cnot01, expected)


def test_cnot10_control_is_least_significant_bit():
    cnot10 = gates.cnot(control=1, target=0, n_qubits=2)
    expected = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]])
    np.testing.assert_allclose(cnot10, expected)


def test_cnot_rejects_same_control_and_target():
    with pytest.raises(ValueError):
        gates.cnot(control=0, target=0, n_qubits=2)


def test_bell_target_unitary_matches_paper_eq2():
    h0 = gates.embed_single_qubit_gate("H", qubit=0, n_qubits=2)
    cnot01 = gates.cnot(control=0, target=1, n_qubits=2)
    u = cnot01 @ h0  # left-multiplication: later gate on the left
    expected = S2 * np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 1, 0, -1], [1, 0, -1, 0]])
    np.testing.assert_allclose(u, expected, atol=1e-12)
    # and it prepares |Phi+> from |00>
    phi_plus = S2 * np.array([1, 0, 0, 1])
    np.testing.assert_allclose(u @ np.array([1, 0, 0, 0]), phi_plus, atol=1e-12)


def test_unitary_fidelity_is_one_for_identical_matrices():
    u = gates.cnot(0, 1, 2)
    assert gates.unitary_fidelity(u, u) == pytest.approx(1.0)


def test_unitary_fidelity_ignores_global_phase():
    u = gates.cnot(0, 1, 2)
    assert gates.unitary_fidelity(u, np.exp(1j * 0.7) * u) == pytest.approx(1.0)


def test_unitary_fidelity_is_below_one_for_different_matrices():
    u = gates.cnot(0, 1, 2)
    assert gates.unitary_fidelity(u, np.eye(4)) == pytest.approx(0.5)
