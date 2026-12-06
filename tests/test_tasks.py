import numpy as np

from quantum_circuit_rl import gates
from quantum_circuit_rl.tasks import bell_phi_plus

S2 = 1 / np.sqrt(2)


def test_bell_phi_plus_task_definition():
    task = bell_phi_plus()
    assert task.name == "bell_phi_plus"
    assert task.n_qubits == 2
    assert [a.name for a in task.actions] == ["H0", "H1", "T0", "T1", "CNOT01", "CNOT10"]
    expected = S2 * np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 1, 0, -1], [1, 0, -1, 0]])
    np.testing.assert_allclose(task.target_unitary, expected, atol=1e-12)
    for a in task.actions:
        np.testing.assert_allclose(a.matrix.conj().T @ a.matrix, np.eye(4), atol=1e-12)


def test_task_known_solution_reaches_target():
    task = bell_phi_plus()
    u = np.eye(4, dtype=complex)
    by_name = {a.name: a.matrix for a in task.actions}
    for name in task.known_solution:
        u = by_name[name] @ u
    assert gates.unitary_fidelity(u, task.target_unitary) > 0.99
