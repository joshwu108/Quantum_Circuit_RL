"""Task definitions: target unitary + discrete action (gate) set.

A *task* fixes everything the environment needs besides the episode cap:
the number of qubits, the ordered list of gate actions (each a unitary matrix),
the target unitary, and a known-good gate sequence used only for testing.

Action sets follow Table 5 of arXiv:2501.16509.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from quantum_circuit_rl import gates


@dataclass(frozen=True)
class GateAction:
    """A named gate with its full-register matrix (``2**n x 2**n``)."""

    name: str
    matrix: np.ndarray


@dataclass(frozen=True)
class Task:
    name: str
    n_qubits: int
    actions: tuple[GateAction, ...]
    target_unitary: np.ndarray
    known_solution: tuple[str, ...] = field(default_factory=tuple)

    @property
    def action_names(self) -> list[str]:
        return [a.name for a in self.actions]


def _single(name: str, qubit: int, n_qubits: int) -> GateAction:
    return GateAction(f"{name}{qubit}", gates.embed_single_qubit_gate(name, qubit, n_qubits))


def _cnot(control: int, target: int, n_qubits: int) -> GateAction:
    return GateAction(f"CNOT{control}{target}", gates.cnot(control, target, n_qubits))


def bell_phi_plus() -> Task:
    """Bell |Phi+> task: 2 qubits, actions {H0, H1, T0, T1, CNOT01, CNOT10}.

    Target unitary (paper eq. 2): ``U = CNOT01 @ (H (x) I)``, which maps |00> to
    (|00> + |11>)/sqrt(2). Note the paper's reward compares *unitaries*, not the
    prepared state, so the mirrored circuit (H1, CNOT10) is not a solution.
    """
    n = 2
    actions = (
        _single("H", 0, n),
        _single("H", 1, n),
        _single("T", 0, n),
        _single("T", 1, n),
        _cnot(0, 1, n),
        _cnot(1, 0, n),
    )
    target = gates.cnot(0, 1, n) @ gates.embed_single_qubit_gate("H", 0, n)
    return Task(
        name="bell_phi_plus",
        n_qubits=n,
        actions=actions,
        target_unitary=target,
        known_solution=("H0", "CNOT01"),
    )


TASKS = {"bell_phi_plus": bell_phi_plus}


def get_task(name: str) -> Task:
    if name not in TASKS:
        raise ValueError(f"unknown task {name!r}; available: {sorted(TASKS)}")
    return TASKS[name]()
