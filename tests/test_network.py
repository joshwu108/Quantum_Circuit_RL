import torch

from quantum_circuit_rl.dqn.network import QNetwork


def test_q_network_output_shape_and_default_architecture():
    net = QNetwork(obs_dim=32, n_actions=6)
    out = net(torch.zeros(5, 32))
    assert out.shape == (5, 6)
    linears = [m for m in net.modules() if isinstance(m, torch.nn.Linear)]
    assert [m.out_features for m in linears] == [128, 128, 6]


def test_q_network_custom_hidden_sizes():
    net = QNetwork(obs_dim=8, n_actions=3, hidden_sizes=(16, 32, 8))
    linears = [m for m in net.modules() if isinstance(m, torch.nn.Linear)]
    assert [m.out_features for m in linears] == [16, 32, 8, 3]
