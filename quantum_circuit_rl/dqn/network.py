"""Fully connected Q-network: obs -> Q-value per action.

The paper: "three fully connected layers, each with 128 neurons"; the authors'
code is Linear(obs,128)-ReLU-Linear(128,128)-ReLU-Linear(128,n_actions), i.e. the
third "layer" is the output layer. ``hidden_sizes=(128, 128)`` reproduces that.
"""
from __future__ import annotations

import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden_sizes: tuple[int, ...] = (128, 128)) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = obs_dim
        for h in hidden_sizes:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)
