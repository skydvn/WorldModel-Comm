from __future__ import annotations
import torch
import torch.nn as nn


def mlp(in_dim: int, out_dim: int, hidden: tuple[int, ...], act=nn.ReLU, out_act=None) -> nn.Sequential:
    layers: list[nn.Module] = []
    last = in_dim
    for h in hidden:
        layers.append(nn.Linear(last, h))
        layers.append(act())
        last = h
    layers.append(nn.Linear(last, out_dim))
    if out_act is not None:
        layers.append(out_act())
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """
    Deterministic policy: maps state -> action in [-1, 1] (then scaled externally).
    """
    def __init__(self, state_dim: int, action_dim: int, hidden=(256, 256)):
        super().__init__()
        self.net = mlp(state_dim, action_dim, hidden, act=nn.ReLU, out_act=nn.Tanh)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s)


class Critic(nn.Module):
    """
    Q(s,a): maps (state, action) -> scalar
    """
    def __init__(self, state_dim: int, action_dim: int, hidden=(256, 256)):
        super().__init__()
        self.net = mlp(state_dim + action_dim, 1, hidden, act=nn.ReLU, out_act=None)

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        x = torch.cat([s, a], dim=-1)
        return self.net(x)
