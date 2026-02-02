from __future__ import annotations
import numpy as np


class OUNoise:
    """
    Ornstein-Uhlenbeck exploration noise (classic DDPG).
    """
    def __init__(
        self,
        action_dim: int,
        mu: float = 0.0,
        theta: float = 0.15,
        sigma: float = 0.2,
        dt: float = 1e-2,
        x0: np.ndarray | None = None,
    ):
        self.action_dim = int(action_dim)
        self.mu = float(mu)
        self.theta = float(theta)
        self.sigma = float(sigma)
        self.dt = float(dt)
        self.x0 = x0
        self.reset()

    def reset(self) -> None:
        if self.x0 is None:
            self.x = np.zeros(self.action_dim, dtype=np.float32)
        else:
            self.x = self.x0.astype(np.float32).copy()

    def sample(self) -> np.ndarray:
        x = self.x
        dx = self.theta * (self.mu - x) * self.dt + self.sigma * np.sqrt(self.dt) * np.random.randn(self.action_dim)
        self.x = (x + dx).astype(np.float32)
        return self.x
