from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class ReplayBatch:
    s: np.ndarray
    a: np.ndarray
    r: np.ndarray
    s2: np.ndarray
    d: np.ndarray


class ReplayBuffer:
    def __init__(self, state_dim: int, action_dim: int, capacity: int = 1_000_000):
        self.capacity = int(capacity)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)

        self._s = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self._a = np.zeros((self.capacity, self.action_dim), dtype=np.float32)
        self._r = np.zeros((self.capacity, 1), dtype=np.float32)
        self._s2 = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self._d = np.zeros((self.capacity, 1), dtype=np.float32)

        self._idx = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def add(self, s: np.ndarray, a: np.ndarray, r: float, s2: np.ndarray, done: bool) -> None:
        i = self._idx
        self._s[i] = s
        self._a[i] = a
        self._r[i] = r
        self._s2[i] = s2
        self._d[i] = float(done)

        self._idx = (self._idx + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> ReplayBatch:
        if self._size < batch_size:
            raise ValueError(f"Not enough samples: size={self._size}, batch={batch_size}")
        idx = np.random.randint(0, self._size, size=batch_size)
        return ReplayBatch(
            s=self._s[idx],
            a=self._a[idx],
            r=self._r[idx],
            s2=self._s2[idx],
            d=self._d[idx],
        )
