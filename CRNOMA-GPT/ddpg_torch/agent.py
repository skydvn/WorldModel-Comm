from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .models import Actor, Critic
from .replay_buffer import ReplayBuffer


@dataclass
class DDPGConfig:
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 1e-4
    critic_lr: float = 1e-3
    batch_size: int = 256
    warmup_steps: int = 10_000
    policy_noise_clip: float = 0.0  # keep 0.0 for vanilla DDPG
    grad_clip_norm: float = 0.0     # 0 disables
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class DDPGAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        action_low: np.ndarray,
        action_high: np.ndarray,
        cfg: DDPGConfig = DDPGConfig(),
        hidden=(256, 256),
        replay_capacity: int = 1_000_000,
        seed: int | None = 0,
    ):
        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)

        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.cfg = cfg
        self.device = torch.device(cfg.device)

        self.action_low = action_low.astype(np.float32)
        self.action_high = action_high.astype(np.float32)
        if self.action_low.shape != (self.action_dim,) or self.action_high.shape != (self.action_dim,):
            raise ValueError("action_low/high must have shape (action_dim,)")

        self.actor = Actor(self.state_dim, self.action_dim, hidden=hidden).to(self.device)
        self.critic = Critic(self.state_dim, self.action_dim, hidden=hidden).to(self.device)
        self.actor_t = Actor(self.state_dim, self.action_dim, hidden=hidden).to(self.device)
        self.critic_t = Critic(self.state_dim, self.action_dim, hidden=hidden).to(self.device)

        self.actor_t.load_state_dict(self.actor.state_dict())
        self.critic_t.load_state_dict(self.critic.state_dict())

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)

        self.replay = ReplayBuffer(self.state_dim, self.action_dim, capacity=replay_capacity)
        self._steps = 0

        self._mse = nn.MSELoss()

    def _to_tensor(self, x: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    def _scale_action_from_tanh(self, a_tanh: np.ndarray) -> np.ndarray:
        # a_tanh in [-1,1]
        mid = (self.action_high + self.action_low) / 2.0
        half = (self.action_high - self.action_low) / 2.0
        return mid + half * a_tanh

    def act(self, state: np.ndarray, noise: np.ndarray | None = None) -> np.ndarray:
        self.actor.eval()
        with torch.no_grad():
            s = self._to_tensor(state[None, :])
            a = self.actor(s).cpu().numpy()[0]  # [-1,1]
        self.actor.train()

        if noise is not None:
            a = np.clip(a + noise, -1.0, 1.0)

        a_scaled = self._scale_action_from_tanh(a)
        return np.clip(a_scaled, self.action_low, self.action_high)

    def add_transition(self, s: np.ndarray, a: np.ndarray, r: float, s2: np.ndarray, done: bool) -> None:
        self.replay.add(s, a, r, s2, done)

    @torch.no_grad()
    def _soft_update(self, src: nn.Module, tgt: nn.Module) -> None:
        tau = self.cfg.tau
        for p, pt in zip(src.parameters(), tgt.parameters()):
            pt.data.mul_(1.0 - tau).add_(tau * p.data)

    def train_step(self) -> dict[str, float]:
        self._steps += 1
        if len(self.replay) < self.cfg.batch_size or self._steps < self.cfg.warmup_steps:
            return {}

        batch = self.replay.sample(self.cfg.batch_size)
        s = self._to_tensor(batch.s)
        a = self._to_tensor(batch.a)
        r = self._to_tensor(batch.r)
        s2 = self._to_tensor(batch.s2)
        d = self._to_tensor(batch.d)

        # Critic target: y = r + gamma*(1-d)*Q_t(s2, pi_t(s2))
        with torch.no_grad():
            a2 = self.actor_t(s2)
            # convert target action from tanh-space to env-space for critic input
            a2_np = a2.cpu().numpy()
            a2_env = self._scale_action_from_tanh(a2_np)
            a2_env = torch.as_tensor(a2_env, dtype=torch.float32, device=self.device)

            q2 = self.critic_t(s2, a2_env)
            y = r + self.cfg.gamma * (1.0 - d) * q2

        q = self.critic(s, a)
        critic_loss = self._mse(q, y)

        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        if self.cfg.grad_clip_norm and self.cfg.grad_clip_norm > 0:
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.grad_clip_norm)
        self.critic_opt.step()

        # Actor loss: maximize Q(s, pi(s)) == minimize -Q(...)
        a_pi = self.actor(s)  # tanh-space
        a_pi_np = a_pi.detach().cpu().numpy()
        a_pi_env = self._scale_action_from_tanh(a_pi_np)
        a_pi_env = torch.as_tensor(a_pi_env, dtype=torch.float32, device=self.device)

        actor_loss = -self.critic(s, a_pi_env).mean()

        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        if self.cfg.grad_clip_norm and self.cfg.grad_clip_norm > 0:
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.grad_clip_norm)
        self.actor_opt.step()

        # Target updates
        self._soft_update(self.actor, self.actor_t)
        self._soft_update(self.critic, self.critic_t)

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "q_mean": float(q.mean().item()),
        }

    def save(self, path: str) -> None:
        payload = {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_t": self.actor_t.state_dict(),
            "critic_t": self.critic_t.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "cfg": self.cfg.__dict__,
        }
        torch.save(payload, path)

    def load(self, path: str) -> None:
        payload = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(payload["actor"])
        self.critic.load_state_dict(payload["critic"])
        self.actor_t.load_state_dict(payload["actor_t"])
        self.critic_t.load_state_dict(payload["critic_t"])
        self.actor_opt.load_state_dict(payload["actor_opt"])
        self.critic_opt.load_state_dict(payload["critic_opt"])
