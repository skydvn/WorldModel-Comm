import math
from dataclasses import dataclass
from typing import Optional, Dict, Any, Tuple

import numpy as np


@dataclass
class CRNOMAParams:
    # Episode
    episode_len: int = 200
    K: int = 2  # number of PUs (cycled round-robin)

    # Power + noise (linear scale)
    P_p: float = 1.0
    P_s_max: float = 1.0
    noise: float = 1e-3

    # Energy harvesting
    eta: float = 0.7
    B_max: float = 2.0
    B_init: float = 1.0

    # PU QoS
    R_p_min: float = 0.5
    qos_penalty: float = 5.0

    # Channel model
    fading: str = "rayleigh"       # "rayleigh" or "static"
    time_correlation: float = 0.0  # 0 = i.i.d., >0 = correlated
    pathloss_scale: float = 1.0

    # Observation normalization
    obs_clip: float = 20.0


class CRNOMAEnvForDDPG:
    """
    Gym-like env for the earlier DDPG training loop:
        s = env.reset()
        s2, r, done, info = env.step(a)

    Action: a = [alpha, p_s]
        alpha in [0,1]     time-sharing fraction for SU TX
        p_s in [0,P_s_max] SU transmit power during alpha

    Observation: [b_norm, g_norm, hp_norm, hs_norm, pu_norm]
        b: battery level
        g: PU->SU (harvesting link)
        hp: PU->BS (PU link)
        hs: SU->BS (SU link)
        pu_norm: index in [0,1]
    """

    def __init__(self, params: CRNOMAParams, seed: Optional[int] = None):
        self.p = params
        self.rng = np.random.default_rng(seed)

        # Required by DDPG harness
        self.state_dim = 5
        self.action_dim = 2
        self.action_low = np.array([0.0, 0.0], dtype=np.float32)
        self.action_high = np.array([1.0, self.p.P_s_max], dtype=np.float32)

        # Internal episode state
        self.t = 0
        self.pu_idx = 0
        self.batt = float(self.p.B_init)

        # Channels and correlated latent
        self.g = 0.0
        self.hp = 0.0
        self.hs = 0.0
        self._g_z = 0.0
        self._hp_z = 0.0
        self._hs_z = 0.0

    # ---------- channel model ----------

    def _rayleigh_power(self) -> float:
        return float(self.rng.exponential(scale=1.0))

    def _next_channel_power(self, prev_z: float) -> Tuple[float, float]:
        rho = float(self.p.time_correlation)
        if rho <= 0.0:
            return self._rayleigh_power(), 0.0

        eps = float(self.rng.normal())
        z = rho * prev_z + math.sqrt(max(1.0 - rho * rho, 0.0)) * eps
        gain = float(math.exp(z))  # lognormal-ish; positive
        return gain, z

    def _sample_channels(self) -> None:
        if self.p.fading == "static" and self.t > 0:
            return
        self.g, self._g_z = self._next_channel_power(self._g_z)
        self.hp, self._hp_z = self._next_channel_power(self._hp_z)
        self.hs, self._hs_z = self._next_channel_power(self._hs_z)

        self.g *= self.p.pathloss_scale
        self.hp *= self.p.pathloss_scale
        self.hs *= self.p.pathloss_scale

    # ---------- observation ----------

    def _obs(self) -> np.ndarray:
        def norm_gain(x: float) -> float:
            x = min(max(x, 0.0), self.p.obs_clip)
            return float(x / self.p.obs_clip)

        b_norm = float(min(max(self.batt / self.p.B_max, 0.0), 1.0))
        pu_norm = float(self.pu_idx / max(self.p.K - 1, 1))
        return np.array(
            [b_norm, norm_gain(self.g), norm_gain(self.hp), norm_gain(self.hs), pu_norm],
            dtype=np.float32,
        )

    @staticmethod
    def _log2(x: float) -> float:
        return math.log(x, 2.0)

    # ---------- public API ----------

    def reset(self) -> np.ndarray:
        self.t = 0
        self.pu_idx = 0
        self.batt = float(self.p.B_init)

        self._g_z = 0.0
        self._hp_z = 0.0
        self._hs_z = 0.0
        self._sample_channels()

        return self._obs()

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        # Advance time
        self.t += 1
        self.pu_idx = (self.pu_idx + 1) % self.p.K

        # Clamp action
        alpha = float(np.clip(action[0], 0.0, 1.0))
        p_s = float(np.clip(action[1], 0.0, self.p.P_s_max))

        # Energy causality: alpha * p_s <= battery
        if alpha > 1e-8:
            p_s = min(p_s, self.batt / alpha)
        else:
            p_s = 0.0

        # Battery update
        E_harv = self.p.eta * (1.0 - alpha) * self.p.P_p * self.g
        E_use = alpha * p_s
        self.batt = min(self.p.B_max, max(0.0, self.batt - E_use + E_harv))

        # SU rate (during alpha) with PU interference
        denom_s = self.p.P_p * self.hp + self.p.noise
        sinr_s = (p_s * self.hs) / max(denom_s, 1e-12)
        R_s = alpha * self._log2(1.0 + sinr_s)

        # PU rate: interfered during alpha, clean during (1-alpha)
        denom_p_int = p_s * self.hs + self.p.noise
        sinr_p_int = (self.p.P_p * self.hp) / max(denom_p_int, 1e-12)
        sinr_p_no = (self.p.P_p * self.hp) / max(self.p.noise, 1e-12)

        R_p = (
            alpha * self._log2(1.0 + sinr_p_int)
            + (1.0 - alpha) * self._log2(1.0 + sinr_p_no)
        )

        # Reward: maximize SU throughput, penalize PU QoS violations
        qos_violation = max(0.0, self.p.R_p_min - R_p)
        reward = R_s - self.p.qos_penalty * qos_violation

        done = self.t >= self.p.episode_len

        # Next channel
        self._sample_channels()

        info = {
            "alpha": alpha,
            "p_s": p_s,
            "R_s": R_s,
            "R_p": R_p,
            "qos_violation": qos_violation,
            "battery": self.batt,
            "channels": {"g": self.g, "hp": self.hp, "hs": self.hs},
            "t": self.t,
            "pu_idx": self.pu_idx,
        }

        return self._obs(), float(reward), bool(done), info
