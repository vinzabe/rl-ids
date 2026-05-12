"""Defender agents.

All agents implement the same interface::

    class Agent:
        def act(self, obs: np.ndarray) -> int
        def learn(self, obs, action, reward, next_obs, done) -> None
        def save(self, path) / load(self, path)

We provide:

- :class:`RandomAgent` — uniform random; baseline.
- :class:`HeuristicAgent` — interpretable rule-based baseline that
  alerts on high SYN-ratio + low byte counts (port scan), or on huge
  upload skew (data exfil).
- :class:`QLearningAgent` — tabular Q-learning over discretised
  features. Exposed for explainability.
- :class:`DQNAgent` — small PyTorch MLP with experience replay,
  ε-greedy exploration, and target-net Polyak update.
"""
from __future__ import annotations

import json
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .env import Action

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    _HAS_TORCH = True
except Exception:  # pragma: no cover
    _HAS_TORCH = False


class Agent:
    n_actions: int = 3

    def act(self, obs: np.ndarray) -> int:
        raise NotImplementedError

    def learn(self, obs, action, reward, next_obs, done) -> None:
        return None

    def save(self, path) -> None:
        return None

    def load(self, path) -> None:
        return None


# ----------------------------------------------------------------------
class RandomAgent(Agent):
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray) -> int:
        return int(self.rng.integers(0, self.n_actions))


# ----------------------------------------------------------------------
class HeuristicAgent(Agent):
    """Interpretable rule-based baseline. Used to anchor the RL learner."""

    def __init__(self,
                 syn_threshold: float = 0.6,
                 small_byte_threshold: float = 200.0,
                 fwd_dos_pkt_threshold: int = 200,
                 exfil_byte_skew_ratio: float = 8.0,
                 exfil_min_bytes: float = 50_000):
        self.syn_threshold = syn_threshold
        self.small_byte_threshold = small_byte_threshold
        self.fwd_dos_pkt_threshold = fwd_dos_pkt_threshold
        self.exfil_byte_skew_ratio = exfil_byte_skew_ratio
        self.exfil_min_bytes = exfil_min_bytes

    def act(self, obs: np.ndarray) -> int:
        # obs index conventions match FEATURE_NAMES.
        duration, fwd_pkt, bwd_pkt = obs[0], obs[1], obs[2]
        fwd_byte, bwd_byte = obs[3], obs[4]
        pkt_len_mean, pkt_iat_mean, syn = obs[5], obs[6], obs[7]
        # Port-scan style.
        if syn >= self.syn_threshold and (fwd_byte + bwd_byte) < self.small_byte_threshold:
            return int(Action.BLOCK)
        # DoS-style.
        if fwd_pkt >= self.fwd_dos_pkt_threshold and bwd_pkt < 5:
            return int(Action.BLOCK)
        # Exfil-style.
        if (fwd_byte > self.exfil_min_bytes
                and fwd_byte > bwd_byte * self.exfil_byte_skew_ratio):
            return int(Action.ALERT)
        return int(Action.IGNORE)


# ----------------------------------------------------------------------
class QLearningAgent(Agent):
    """Tabular Q-learning over discretised features.

    Each feature is bucketed into ``n_bins`` deciles (default 5). The
    state index is the tuple of bin indices, packed into a single
    integer key.
    """

    def __init__(self, n_features: int, n_actions: int = 3,
                 n_bins: int = 5, alpha: float = 0.2,
                 gamma: float = 0.9, epsilon: float = 0.1,
                 seed: int = 0):
        self.n_features = n_features
        self.n_actions = n_actions
        self.n_bins = n_bins
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.q: dict[tuple, np.ndarray] = {}

    def _key(self, obs: np.ndarray) -> tuple:
        # Log-scale + clip to mitigate heavy-tailed features.
        scaled = np.log1p(np.maximum(obs, 0))
        # Bucket each into n_bins; we use a static range based on
        # observed max to keep this self-contained.
        bins = np.clip((scaled / (scaled.max() + 1e-9) * self.n_bins),
                       0, self.n_bins - 1).astype(int)
        return tuple(int(b) for b in bins)

    def _qrow(self, key: tuple) -> np.ndarray:
        if key not in self.q:
            self.q[key] = np.zeros(self.n_actions, dtype=np.float32)
        return self.q[key]

    def act(self, obs: np.ndarray) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))
        q = self._qrow(self._key(obs))
        return int(np.argmax(q))

    def learn(self, obs, action, reward, next_obs, done) -> None:
        k = self._key(obs)
        q = self._qrow(k)
        if done or next_obs is None:
            target = float(reward)
        else:
            qn = self._qrow(self._key(next_obs))
            target = float(reward) + self.gamma * float(np.max(qn))
        q[int(action)] += self.alpha * (target - q[int(action)])

    def save(self, path) -> None:
        path = Path(path)
        path.write_text(json.dumps(
            {",".join(str(x) for x in k): v.tolist()
             for k, v in self.q.items()}
        ))

    def load(self, path) -> None:
        path = Path(path)
        if not path.exists():
            return
        raw = json.loads(path.read_text())
        self.q = {tuple(int(x) for x in k.split(",")):
                  np.array(v, dtype=np.float32) for k, v in raw.items()}


# ----------------------------------------------------------------------
if _HAS_TORCH:
    class _QNet(nn.Module):
        def __init__(self, n_features: int, n_actions: int,
                     hidden: int = 64):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_features, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, n_actions),
            )

        def forward(self, x):
            return self.net(x)


class DQNAgent(Agent):
    """Tiny DQN with target network + experience replay.

    No GPU required; the model is a 2-layer MLP."""

    def __init__(self, n_features: int, n_actions: int = 3,
                 hidden: int = 64, lr: float = 1e-3, gamma: float = 0.95,
                 epsilon_start: float = 0.5, epsilon_end: float = 0.02,
                 epsilon_decay_steps: int = 5000,
                 buffer_size: int = 2000, batch_size: int = 32,
                 target_tau: float = 0.05, seed: int = 0):
        if not _HAS_TORCH:
            raise RuntimeError("torch not available; install requirements")
        self.n_features = n_features
        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay_steps = epsilon_decay_steps
        self.batch_size = batch_size
        self.target_tau = target_tau
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self._step = 0
        self.q = _QNet(n_features, n_actions, hidden=hidden)
        self.q_target = _QNet(n_features, n_actions, hidden=hidden)
        self.q_target.load_state_dict(self.q.state_dict())
        self.opt = optim.Adam(self.q.parameters(), lr=lr)
        self.buffer: deque = deque(maxlen=buffer_size)

    @property
    def epsilon(self) -> float:
        frac = min(1.0, self._step / max(self.epsilon_decay_steps, 1))
        return self.epsilon_start + frac * (self.epsilon_end - self.epsilon_start)

    def act(self, obs: np.ndarray) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))
        with torch.no_grad():
            t = torch.from_numpy(np.asarray(obs, dtype=np.float32))
            q = self.q(t)
        return int(torch.argmax(q).item())

    def learn(self, obs, action, reward, next_obs, done) -> None:
        self._step += 1
        self.buffer.append((np.asarray(obs, dtype=np.float32),
                            int(action), float(reward),
                            np.asarray(next_obs if next_obs is not None
                                       else obs, dtype=np.float32),
                            bool(done)))
        if len(self.buffer) < self.batch_size:
            return
        batch_idx = self.rng.integers(0, len(self.buffer),
                                      size=self.batch_size)
        batch = [self.buffer[i] for i in batch_idx]
        s = torch.from_numpy(np.stack([b[0] for b in batch]))
        a = torch.tensor([b[1] for b in batch], dtype=torch.long)
        r = torch.tensor([b[2] for b in batch], dtype=torch.float32)
        sp = torch.from_numpy(np.stack([b[3] for b in batch]))
        d = torch.tensor([b[4] for b in batch], dtype=torch.float32)
        with torch.no_grad():
            q_next = self.q_target(sp).max(dim=1).values
            target = r + self.gamma * (1.0 - d) * q_next
        q_now = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        loss = nn.functional.mse_loss(q_now, target)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        # Polyak update.
        with torch.no_grad():
            for tp, sp_ in zip(self.q_target.parameters(),
                               self.q.parameters()):
                tp.data.mul_(1.0 - self.target_tau).add_(
                    self.target_tau * sp_.data)
