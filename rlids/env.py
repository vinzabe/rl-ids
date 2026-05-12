"""IDSEnv — Gym-style intrusion-detection environment.

State: an 8-dim feature vector representing the current flow.
Actions: ``IGNORE``, ``ALERT``, ``BLOCK``.
Reward: cost matrix that penalises false positives more than false
negatives. The defaults are tuned so a defender that always alerts
gets a *negative* score (analyst fatigue is real).

The environment exposes the standard ``reset() -> obs`` and
``step(action) -> StepResult`` interface. We deliberately don't depend
on `gymnasium` so this works in lean test environments.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .synthetic import (
    FEATURE_NAMES,
    FlowLabel,
    SyntheticFlow,
    SyntheticFlowGenerator,
)


class Action(enum.IntEnum):
    IGNORE = 0
    ALERT = 1
    BLOCK = 2


@dataclass
class StepResult:
    obs: np.ndarray
    reward: float
    done: bool
    info: dict


# Reward matrix: rows are (label_is_attack, action), value is reward.
# We bias to penalise false positives (alert/block on benign) more than
# false negatives (ignore on attack), to reflect SOC operational cost.
DEFAULT_REWARDS = {
    # benign
    (False, Action.IGNORE): +1.0,
    (False, Action.ALERT): -1.5,
    (False, Action.BLOCK): -5.0,
    # attack
    (True, Action.IGNORE): -3.0,
    (True, Action.ALERT): +2.0,
    (True, Action.BLOCK): +4.0,
}


class IDSEnv:
    """A bounded-episode Gym-style environment.

    Parameters
    ----------
    generator
        Anything that yields :class:`SyntheticFlow` via ``next_flow()``.
    flows
        Optional explicit list of flows. If provided, the env replays
        these instead of calling the generator.
    episode_length
        Number of steps per episode (env returns ``done=True`` when
        the buffer is exhausted).
    rewards
        Optional override of the cost matrix.
    seed
        Reproducibility seed.
    """

    def __init__(self, generator: SyntheticFlowGenerator | None = None,
                 flows: list[SyntheticFlow] | None = None,
                 episode_length: int = 200,
                 rewards: dict | None = None,
                 seed: int = 0):
        self.generator = generator
        self.flows = flows
        self.episode_length = episode_length
        self.rewards = rewards or DEFAULT_REWARDS
        self.rng = np.random.default_rng(seed)
        self._step_idx = 0
        self._cur_flow: SyntheticFlow | None = None

    # ------------------------------------------------------------------
    @property
    def n_features(self) -> int:
        return len(FEATURE_NAMES)

    @property
    def n_actions(self) -> int:
        return len(Action)

    @property
    def feature_names(self) -> tuple[str, ...]:
        return FEATURE_NAMES

    # ------------------------------------------------------------------
    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            if self.generator is not None:
                self.generator.reset(seed=seed)
        self._step_idx = 0
        self._cur_flow = self._next_flow()
        return self._cur_flow.features.copy()

    def step(self, action: int | Action) -> StepResult:
        if self._cur_flow is None:
            raise RuntimeError("call reset() before step()")
        action = Action(action)
        label = self._cur_flow.label
        is_attack = label.is_attack
        reward = float(self.rewards[(is_attack, action)])
        info = {
            "label": label.value,
            "is_attack": is_attack,
            "action": action.name,
            "step": self._step_idx,
        }
        self._step_idx += 1
        done = self._step_idx >= self.episode_length
        if done:
            obs = np.zeros(self.n_features, dtype=np.float32)
            self._cur_flow = None
        else:
            self._cur_flow = self._next_flow()
            obs = self._cur_flow.features.copy()
        return StepResult(obs=obs, reward=reward, done=done, info=info)

    # ------------------------------------------------------------------
    def _next_flow(self) -> SyntheticFlow:
        if self.flows is not None:
            return self.flows[self._step_idx % len(self.flows)]
        if self.generator is None:
            raise RuntimeError("either generator or flows must be supplied")
        return self.generator.next_flow()
