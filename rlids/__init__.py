"""rlids — reinforcement-learning intrusion detection.

A defender agent observes streaming flow-feature vectors and chooses
actions:

    0 — IGNORE (low-cost, but missed attacks are bad)
    1 — ALERT  (analyst sees it; cheap if attack, expensive if benign)
    2 — BLOCK  (drops the flow; very expensive if benign, very valuable
                if a real attack)

Reward shaping deliberately penalises false positives more heavily than
false negatives are penalised, because in real SOCs the cost of analyst
fatigue dominates. The goal is to minimise FPR over time without
collapsing recall.

Modules:

- :mod:`rlids.synthetic` — `SyntheticFlowGenerator` produces a
  reproducible stream of mixed benign/attack flows.
- :mod:`rlids.cic` — loader for the public CIC-IDS-2018 dataset
  (downloads on demand into ``~/.cache/rlids``; falls back to synthetic
  on offline runs).
- :mod:`rlids.env` — :class:`IDSEnv`, a Gym-style environment.
- :mod:`rlids.agents` — :class:`RandomAgent`, :class:`HeuristicAgent`,
  :class:`QLearningAgent` (tabular over discretised features),
  :class:`DQNAgent` (PyTorch MLP).
- :mod:`rlids.metrics` — TPR / FPR / F1 / cost trackers + episode
  summary :class:`EpisodeSummary`.
- :mod:`rlids.llm_explain` — :class:`LLMExplainer` produces a
  natural-language explanation of why the agent took a given action.
- :mod:`rlids.cli` — `python -m rlids.cli train`/`evaluate`.
"""
from __future__ import annotations

from .agents import (
    Agent,
    DQNAgent,
    HeuristicAgent,
    QLearningAgent,
    RandomAgent,
)
from .cic import CICDatasetLoader, CICFlow
from .env import Action, IDSEnv, StepResult
from .llm_explain import ActionExplanation, LLMExplainer
from .metrics import EpisodeSummary, MetricsTracker
from .synthetic import FlowLabel, SyntheticFlow, SyntheticFlowGenerator

__all__ = [
    "Action",
    "ActionExplanation",
    "Agent",
    "CICDatasetLoader",
    "CICFlow",
    "DQNAgent",
    "EpisodeSummary",
    "FlowLabel",
    "HeuristicAgent",
    "IDSEnv",
    "LLMExplainer",
    "MetricsTracker",
    "QLearningAgent",
    "RandomAgent",
    "StepResult",
    "SyntheticFlow",
    "SyntheticFlowGenerator",
]
