"""Metric trackers."""
from __future__ import annotations

from dataclasses import dataclass, field

from .env import Action


@dataclass
class EpisodeSummary:
    steps: int = 0
    total_reward: float = 0.0
    tp: int = 0     # attack -> alert/block
    fp: int = 0     # benign -> alert/block
    tn: int = 0     # benign -> ignore
    fn: int = 0     # attack -> ignore
    blocked_attacks: int = 0
    blocked_benign: int = 0
    alerted_attacks: int = 0
    alerted_benign: int = 0

    @property
    def accuracy(self) -> float:
        denom = self.tp + self.fp + self.tn + self.fn
        if denom == 0:
            return 0.0
        return (self.tp + self.tn) / denom

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else 0.0

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom else 0.0

    @property
    def fpr(self) -> float:
        denom = self.fp + self.tn
        return self.fp / denom if denom else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return (2 * p * r / (p + r)) if (p + r) else 0.0

    def to_dict(self) -> dict:
        return {
            "steps": self.steps,
            "total_reward": round(self.total_reward, 4),
            "tp": self.tp, "fp": self.fp, "tn": self.tn, "fn": self.fn,
            "blocked_attacks": self.blocked_attacks,
            "blocked_benign": self.blocked_benign,
            "alerted_attacks": self.alerted_attacks,
            "alerted_benign": self.alerted_benign,
            "accuracy": round(self.accuracy, 4),
            "recall": round(self.recall, 4),
            "precision": round(self.precision, 4),
            "fpr": round(self.fpr, 4),
            "f1": round(self.f1, 4),
        }


class MetricsTracker:
    def __init__(self):
        self.summary = EpisodeSummary()

    def record(self, action: int | Action, info: dict, reward: float) -> None:
        action = Action(action)
        is_attack = bool(info.get("is_attack"))
        self.summary.steps += 1
        self.summary.total_reward += float(reward)
        if is_attack:
            if action == Action.IGNORE:
                self.summary.fn += 1
            else:
                self.summary.tp += 1
                if action == Action.BLOCK:
                    self.summary.blocked_attacks += 1
                else:
                    self.summary.alerted_attacks += 1
        else:
            if action == Action.IGNORE:
                self.summary.tn += 1
            else:
                self.summary.fp += 1
                if action == Action.BLOCK:
                    self.summary.blocked_benign += 1
                else:
                    self.summary.alerted_benign += 1

    def reset(self) -> None:
        self.summary = EpisodeSummary()
