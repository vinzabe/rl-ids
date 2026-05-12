"""Synthetic flow generator with reproducible RNG.

Each :class:`SyntheticFlow` exposes 8 numeric features that loosely
correspond to standard NetFlow / CIC-IDS columns (duration, packet
counts, byte counts, packet length stats, IAT stats, flag bits). The
generator can mix benign flows with several attack profiles
(``portscan``, ``dos``, ``brute_force``, ``data_exfil``).

The defaults yield a class-imbalanced stream (~5 % attacks) that is
representative of operational traffic.
"""
from __future__ import annotations

import enum
import math
from dataclasses import dataclass

import numpy as np


class FlowLabel(str, enum.Enum):
    BENIGN = "benign"
    PORTSCAN = "portscan"
    DOS = "dos"
    BRUTE_FORCE = "brute_force"
    DATA_EXFIL = "data_exfil"

    @property
    def is_attack(self) -> bool:
        return self != FlowLabel.BENIGN


# Feature index conventions for documentation:
FEATURE_NAMES = (
    "duration_sec",
    "fwd_pkt_count",
    "bwd_pkt_count",
    "fwd_byte_total",
    "bwd_byte_total",
    "pkt_len_mean",
    "pkt_iat_mean",
    "syn_to_total_ratio",
)


@dataclass(frozen=True)
class SyntheticFlow:
    features: np.ndarray
    label: FlowLabel

    def to_dict(self) -> dict:
        return {
            "features": self.features.tolist(),
            "label": self.label.value,
            **{n: float(self.features[i])
               for i, n in enumerate(FEATURE_NAMES)},
        }


class SyntheticFlowGenerator:
    """Reproducible mixed-class flow stream."""

    def __init__(self, attack_rate: float = 0.05, seed: int = 0,
                 attack_profiles: tuple[FlowLabel, ...] = (
                     FlowLabel.PORTSCAN, FlowLabel.DOS,
                     FlowLabel.BRUTE_FORCE, FlowLabel.DATA_EXFIL,
                 )):
        if not 0.0 <= attack_rate <= 1.0:
            raise ValueError("attack_rate must be in [0, 1]")
        self.attack_rate = attack_rate
        self.attack_profiles = attack_profiles
        self.rng = np.random.default_rng(seed)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    def stream(self, n: int) -> list[SyntheticFlow]:
        return [self.next_flow() for _ in range(n)]

    def next_flow(self) -> SyntheticFlow:
        if self.rng.random() < self.attack_rate:
            label = self.attack_profiles[
                self.rng.integers(0, len(self.attack_profiles))]
            features = self._sample_attack(label)
        else:
            label = FlowLabel.BENIGN
            features = self._sample_benign()
        return SyntheticFlow(features=features.astype(np.float32),
                             label=label)

    # ------------------------------------------------------------------
    def _sample_benign(self) -> np.ndarray:
        rng = self.rng
        duration = rng.lognormal(mean=2.0, sigma=1.0)
        fwd_pkt = rng.poisson(lam=10) + 1
        bwd_pkt = rng.poisson(lam=10) + 1
        fwd_byte = fwd_pkt * rng.normal(800, 200)
        bwd_byte = bwd_pkt * rng.normal(800, 200)
        pkt_len_mean = (fwd_byte + bwd_byte) / max(fwd_pkt + bwd_pkt, 1)
        pkt_iat_mean = duration / max(fwd_pkt + bwd_pkt, 1)
        syn_ratio = rng.beta(1, 9)        # mostly low
        return np.array([duration, fwd_pkt, bwd_pkt,
                         max(fwd_byte, 0), max(bwd_byte, 0),
                         max(pkt_len_mean, 0),
                         max(pkt_iat_mean, 0), syn_ratio])

    def _sample_attack(self, label: FlowLabel) -> np.ndarray:
        rng = self.rng
        if label == FlowLabel.PORTSCAN:
            duration = rng.lognormal(0.5, 0.5)
            fwd_pkt = rng.integers(1, 4)
            bwd_pkt = rng.integers(0, 2)
            fwd_byte = fwd_pkt * rng.normal(60, 20)
            bwd_byte = bwd_pkt * rng.normal(60, 20)
            syn_ratio = rng.beta(9, 1)
        elif label == FlowLabel.DOS:
            duration = rng.lognormal(3.0, 0.5)
            fwd_pkt = rng.integers(500, 5000)
            bwd_pkt = rng.integers(0, 5)
            fwd_byte = fwd_pkt * rng.normal(64, 8)
            bwd_byte = bwd_pkt * rng.normal(64, 8)
            syn_ratio = rng.beta(8, 2)
        elif label == FlowLabel.BRUTE_FORCE:
            duration = rng.lognormal(2.5, 0.7)
            fwd_pkt = rng.integers(50, 500)
            bwd_pkt = rng.integers(50, 500)
            fwd_byte = fwd_pkt * rng.normal(120, 20)
            bwd_byte = bwd_pkt * rng.normal(150, 30)
            syn_ratio = rng.beta(2, 8)
        elif label == FlowLabel.DATA_EXFIL:
            duration = rng.lognormal(4.0, 1.0)
            fwd_pkt = rng.integers(20, 200)
            bwd_pkt = rng.integers(20, 200)
            fwd_byte = fwd_pkt * rng.normal(8000, 2000)   # huge upload
            bwd_byte = bwd_pkt * rng.normal(80, 20)
            syn_ratio = rng.beta(1, 9)
        else:
            return self._sample_benign()
        pkt_len_mean = (fwd_byte + bwd_byte) / max(fwd_pkt + bwd_pkt, 1)
        pkt_iat_mean = duration / max(fwd_pkt + bwd_pkt, 1)
        return np.array([duration, fwd_pkt, bwd_pkt,
                         max(fwd_byte, 0), max(bwd_byte, 0),
                         max(pkt_len_mean, 0),
                         max(pkt_iat_mean, 0), syn_ratio])
