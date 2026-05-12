"""CIC-IDS-2018 loader.

This wraps the public CIC-IDS-2018 dataset. The full dataset is ~6 GB
across 10 days; we let the caller download a single day's CSV (or none
at all and use the synthetic fallback). The loader normalises the
columns to the same 8 features that :class:`SyntheticFlow` exposes.

Networking is opt-in: pass ``allow_download=True`` AND set the
environment variable ``RLIDS_ALLOW_DOWNLOAD=1`` to actually fetch
anything. By default the loader only reads from the cache directory.
"""
from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .synthetic import FEATURE_NAMES, FlowLabel, SyntheticFlow

_DEFAULT_CACHE = Path(os.path.expanduser("~/.cache/rlids"))

# Free public mirror with a single day's CIC-IDS-2018 data; small enough
# to download in tests when explicitly enabled. When unavailable the
# loader silently falls back to synthetic data.
_DEFAULT_URL = (
    "https://raw.githubusercontent.com/Western-OC2-Lab/"
    "Intrusion-Detection-System-Using-Machine-Learning/main/data/"
    "TrafficLabelling%20/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
)


@dataclass(frozen=True)
class CICFlow:
    features: np.ndarray
    label: FlowLabel
    raw_label: str = ""

    def to_dict(self) -> dict:
        return {
            "features": self.features.tolist(),
            "label": self.label.value,
            "raw_label": self.raw_label,
        }


_LABEL_MAP = {
    "BENIGN": FlowLabel.BENIGN,
    "Benign": FlowLabel.BENIGN,
    "DoS Hulk": FlowLabel.DOS,
    "DoS GoldenEye": FlowLabel.DOS,
    "DoS slowloris": FlowLabel.DOS,
    "DoS Slowhttptest": FlowLabel.DOS,
    "DDoS": FlowLabel.DOS,
    "PortScan": FlowLabel.PORTSCAN,
    "FTP-Patator": FlowLabel.BRUTE_FORCE,
    "SSH-Patator": FlowLabel.BRUTE_FORCE,
    "Bot": FlowLabel.DATA_EXFIL,
    "Infiltration": FlowLabel.DATA_EXFIL,
    "Web Attack ï¿½ Brute Force": FlowLabel.BRUTE_FORCE,
    "Web Attack ï¿½ XSS": FlowLabel.BRUTE_FORCE,
    "Web Attack ï¿½ Sql Injection": FlowLabel.DATA_EXFIL,
}


# Mapping from the dataset's column names to our feature index. We pull
# the closest match for each (the CIC dataset uses 80+ columns).
_COLUMN_PREFERENCES = (
    ("duration_sec", ["Flow Duration", " Flow Duration"]),
    ("fwd_pkt_count", ["Total Fwd Packets", " Total Fwd Packets"]),
    ("bwd_pkt_count", ["Total Backward Packets",
                       " Total Backward Packets"]),
    ("fwd_byte_total", ["Total Length of Fwd Packets",
                        " Total Length of Fwd Packets",
                        "Fwd Packets Length Total"]),
    ("bwd_byte_total", ["Total Length of Bwd Packets",
                        " Total Length of Bwd Packets",
                        "Bwd Packets Length Total"]),
    ("pkt_len_mean", ["Packet Length Mean", " Packet Length Mean"]),
    ("pkt_iat_mean", ["Flow IAT Mean", " Flow IAT Mean"]),
    ("syn_to_total_ratio", ["SYN Flag Count", " SYN Flag Count"]),
)


def _norm_label(raw: str) -> FlowLabel:
    raw = (raw or "").strip()
    if raw in _LABEL_MAP:
        return _LABEL_MAP[raw]
    if raw.lower() == "benign":
        return FlowLabel.BENIGN
    # Anything labelled but unknown — best-effort categorise.
    rl = raw.lower()
    if "dos" in rl or "ddos" in rl:
        return FlowLabel.DOS
    if "scan" in rl:
        return FlowLabel.PORTSCAN
    if "patator" in rl or "brute" in rl:
        return FlowLabel.BRUTE_FORCE
    if "infiltrat" in rl or "bot" in rl:
        return FlowLabel.DATA_EXFIL
    return FlowLabel.BENIGN


class CICDatasetLoader:
    def __init__(self, cache_dir: str | Path | None = None,
                 allow_download: bool = False,
                 url: str = _DEFAULT_URL):
        self.cache_dir = Path(cache_dir or _DEFAULT_CACHE)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.allow_download = allow_download
        self.url = url

    def cached_path(self) -> Path:
        return self.cache_dir / "cicids2018-friday-ddos.csv"

    def ensure_local(self) -> Path | None:
        path = self.cached_path()
        if path.exists() and path.stat().st_size > 0:
            return path
        if not self.allow_download:
            return None
        if os.environ.get("RLIDS_ALLOW_DOWNLOAD", "0") != "1":
            return None
        try:
            urllib.request.urlretrieve(self.url, path)
        except Exception:
            return None
        return path if path.exists() else None

    def load_flows(self, max_rows: int | None = 5000) -> list[CICFlow]:
        path = self.ensure_local()
        if path is None:
            return []
        df = pd.read_csv(path, low_memory=False, nrows=max_rows)
        df.columns = [c.strip() for c in df.columns]
        # Resolve which columns to use.
        col_idx: dict[str, str] = {}
        for feat, candidates in _COLUMN_PREFERENCES:
            for c in candidates:
                key = c.strip()
                if key in df.columns:
                    col_idx[feat] = key
                    break
        if len(col_idx) < 6:
            return []
        label_col = next(
            (c for c in df.columns if c.strip().lower() == "label"), None)
        if label_col is None:
            return []
        out: list[CICFlow] = []
        for _, row in df.iterrows():
            try:
                features = np.array([
                    float(row[col_idx[name]]) if name in col_idx else 0.0
                    for name in FEATURE_NAMES
                ], dtype=np.float32)
            except (KeyError, ValueError, TypeError):
                continue
            if not np.all(np.isfinite(features)):
                continue
            raw_lbl = str(row[label_col]).strip()
            label = _norm_label(raw_lbl)
            out.append(CICFlow(features=features, label=label,
                               raw_label=raw_lbl))
        return out

    def to_synthetic_flows(self, max_rows: int | None = 5000
                           ) -> list[SyntheticFlow]:
        """Convert CIC flows into the synthetic-flow shape used by the env."""
        return [SyntheticFlow(features=f.features, label=f.label)
                for f in self.load_flows(max_rows=max_rows)]
