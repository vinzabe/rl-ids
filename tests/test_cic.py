import numpy as np
import pandas as pd

from rlids.cic import CICDatasetLoader, _norm_label
from rlids.synthetic import FlowLabel


def test_norm_label_known():
    assert _norm_label("BENIGN") == FlowLabel.BENIGN
    assert _norm_label("DDoS") == FlowLabel.DOS
    assert _norm_label("PortScan") == FlowLabel.PORTSCAN
    assert _norm_label("FTP-Patator") == FlowLabel.BRUTE_FORCE


def test_norm_label_unknown_keyword_buckets():
    assert _norm_label("Some-DoS-Variant") == FlowLabel.DOS
    assert _norm_label("foo-Brute-bar") == FlowLabel.BRUTE_FORCE


def test_norm_label_unknown_defaults_to_benign():
    assert _norm_label("totally-new-class") == FlowLabel.BENIGN


def test_loader_returns_empty_when_offline_and_no_cache(tmp_path):
    loader = CICDatasetLoader(cache_dir=tmp_path, allow_download=False)
    assert loader.load_flows() == []


def test_loader_reads_synthetic_csv(tmp_path):
    # Build a minimal CIC-shape csv that the loader should accept.
    df = pd.DataFrame({
        " Flow Duration": [100, 200],
        " Total Fwd Packets": [10, 20],
        " Total Backward Packets": [5, 8],
        " Total Length of Fwd Packets": [800, 1600],
        " Total Length of Bwd Packets": [400, 800],
        " Packet Length Mean": [80, 80],
        " Flow IAT Mean": [10, 5],
        " SYN Flag Count": [0.1, 0.9],
        " Label": ["BENIGN", "PortScan"],
    })
    out = tmp_path / "cicids2018-friday-ddos.csv"
    df.to_csv(out, index=False)
    loader = CICDatasetLoader(cache_dir=tmp_path, allow_download=False)
    flows = loader.load_flows()
    assert len(flows) == 2
    assert flows[0].label == FlowLabel.BENIGN
    assert flows[1].label == FlowLabel.PORTSCAN
    assert flows[0].features.shape == (8,)


def test_loader_to_synthetic_flows_shape(tmp_path):
    df = pd.DataFrame({
        " Flow Duration": [100],
        " Total Fwd Packets": [10],
        " Total Backward Packets": [5],
        " Total Length of Fwd Packets": [800],
        " Total Length of Bwd Packets": [400],
        " Packet Length Mean": [80],
        " Flow IAT Mean": [10],
        " SYN Flag Count": [0.5],
        " Label": ["BENIGN"],
    })
    out = tmp_path / "cicids2018-friday-ddos.csv"
    df.to_csv(out, index=False)
    loader = CICDatasetLoader(cache_dir=tmp_path, allow_download=False)
    flows = loader.to_synthetic_flows()
    assert len(flows) == 1
    assert flows[0].features.shape == (8,)
    assert flows[0].label == FlowLabel.BENIGN


def test_loader_skips_rows_with_nan(tmp_path):
    df = pd.DataFrame({
        " Flow Duration": [100, float("inf")],
        " Total Fwd Packets": [10, 20],
        " Total Backward Packets": [5, 8],
        " Total Length of Fwd Packets": [800, 1600],
        " Total Length of Bwd Packets": [400, 800],
        " Packet Length Mean": [80, 80],
        " Flow IAT Mean": [10, 5],
        " SYN Flag Count": [0.1, 0.9],
        " Label": ["BENIGN", "BENIGN"],
    })
    out = tmp_path / "cicids2018-friday-ddos.csv"
    df.to_csv(out, index=False)
    loader = CICDatasetLoader(cache_dir=tmp_path, allow_download=False)
    flows = loader.load_flows()
    # Only the finite row survives.
    assert len(flows) == 1
