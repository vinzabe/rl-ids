import numpy as np
import pytest

from rlids.synthetic import (
    FEATURE_NAMES,
    FlowLabel,
    SyntheticFlowGenerator,
)


def test_attack_rate_validation():
    with pytest.raises(ValueError):
        SyntheticFlowGenerator(attack_rate=1.5)


def test_reproducible_seed():
    g1 = SyntheticFlowGenerator(attack_rate=0.5, seed=42)
    g2 = SyntheticFlowGenerator(attack_rate=0.5, seed=42)
    a = g1.stream(20)
    b = g2.stream(20)
    for fa, fb in zip(a, b):
        assert fa.label == fb.label
        np.testing.assert_array_equal(fa.features, fb.features)


def test_pure_benign_stream():
    g = SyntheticFlowGenerator(attack_rate=0.0, seed=0)
    flows = g.stream(50)
    assert all(f.label == FlowLabel.BENIGN for f in flows)


def test_pure_attack_stream():
    g = SyntheticFlowGenerator(attack_rate=1.0, seed=0)
    flows = g.stream(50)
    assert all(f.label.is_attack for f in flows)


def test_features_dimension_consistent():
    g = SyntheticFlowGenerator(attack_rate=0.5, seed=0)
    f = g.next_flow()
    assert f.features.shape == (len(FEATURE_NAMES),)


def test_dos_has_high_pkt_count():
    g = SyntheticFlowGenerator(attack_rate=1.0, seed=1,
                               attack_profiles=(FlowLabel.DOS,))
    flows = g.stream(100)
    pkt_counts = [f.features[1] for f in flows]
    assert np.median(pkt_counts) >= 200


def test_portscan_has_high_syn_low_bytes():
    g = SyntheticFlowGenerator(attack_rate=1.0, seed=2,
                               attack_profiles=(FlowLabel.PORTSCAN,))
    flows = g.stream(100)
    syns = [f.features[7] for f in flows]
    bytes_total = [f.features[3] + f.features[4] for f in flows]
    assert np.mean(syns) > 0.6
    assert np.median(bytes_total) < 500


def test_data_exfil_has_byte_skew():
    g = SyntheticFlowGenerator(attack_rate=1.0, seed=3,
                               attack_profiles=(FlowLabel.DATA_EXFIL,))
    flows = g.stream(100)
    skews = [f.features[3] / max(f.features[4], 1) for f in flows]
    assert np.mean(skews) > 5


def test_label_is_attack_property():
    assert FlowLabel.BENIGN.is_attack is False
    assert FlowLabel.PORTSCAN.is_attack is True
    assert FlowLabel.DOS.is_attack is True


def test_to_dict_includes_named_features():
    g = SyntheticFlowGenerator(seed=0)
    f = g.next_flow()
    d = f.to_dict()
    for n in FEATURE_NAMES:
        assert n in d
    assert "label" in d
