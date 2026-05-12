from rlids.env import Action
from rlids.metrics import EpisodeSummary, MetricsTracker


def test_metrics_zero_state():
    s = EpisodeSummary()
    assert s.accuracy == 0.0
    assert s.f1 == 0.0
    assert s.fpr == 0.0


def test_tracker_records_tp():
    t = MetricsTracker()
    t.record(Action.BLOCK, {"is_attack": True}, reward=4.0)
    assert t.summary.tp == 1
    assert t.summary.blocked_attacks == 1


def test_tracker_records_fp():
    t = MetricsTracker()
    t.record(Action.BLOCK, {"is_attack": False}, reward=-5.0)
    assert t.summary.fp == 1
    assert t.summary.blocked_benign == 1


def test_tracker_records_tn():
    t = MetricsTracker()
    t.record(Action.IGNORE, {"is_attack": False}, reward=1.0)
    assert t.summary.tn == 1


def test_tracker_records_fn():
    t = MetricsTracker()
    t.record(Action.IGNORE, {"is_attack": True}, reward=-3.0)
    assert t.summary.fn == 1


def test_tracker_alert_on_attack_is_tp_not_block():
    t = MetricsTracker()
    t.record(Action.ALERT, {"is_attack": True}, reward=2.0)
    assert t.summary.tp == 1
    assert t.summary.alerted_attacks == 1
    assert t.summary.blocked_attacks == 0


def test_full_metrics_calculation():
    t = MetricsTracker()
    t.record(Action.BLOCK, {"is_attack": True}, reward=4.0)
    t.record(Action.BLOCK, {"is_attack": True}, reward=4.0)
    t.record(Action.IGNORE, {"is_attack": True}, reward=-3.0)   # FN
    t.record(Action.IGNORE, {"is_attack": False}, reward=1.0)   # TN
    t.record(Action.BLOCK, {"is_attack": False}, reward=-5.0)   # FP
    s = t.summary
    assert s.tp == 2 and s.fn == 1 and s.tn == 1 and s.fp == 1
    assert 0.6 < s.recall < 0.7        # 2 / 3
    assert 0.6 < s.precision < 0.7     # 2 / 3
    assert s.fpr == 0.5                # 1 / 2
    assert s.accuracy == 0.6           # 3 / 5


def test_tracker_to_dict_roundtrip():
    t = MetricsTracker()
    t.record(Action.IGNORE, {"is_attack": False}, reward=1.0)
    d = t.summary.to_dict()
    assert "accuracy" in d
    assert d["steps"] == 1


def test_reset_clears_state():
    t = MetricsTracker()
    t.record(Action.BLOCK, {"is_attack": True}, reward=4.0)
    t.reset()
    assert t.summary.steps == 0
    assert t.summary.tp == 0
