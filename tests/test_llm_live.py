"""LLM_LIVE: 5 tests; share 2 LLM round-trips via class-level cache."""
from __future__ import annotations

import os

import numpy as np
import pytest

from rlids.env import Action
from rlids.llm_explain import ActionExplanation, LLMExplainer

LIVE = os.environ.get("LLM_LIVE", "0") == "1"
pytestmark = pytest.mark.skipif(not LIVE, reason="LLM_LIVE not set")


# A clearly-malicious portscan-like flow.
_ATTACK_OBS = np.array(
    [0.5, 1, 0, 60, 0, 60, 0.05, 0.95], dtype=np.float32)

# A clearly-benign flow.
_BENIGN_OBS = np.array(
    [5, 8, 8, 6400, 6400, 800, 0.3, 0.05], dtype=np.float32)


class _LiveCache:
    _llm = None
    _explain_attack = None
    _explain_benign = None

    @classmethod
    def llm(cls):
        if cls._llm is None:
            from rlids.llm_client import LLMClient
            cls._llm = LLMClient(timeout=180.0)
        return cls._llm

    @classmethod
    def explain_attack(cls):
        if cls._explain_attack is None:
            cls._explain_attack = LLMExplainer(llm=cls.llm()).explain(
                _ATTACK_OBS, Action.BLOCK,
                qvalues=np.array([-2.0, 0.5, 3.5]))
        return cls._explain_attack

    @classmethod
    def explain_benign(cls):
        if cls._explain_benign is None:
            cls._explain_benign = LLMExplainer(llm=cls.llm()).explain(
                _BENIGN_OBS, Action.IGNORE,
                qvalues=np.array([1.0, -1.0, -3.0]))
        return cls._explain_benign


def test_live_explain_attack_uses_llm():
    e = _LiveCache.explain_attack()
    assert e.used_llm
    assert e.action == Action.BLOCK


def test_live_explain_attack_marks_high_risk():
    """A SYN-heavy short flow should be tagged at least medium."""
    e = _LiveCache.explain_attack()
    # We accept medium too — the model can be conservative.
    assert e.risk in {"medium", "high"}


def test_live_explain_benign_low_risk():
    e = _LiveCache.explain_benign()
    assert e.used_llm
    assert e.risk in {"low", "medium", "unknown"}


def test_live_explanations_are_human_readable():
    e_attack = _LiveCache.explain_attack()
    e_benign = _LiveCache.explain_benign()
    assert len(e_attack.explanation) > 20
    assert len(e_benign.explanation) > 20


def test_live_explanations_dict_serialisable():
    e = _LiveCache.explain_attack()
    d = e.to_dict()
    import json
    assert json.dumps(d)
    assert d["action"] == "BLOCK"
