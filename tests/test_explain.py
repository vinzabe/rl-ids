import numpy as np

from rlids.env import Action
from rlids.llm_explain import ActionExplanation, LLMExplainer


def test_no_llm_uses_heuristic():
    obs = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.float32)
    e = LLMExplainer(llm=None).explain(obs, Action.IGNORE)
    assert e.used_llm is False
    assert e.action == Action.IGNORE


def test_heuristic_marks_portscan_as_high():
    obs = np.array([0.5, 1, 0, 60, 0, 60, 0.1, 0.9], dtype=np.float32)
    e = LLMExplainer(llm=None).explain(obs, Action.BLOCK)
    assert e.risk == "high"


def test_llm_path_uses_response():
    class Fake:
        def chat_simple(self, prompt, **kw):
            return ('{"risk": "high", '
                    '"explanation": "SYN-heavy short flow looks like a scan"}')
    obs = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.float32)
    e = LLMExplainer(llm=Fake()).explain(obs, Action.ALERT,
                                         qvalues=np.array([0.1, 0.5, 0.4]))
    assert e.used_llm
    assert e.risk == "high"
    assert "scan" in e.explanation.lower()


def test_llm_invalid_risk_normalised():
    class Fake:
        def chat_simple(self, prompt, **kw):
            return '{"risk": "armageddon", "explanation": "x"}'
    obs = np.zeros(8, dtype=np.float32)
    e = LLMExplainer(llm=Fake()).explain(obs, Action.IGNORE)
    assert e.risk == "unknown"


def test_llm_unparseable_falls_back_to_heuristic():
    class Fake:
        def chat_simple(self, prompt, **kw):
            return "I refuse"
    obs = np.zeros(8, dtype=np.float32)
    e = LLMExplainer(llm=Fake()).explain(obs, Action.IGNORE)
    assert e.used_llm is False


def test_llm_exception_falls_back_to_heuristic():
    class Boom:
        def chat_simple(self, *a, **kw):
            raise RuntimeError("network")
    obs = np.zeros(8, dtype=np.float32)
    e = LLMExplainer(llm=Boom()).explain(obs, Action.IGNORE)
    assert e.used_llm is False
    assert "fallback" in e.explanation.lower()


def test_to_dict_serialises():
    e = ActionExplanation(action=Action.BLOCK, explanation="x",
                          risk="medium", used_llm=False)
    d = e.to_dict()
    assert d["action"] == "BLOCK"
    assert d["risk"] == "medium"
