"""LLM-based explanation of a single action.

Given a feature vector, an action, and (optionally) the agent's
Q-values, ask the model to produce a 1-paragraph natural-language
justification an analyst can read in their alert console. We **do
not** let the LLM change the action — it only explains.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from .env import Action
from .synthetic import FEATURE_NAMES


@dataclass
class ActionExplanation:
    action: Action
    explanation: str
    risk: str = "unknown"        # "low" / "medium" / "high"
    raw_response: str = ""
    used_llm: bool = False

    def to_dict(self) -> dict:
        return {
            "action": self.action.name,
            "explanation": self.explanation,
            "risk": self.risk,
            "used_llm": self.used_llm,
        }


_VALID_RISK = {"low", "medium", "high", "unknown"}


class LLMExplainer:
    PROMPT = (
        "You are a SOC tier-1 analyst writing a 1-paragraph "
        "explanation of why an automated IDS chose action "
        "{action} on a network flow with these features:\n"
        "{features}\n"
        "Q-values for [IGNORE, ALERT, BLOCK]: {qvals}.\n"
        "Reply STRICTLY as JSON: "
        '{{"risk": "<low|medium|high>", "explanation": "<one paragraph>"}}.'
    )

    def __init__(self, llm: Any = None, model: str = "glm-5.1"):
        self.llm = llm
        self.model = model

    def explain(self, obs: np.ndarray, action: int | Action,
                qvalues: np.ndarray | None = None) -> ActionExplanation:
        action = Action(action)
        if self.llm is None:
            return self._heuristic(obs, action)
        feature_dict = {n: float(obs[i])
                        for i, n in enumerate(FEATURE_NAMES)}
        prompt = self.PROMPT.format(
            action=action.name,
            features=json.dumps(feature_dict, indent=2),
            qvals=(qvalues.tolist() if qvalues is not None else "n/a"),
        )
        try:
            if hasattr(self.llm, "chat_simple"):
                raw = self.llm.chat_simple(prompt, temperature=0.0,
                                           max_tokens=300)
            else:
                raw = str(self.llm(prompt))
        except Exception as exc:
            return self._heuristic(obs, action,
                                   note=f"llm error fallback: {exc!r}")
        # Parse JSON.
        import re
        m = re.search(r"\{.*?\}", raw, re.DOTALL)
        if not m:
            return self._heuristic(obs, action,
                                   note="llm response unparseable")
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return self._heuristic(obs, action,
                                   note="llm json invalid")
        risk = str(obj.get("risk", "unknown")).strip().lower()
        if risk not in _VALID_RISK:
            risk = "unknown"
        explanation = str(obj.get("explanation", ""))[:600] or \
            "(no explanation provided)"
        return ActionExplanation(
            action=action, explanation=explanation, risk=risk,
            raw_response=raw[:600], used_llm=True)

    def _heuristic(self, obs: np.ndarray, action: Action,
                   note: str = "") -> ActionExplanation:
        # Deterministic fallback so the system stays useful when offline.
        risk = "low"
        if obs[7] >= 0.5 and (obs[3] + obs[4]) < 200:
            risk = "high"
        elif obs[1] >= 200 and obs[2] < 5:
            risk = "high"
        elif obs[3] > obs[4] * 5 and obs[3] > 50_000:
            risk = "medium"
        text = (f"Action {action.name} chosen by deterministic fallback "
                f"explainer ({note or 'no LLM'}). Top features: "
                f"syn={obs[7]:.2f}, fwd_pkt={obs[1]:.0f}, "
                f"fwd_byte={obs[3]:.0f}, bwd_byte={obs[4]:.0f}.")
        return ActionExplanation(action=action, explanation=text,
                                 risk=risk, used_llm=False)
