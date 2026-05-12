"""CLI entrypoint."""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from .agents import (
    DQNAgent,
    HeuristicAgent,
    QLearningAgent,
    RandomAgent,
)
from .env import IDSEnv
from .metrics import MetricsTracker
from .synthetic import SyntheticFlowGenerator


def _build_agent(name: str, env: IDSEnv, seed: int):
    if name == "random":
        return RandomAgent(seed=seed)
    if name == "heuristic":
        return HeuristicAgent()
    if name == "qlearn":
        return QLearningAgent(n_features=env.n_features,
                              n_actions=env.n_actions, seed=seed)
    if name == "dqn":
        return DQNAgent(n_features=env.n_features,
                        n_actions=env.n_actions, seed=seed)
    raise ValueError(f"unknown agent: {name}")


def run(args) -> int:
    gen = SyntheticFlowGenerator(attack_rate=args.attack_rate,
                                 seed=args.seed)
    env = IDSEnv(generator=gen, episode_length=args.steps, seed=args.seed)
    agent = _build_agent(args.agent, env, seed=args.seed)
    tracker = MetricsTracker()
    obs = env.reset()
    for ep in range(args.episodes):
        for _ in range(args.steps):
            action = agent.act(obs)
            res = env.step(action)
            agent.learn(obs, action, res.reward,
                        None if res.done else res.obs, res.done)
            tracker.record(action, res.info, res.reward)
            obs = res.obs
            if res.done:
                obs = env.reset()
                break
    summary = tracker.summary.to_dict()
    summary["agent"] = args.agent
    summary["episodes"] = args.episodes
    summary["attack_rate"] = args.attack_rate
    json.dump(summary, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="rlids")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("evaluate")
    p.add_argument("--agent", choices=("random", "heuristic", "qlearn",
                                        "dqn"), default="heuristic")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--attack-rate", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=run)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
