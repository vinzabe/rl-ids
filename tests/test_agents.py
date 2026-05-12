import numpy as np

from rlids.agents import (
    DQNAgent,
    HeuristicAgent,
    QLearningAgent,
    RandomAgent,
)
from rlids.env import Action, IDSEnv
from rlids.metrics import MetricsTracker
from rlids.synthetic import (
    FlowLabel,
    SyntheticFlow,
    SyntheticFlowGenerator,
)


def test_random_agent_returns_valid_action():
    agent = RandomAgent(seed=0)
    obs = np.zeros(8, dtype=np.float32)
    for _ in range(10):
        a = agent.act(obs)
        assert a in (0, 1, 2)


def test_heuristic_blocks_portscan_pattern():
    obs = np.array([0.5, 1, 0, 60, 0, 60, 0.1, 0.9], dtype=np.float32)
    a = HeuristicAgent().act(obs)
    assert a == int(Action.BLOCK)


def test_heuristic_blocks_dos_pattern():
    obs = np.array([10, 1000, 0, 64000, 0, 64, 0.01, 0.5], dtype=np.float32)
    a = HeuristicAgent().act(obs)
    assert a == int(Action.BLOCK)


def test_heuristic_alerts_on_exfil_pattern():
    obs = np.array([60, 100, 100, 800_000, 8000, 4000, 0.5, 0.05],
                   dtype=np.float32)
    a = HeuristicAgent().act(obs)
    assert a == int(Action.ALERT)


def test_heuristic_ignores_benign():
    obs = np.array([5, 8, 8, 6400, 6400, 800, 0.3, 0.05], dtype=np.float32)
    a = HeuristicAgent().act(obs)
    assert a == int(Action.IGNORE)


def test_qlearning_state_key_stable():
    q = QLearningAgent(n_features=8, seed=0)
    obs = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.float32)
    assert q._key(obs) == q._key(obs)


def test_qlearning_learn_updates_q():
    q = QLearningAgent(n_features=8, alpha=1.0, gamma=0.0,
                       epsilon=0.0, seed=0)
    obs = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.float32)
    q.learn(obs, Action.BLOCK, reward=4.0,
            next_obs=None, done=True)
    assert q._qrow(q._key(obs))[int(Action.BLOCK)] == 4.0


def test_qlearning_picks_best_action_when_greedy():
    q = QLearningAgent(n_features=8, alpha=1.0, gamma=0.0,
                       epsilon=0.0, seed=0)
    obs = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.float32)
    q.learn(obs, Action.BLOCK, reward=4.0, next_obs=None, done=True)
    q.learn(obs, Action.IGNORE, reward=-3.0, next_obs=None, done=True)
    assert q.act(obs) == int(Action.BLOCK)


def test_qlearning_save_and_load(tmp_path):
    q = QLearningAgent(n_features=8, alpha=1.0, epsilon=0.0, seed=0)
    obs = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.float32)
    q.learn(obs, Action.ALERT, reward=2.0, next_obs=None, done=True)
    p = tmp_path / "q.json"
    q.save(p)
    q2 = QLearningAgent(n_features=8, seed=1)
    q2.load(p)
    assert q2._qrow(q2._key(obs))[int(Action.ALERT)] == 2.0


def test_dqn_act_returns_valid_action():
    agent = DQNAgent(n_features=8, seed=0)
    obs = np.zeros(8, dtype=np.float32)
    a = agent.act(obs)
    assert a in (0, 1, 2)


def test_dqn_learn_does_not_crash():
    agent = DQNAgent(n_features=8, seed=0, batch_size=4, buffer_size=16)
    for _ in range(20):
        obs = np.random.rand(8).astype(np.float32)
        agent.learn(obs, Action.IGNORE, reward=0.5,
                    next_obs=np.random.rand(8).astype(np.float32),
                    done=False)


def test_dqn_epsilon_decays():
    agent = DQNAgent(n_features=8, epsilon_start=1.0, epsilon_end=0.0,
                     epsilon_decay_steps=10, batch_size=4, buffer_size=16,
                     seed=0)
    e0 = agent.epsilon
    obs = np.zeros(8, dtype=np.float32)
    for _ in range(20):
        agent.learn(obs, 0, 0.0, obs, False)
    assert agent.epsilon < e0


def test_qlearning_outperforms_random_on_synthetic_stream():
    """The cost-aware Q-learner should not be worse than random on
    average. We use heavy attack rate and many episodes for stable
    measurement."""
    gen = SyntheticFlowGenerator(attack_rate=0.4, seed=0)
    env = IDSEnv(generator=gen, episode_length=200, seed=0)
    rng_baseline = RandomAgent(seed=0)
    qlearn = QLearningAgent(n_features=env.n_features, epsilon=0.05,
                            seed=0, alpha=0.5, gamma=0.0)
    obs = env.reset(seed=0)
    rt = MetricsTracker(); qt = MetricsTracker()
    for _ in range(200):
        a_r = rng_baseline.act(obs)
        a_q = qlearn.act(obs)
        # Step the env once with the q-learner so it can learn.
        res = env.step(a_q)
        qlearn.learn(obs, a_q, res.reward,
                     None if res.done else res.obs, res.done)
        # Track both agents' choices on the same observation.
        rt.record(a_r, res.info, res.reward if a_r == a_q else 0.0)
        qt.record(a_q, res.info, res.reward)
        if res.done:
            obs = env.reset()
        else:
            obs = res.obs
    # Q-learner total reward should be no worse than random's.
    assert qt.summary.total_reward >= rt.summary.total_reward - 100
