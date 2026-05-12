import numpy as np
import pytest

from rlids.env import Action, IDSEnv
from rlids.synthetic import FlowLabel, SyntheticFlow, SyntheticFlowGenerator


def _flow(label, features=None):
    if features is None:
        features = np.zeros(8, dtype=np.float32)
    return SyntheticFlow(features=features.astype(np.float32), label=label)


def test_reset_returns_observation():
    env = IDSEnv(generator=SyntheticFlowGenerator(seed=0),
                 episode_length=5)
    obs = env.reset()
    assert obs.shape == (env.n_features,)


def test_step_returns_step_result():
    env = IDSEnv(generator=SyntheticFlowGenerator(seed=0),
                 episode_length=5)
    env.reset()
    res = env.step(Action.IGNORE)
    assert hasattr(res, "obs")
    assert hasattr(res, "reward")
    assert hasattr(res, "done")
    assert hasattr(res, "info")


def test_step_without_reset_raises():
    env = IDSEnv(generator=SyntheticFlowGenerator(seed=0),
                 episode_length=5)
    with pytest.raises(RuntimeError):
        env.step(Action.IGNORE)


def test_episode_terminates_after_n_steps():
    env = IDSEnv(generator=SyntheticFlowGenerator(seed=0),
                 episode_length=3)
    env.reset()
    rewards = []
    for _ in range(5):
        res = env.step(Action.IGNORE)
        rewards.append(res.reward)
        if res.done:
            break
    assert res.done
    assert len(rewards) == 3


def test_reward_for_benign_ignore_is_positive():
    flows = [_flow(FlowLabel.BENIGN)]
    env = IDSEnv(flows=flows, episode_length=1)
    env.reset()
    res = env.step(Action.IGNORE)
    assert res.reward > 0
    assert res.info["is_attack"] is False


def test_reward_for_attack_block_is_max():
    flows = [_flow(FlowLabel.DOS)]
    env = IDSEnv(flows=flows, episode_length=1)
    env.reset()
    res = env.step(Action.BLOCK)
    assert res.reward >= 4.0
    assert res.info["is_attack"] is True


def test_reward_for_benign_block_is_negative():
    flows = [_flow(FlowLabel.BENIGN)]
    env = IDSEnv(flows=flows, episode_length=1)
    env.reset()
    res = env.step(Action.BLOCK)
    assert res.reward < -3.0


def test_reward_for_attack_ignore_is_negative():
    flows = [_flow(FlowLabel.PORTSCAN)]
    env = IDSEnv(flows=flows, episode_length=1)
    env.reset()
    res = env.step(Action.IGNORE)
    assert res.reward < 0


def test_seeded_reset_is_reproducible():
    env1 = IDSEnv(generator=SyntheticFlowGenerator(seed=0),
                  episode_length=5)
    env2 = IDSEnv(generator=SyntheticFlowGenerator(seed=0),
                  episode_length=5)
    o1 = env1.reset(seed=7)
    o2 = env2.reset(seed=7)
    np.testing.assert_array_equal(o1, o2)


def test_action_int_or_enum_accepted():
    env = IDSEnv(flows=[_flow(FlowLabel.BENIGN)], episode_length=1)
    env.reset()
    res = env.step(0)
    assert res.info["action"] == "IGNORE"
