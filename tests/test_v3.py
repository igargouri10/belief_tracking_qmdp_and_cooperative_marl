r"""Smoke + correctness tests for V3 Mini-4 agents."""

from __future__ import annotations

import numpy as np

from mini4_rl.problems.grid_belief import SensorModel, uniform_belief, entropy
from mini4_rl.agents import QMDPSequentialAgent, InfoGatheringAgent


def test_qmdp_terminates_on_perfect_sensor():
    """With p_hit=1, p_fp=0 the belief collapses; QMDP should reach the goal."""
    sensor = SensorModel(p_hit=0.99, p_fp=0.01)
    qmdp = QMDPSequentialAgent(sensor=sensor, max_steps=30)
    rng = np.random.default_rng(0)
    out = qmdp.run_trial(drone_xy=(1, 1), survivor_xy=(3, 3), rng=rng)
    assert out["success"], out


def test_info_terminates_on_perfect_sensor():
    sensor = SensorModel(p_hit=0.99, p_fp=0.01)
    info = InfoGatheringAgent(sensor=sensor, max_steps=30)
    rng = np.random.default_rng(0)
    out = info.run_trial(drone_xy=(1, 1), survivor_xy=(3, 3), rng=rng)
    assert out["success"], out


def test_info_gathering_reduces_entropy():
    """The expected-posterior-entropy step should not increase the running H."""
    sensor = SensorModel(p_hit=0.85, p_fp=0.15)
    info = InfoGatheringAgent(sensor=sensor, max_steps=15)
    rng = np.random.default_rng(0)
    out = info.run_trial(drone_xy=(1, 1), survivor_xy=(4, 4), rng=rng)
    # Final entropy must be no larger than initial (uniform max).
    assert out["entropies"][-1] <= out["entropies"][0] + 1e-9


def test_agents_share_belief_update_contract():
    """Both agents must consume the same belief-update API; just check shapes."""
    sensor = SensorModel(p_hit=0.85, p_fp=0.15)
    rng = np.random.default_rng(7)
    qmdp = QMDPSequentialAgent(sensor=sensor, max_steps=10)
    info = InfoGatheringAgent(sensor=sensor, max_steps=10)
    rQ = qmdp.run_trial(drone_xy=(1, 1), survivor_xy=(4, 4), rng=rng)
    rng = np.random.default_rng(7)
    rI = info.run_trial(drone_xy=(1, 1), survivor_xy=(4, 4), rng=rng)
    assert "entropies" in rQ and "entropies" in rI
    assert isinstance(rQ["success"], bool) and isinstance(rI["success"], bool)
