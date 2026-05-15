"""Cooperative MARL diagnostics for Mini-4 Problem 2.

* :func:`joint_arrival_diagnostic` simulates a stylised 6x6 two-agent task
  where Agent 1 is "fast" (reaches its target by step ``T1``) and Agent 2 is
  "slow" (reaches its target with probability ``p2`` by step ``T2``). Logs
  the per-step *joint-occupancy probability* and the *first joint-arrival
  step*: the metric proposed in the writeup that distinguishes
  good-individual / poor-coordination from neither-agent-learned.

* :func:`igm_counterexample` exhibits a 2x2 joint-action value table whose
  optimal joint action is **not** the Nash equilibrium of individual greedy
  play, hence violates the IGM (Individual-Global-Max) condition that QMIX's
  monotonicity assumes.

References
----------
[1] T. Rashid *et al.*, "QMIX: Monotonic value function factorisation for
    deep multi-agent reinforcement learning," in *ICML*, 2018.
[2] K. Son *et al.*, "QTRAN: Learning to factorize with transformation for
    cooperative multi-agent reinforcement learning," in *ICML*, 2019.
[3] J. Foerster *et al.*, "Counterfactual multi-agent policy gradients," in
    *AAAI*, 2018.
"""
from __future__ import annotations

from typing import Dict

import numpy as np


def joint_arrival_diagnostic(
    n_episodes: int = 5_000,
    horizon: int = 30,
    p1: float = 1.0, T1: int = 10,
    p2: float = 0.6, T2: int = 25,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Simulate three failure modes on a synthetic 6x6 task.

    Each agent is modelled by a Bernoulli "arrived-by-step-t?" CDF; this is a
    stylised stand-in for a navigating policy. We compute, per step, the
    probability that *both* agents have arrived (= the only condition that
    yields :math:`r_t = 10`). The earliest such step is the *joint-arrival
    step* metric.
    """
    rng = np.random.default_rng(seed)
    regimes = {
        "good_indiv_bad_coord": dict(p1=p1, T1=T1, p2=p2, T2=T2),
        "neither_learned":       dict(p1=0.2, T1=horizon, p2=0.2, T2=horizon),
        "fully_coordinated":     dict(p1=1.0, T1=10, p2=1.0, T2=10),
    }
    out: Dict[str, np.ndarray] = {}
    for name, cfg in regimes.items():
        joint_prob = np.zeros(horizon + 1, dtype=np.float64)
        first_joint = np.zeros(n_episodes, dtype=np.int32)
        for ep in range(n_episodes):
            arrived1 = rng.random() < cfg["p1"]
            arrived2 = rng.random() < cfg["p2"]
            t1 = cfg["T1"] if arrived1 else horizon + 1
            t2 = cfg["T2"] if arrived2 else horizon + 1
            t_joint = max(t1, t2)
            for t in range(horizon + 1):
                if t >= t_joint:
                    joint_prob[t] += 1.0
            first_joint[ep] = t_joint if t_joint <= horizon else horizon + 1
        joint_prob /= n_episodes
        out[name] = {
            "joint_prob_by_step": joint_prob,
            "first_joint_step": first_joint,
            "individual_arrival_rate_a1": float(cfg["p1"]),
            "individual_arrival_rate_a2": float(cfg["p2"]),
        }
    return out


def igm_counterexample() -> Dict[str, object]:
    """Return a 2x2 joint-action Q-table that violates IGM.

    Layout::

        rows    = Agent 1's action (a1 in {0, 1})
        columns = Agent 2's action (a2 in {0, 1})

    Anti-coordination payoff::

        Q[0, 0] = -2
        Q[0, 1] = 10     # globally optimal joint action
        Q[1, 0] = 10
        Q[1, 1] = -2

    Per-agent local utilities (max over partner's action) are tied at 10,
    so any deterministic per-agent argmax tie-break lands on a diagonal
    of value -2. The optimum lives in the off-diagonals, which a
    monotone factorisation cannot prefer.
    """
    Q = np.array([[-2, 10],
                  [10, -2]], dtype=np.int64)
    u1 = Q.max(axis=1)
    u2 = Q.max(axis=0)
    a1_local = int(np.argmax(u1))
    a2_local = int(np.argmax(u2))
    optimal_joint = np.unravel_index(int(np.argmax(Q)), Q.shape)
    return {
        "Q_table": Q,
        "u1": u1,
        "u2": u2,
        "individual_greedy_joint": (a1_local, a2_local),
        "value_at_individual_greedy": int(Q[a1_local, a2_local]),
        "globally_optimal_joint": optimal_joint,
        "value_at_global_optimum": int(Q[optimal_joint]),
        "violates_IGM": int(Q[a1_local, a2_local]) < int(Q[optimal_joint]),
    }
