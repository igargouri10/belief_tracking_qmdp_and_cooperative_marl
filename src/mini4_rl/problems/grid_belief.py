"""5x5 grid + Bayesian belief tracker for the Mini-4 Problem 1 drone task.

The drone position is exact; the survivor location :math:`s^* \\in S` is unknown
and the drone keeps a categorical belief :math:`b_t \\in \\Delta(S)`. At each
step the observation is binary,

.. math::
    \\Pr(o = 1 \\,|\\, x_t = s^*) = p_{\\mathrm{hit}},\\quad
    \\Pr(o = 1 \\,|\\, x_t \\neq s^*) = p_{\\mathrm{fp}}.

The Bayesian update for ``o = 1`` at drone position ``x`` is

.. math::
    b_{t+1}(s) \\propto \\bigl[ p_{\\mathrm{hit}} \\mathbb{1}[s = x]
                              + p_{\\mathrm{fp}} \\mathbb{1}[s \\neq x] \\bigr]\\, b_t(s),

and analogously with :math:`(1-p_{\\mathrm{hit}}, 1-p_{\\mathrm{fp}})` for
``o = 0``. The survivor is fixed, so the dynamics step is the identity (no
prediction).

References
----------
[1] L. P. Kaelbling, M. L. Littman, and A. R. Cassandra, "Planning and acting
    in partially observable stochastic domains," *Artificial Intelligence*,
    vol. 101, no. 1-2, pp. 99-134, 1998.
[2] M. L. Littman, A. R. Cassandra, and L. P. Kaelbling, "Learning policies
    for partially observable environments: scaling up," in *ICML*, 1995.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


GRID_SIDE = 5
N_STATES = GRID_SIDE * GRID_SIDE


def state_to_xy(s: int) -> Tuple[int, int]:
    """Convert flat index in [0, 24] to (row, col) with rows / cols in [1, 5]."""
    r, c = divmod(s, GRID_SIDE)
    return r + 1, c + 1


def xy_to_state(rc: Tuple[int, int]) -> int:
    r, c = rc
    return (r - 1) * GRID_SIDE + (c - 1)


@dataclass
class SensorModel:
    """Observation model parameters."""

    p_hit: float = 0.9
    p_fp: float = 0.1


def uniform_belief(n: int = N_STATES) -> np.ndarray:
    return np.full(n, 1.0 / n, dtype=np.float64)


def likelihood(o: int, drone_state: int, n: int, sensor: SensorModel) -> np.ndarray:
    """Per-cell likelihood ``L(s) = Pr(o | s* = s, x = drone_state)``."""
    if o == 1:
        L = np.full(n, sensor.p_fp, dtype=np.float64)
        L[drone_state] = sensor.p_hit
    elif o == 0:
        L = np.full(n, 1.0 - sensor.p_fp, dtype=np.float64)
        L[drone_state] = 1.0 - sensor.p_hit
    else:
        raise ValueError(f"o must be 0 or 1, got {o}")
    return L


def bayes_update(
    b: np.ndarray, o: int, drone_state: int, sensor: SensorModel
) -> np.ndarray:
    """One Bayesian update step. Returns a fresh, normalized belief."""
    L = likelihood(o, drone_state, len(b), sensor)
    bp = L * b
    Z = bp.sum()
    if Z <= 0.0:
        raise ValueError("zero-evidence belief; check inputs")
    return bp / Z


def entropy(b: np.ndarray) -> float:
    """Shannon entropy in nats; safe against zeros."""
    p = b[b > 0]
    return float(-(p * np.log(p)).sum())


# ---------------------------------------------------------------------------
#  Q1.1(a)/(b): closed-form numbers and curves
# ---------------------------------------------------------------------------
def closed_form_first_ping():
    """Q1.1(a): start uniform, drone at (3,3), observe o=1.

    Closed form: :math:`b_1((3,3)) = p_{\\rm hit} / (p_{\\rm hit} + 24 p_{\\rm fp})`,
    and any other cell :math:`s \\neq (3,3)` gets
    :math:`b_1(s) = p_{\\rm fp} / (p_{\\rm hit} + 24 p_{\\rm fp})`.
    """
    sensor = SensorModel()
    b0 = uniform_belief()
    drone = xy_to_state((3, 3))
    b1 = bayes_update(b0, o=1, drone_state=drone, sensor=sensor)
    target_cell = sensor.p_hit / (sensor.p_hit + 24.0 * sensor.p_fp)
    other_cell = sensor.p_fp / (sensor.p_hit + 24.0 * sensor.p_fp)
    return {
        "drone_state": drone,
        "b_target": float(b1[drone]),
        "b_other_one": float(b1[(drone + 1) % N_STATES]),
        "closed_form_target": target_cell,
        "closed_form_other": other_cell,
        "sum": float(b1.sum()),
    }


def repeated_misses_curve(steps: int = 30, sensor: SensorModel | None = None):
    """Q1.1(b): after the initial o=1 at (3,3), feed ``steps`` observations of o=0."""
    sensor = sensor or SensorModel()
    drone = xy_to_state((3, 3))
    b = uniform_belief()
    b = bayes_update(b, o=1, drone_state=drone, sensor=sensor)
    b_target = [float(b[drone])]
    H = [entropy(b)]
    for _ in range(steps):
        b = bayes_update(b, o=0, drone_state=drone, sensor=sensor)
        b_target.append(float(b[drone]))
        H.append(entropy(b))
    return {
        "b_target": np.array(b_target),
        "H": np.array(H),
    }


# ---------------------------------------------------------------------------
#  Q1.2 — QMDP on a bimodal belief
# ---------------------------------------------------------------------------
ACTIONS = {
    "stay":  (0, 0),
    "up":    (-1, 0),
    "down":  (+1, 0),
    "left":  (0, -1),
    "right": (0, +1),
}


def manhattan(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def step_pos(pos: Tuple[int, int], move: Tuple[int, int]) -> Tuple[int, int]:
    """Apply a move with reflective grid boundaries (clip to [1,5])."""
    r = min(GRID_SIDE, max(1, pos[0] + move[0]))
    c = min(GRID_SIDE, max(1, pos[1] + move[1]))
    return r, c


def Q_star_shortest_path(state_xy: Tuple[int, int], action: str,
                         survivor_xy: Tuple[int, int],
                         step_cost: float = 1.0) -> float:
    """Q*(s, a) for the *fully observable* shortest-path MDP.

    With unit step cost and a goal at ``survivor_xy``, the optimal undiscounted
    return is :math:`-\\text{Manhattan}(s', \\text{goal})` after one move.
    """
    next_xy = step_pos(state_xy, ACTIONS[action])
    if next_xy == survivor_xy:
        return 0.0
    return -float(step_cost) - float(manhattan(next_xy, survivor_xy))


def qmdp_action(drone_xy: Tuple[int, int], belief_over_xy: dict) -> Tuple[str, dict]:
    """QMDP rule: a* = argmax_a sum_s b(s) Q*(s, a)."""
    eq = {}
    for a in ACTIONS:
        eq[a] = sum(b * Q_star_shortest_path(drone_xy, a, s_xy)
                    for s_xy, b in belief_over_xy.items())
    a_star = max(eq, key=eq.get)
    return a_star, eq


def belief_aware_value(drone_xy: Tuple[int, int], belief_over_xy: dict) -> dict:
    """Lookahead value of each first move under a simplified belief-aware policy.

    For each candidate first move ``a``, we apply it then run a greedy
    nearest-mode tour. Surrogate for the true POMDP value, sufficient to
    illustrate that QMDP's first move can be suboptimal on a bimodal belief.
    """
    out = {}
    modes = list(belief_over_xy.items())
    for a in ACTIONS:
        next_xy = step_pos(drone_xy, ACTIONS[a])
        remaining = list(modes)
        cost = 1.0
        cur = next_xy
        total_value = 0.0
        for _ in range(len(remaining)):
            j = int(np.argmin([manhattan(cur, m[0]) for m in remaining]))
            tgt, p = remaining.pop(j)
            d = manhattan(cur, tgt)
            cost += d
            total_value += p * (-cost)
            cur = tgt
        out[a] = total_value
    return out


def bimodal_qmdp_failure_demo():
    """Q1.2(a): drone at (1,1); belief uniform over (2,2) and (4,4)."""
    drone = (1, 1)
    belief = {(2, 2): 0.5, (4, 4): 0.5}
    qmdp_a, qmdp_eq = qmdp_action(drone, belief)
    bayes_v = belief_aware_value(drone, belief)
    bayes_a = max(bayes_v, key=bayes_v.get)
    return {
        "drone": drone,
        "belief": belief,
        "qmdp_action": qmdp_a,
        "qmdp_eq": qmdp_eq,
        "belief_aware_action": bayes_a,
        "belief_aware_values": bayes_v,
    }
