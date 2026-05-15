r"""Greedy information-gathering baseline for the Mini-4 drone task.

The agent picks the action whose deterministic next position
*minimises the expected posterior entropy of the survivor belief*
under the predictive distribution over the next observation:

    a_t = argmin_a   E_{o ~ p(o | x_{t+1}^a, b_t)} H(b_{t+1} | o)
                   = sum_o p(o | x', b) * H(bayes_update(b, o, x'))

Once the maximum-a-posteriori belief mass exceeds ``commit_thresh``
the agent switches to greedy shortest-path navigation toward the MAP
cell, recovering the QMDP behavior in the certainty regime. This is a
textbook two-phase information-then-exploit policy (Cassandra, Kaelbling
& Kurien 1996; Roy & Thrun 1999) and is meant as the simplest baseline
that has *some* value of information --- enough to expose QMDP's
myopia without claiming optimality.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

import numpy as np

from ..problems.grid_belief import (
    ACTIONS, N_STATES,
    SensorModel, bayes_update, entropy, likelihood,
    state_to_xy, step_pos, uniform_belief, xy_to_state,
)


def _expected_posterior_entropy(b: np.ndarray, drone_xy: Tuple[int, int],
                                sensor: SensorModel) -> float:
    """E_o[H(b' | o)] under the predictive distribution over o."""
    drone_state = xy_to_state(drone_xy)
    H = 0.0
    for o in (0, 1):
        L = likelihood(o, drone_state, len(b), sensor)
        Z = float((L * b).sum())          # = p(o | b, x)
        if Z <= 0.0:
            continue
        b_post = (L * b) / Z
        H += Z * entropy(b_post)
    return H


def _shortest_path_step(src_xy: Tuple[int, int],
                        tgt_xy: Tuple[int, int]) -> str:
    dr = tgt_xy[0] - src_xy[0]
    dc = tgt_xy[1] - src_xy[1]
    if abs(dr) >= abs(dc):
        return "down" if dr > 0 else ("up" if dr < 0 else "stay")
    return "right" if dc > 0 else "left"


@dataclass
class InfoGatheringAgent:
    sensor: SensorModel = field(default_factory=SensorModel)
    max_steps: int = 60
    commit_thresh: float = 0.85
    seed: int = 0

    def _pick_action(self, drone_xy: Tuple[int, int],
                     b: np.ndarray) -> str:
        # Phase 2: commit if the MAP mass is concentrated enough.
        peak = float(b.max())
        if peak >= self.commit_thresh:
            map_xy = state_to_xy(int(np.argmax(b)))
            return _shortest_path_step(drone_xy, map_xy)
        # Phase 1: greedy expected-posterior-entropy minimisation.
        best_a, best_H = "stay", float("inf")
        for a in ACTIONS:
            x_next = step_pos(drone_xy, ACTIONS[a])
            H = _expected_posterior_entropy(b, x_next, self.sensor)
            if H < best_H:
                best_H, best_a = H, a
        return best_a

    def run_trial(self, *, drone_xy: Tuple[int, int],
                  survivor_xy: Tuple[int, int],
                  initial_belief: np.ndarray | None = None,
                  rng: np.random.Generator | None = None
                  ) -> Dict[str, Any]:
        rng = rng or np.random.default_rng(self.seed)
        b = (initial_belief.copy() if initial_belief is not None
             else uniform_belief())
        steps = 0
        entropies = [entropy(b)]
        path = [drone_xy]
        success = False
        for _ in range(self.max_steps):
            on_target = (drone_xy == survivor_xy)
            p1 = self.sensor.p_hit if on_target else self.sensor.p_fp
            o = int(rng.random() < p1)
            b = bayes_update(b, o=o, drone_state=xy_to_state(drone_xy),
                             sensor=self.sensor)
            entropies.append(entropy(b))
            if drone_xy == survivor_xy:
                success = True
                break
            a = self._pick_action(drone_xy, b)
            drone_xy = step_pos(drone_xy, ACTIONS[a])
            path.append(drone_xy)
            steps += 1
        return {
            "agent": "info_gathering",
            "success": bool(success),
            "steps": int(steps),
            "final_entropy": float(entropies[-1]),
            "entropies": entropies,
            "path": path,
        }
