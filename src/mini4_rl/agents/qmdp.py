r"""Sequential QMDP agent (Littman, Cassandra, and Kaelbling 1995).

QMDP picks the action that maximizes the belief-weighted MDP-Q value:

    a_t = argmax_a sum_s b_t(s) Q*(x_t, a; s),

where Q* is the fully-observable shortest-path value. The agent is
deliberately myopic: it has zero value of information, so it never
takes an action whose only purpose is to refine the belief.

This sequential wrapper around the existing ``qmdp_action`` /
``Q_star_shortest_path`` code drives a multi-step trial: at each step
it (a) takes a QMDP action, (b) observes a noisy ping, (c) updates
the belief by exact discrete Bayes (Kaelbling, Littman, Cassandra
1998), and (d) terminates when it visits the survivor cell or hits
the per-trial step cap.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import numpy as np

from ..problems.grid_belief import (
    ACTIONS, GRID_SIDE, N_STATES,
    SensorModel, bayes_update, entropy,
    qmdp_action, state_to_xy, step_pos,
    uniform_belief, xy_to_state,
)


def _belief_over_xy(b: np.ndarray) -> Dict[Tuple[int, int], float]:
    out: Dict[Tuple[int, int], float] = {}
    for i, p in enumerate(b):
        if p > 0.0:
            out[state_to_xy(i)] = float(p)
    return out


def _argmax_belief_xy(b: np.ndarray) -> Tuple[int, int]:
    return state_to_xy(int(np.argmax(b)))


@dataclass
class QMDPSequentialAgent:
    sensor: SensorModel = field(default_factory=SensorModel)
    max_steps: int = 60
    success_threshold: int = 1     # success := drone visits survivor cell
    seed: int = 0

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
            # Observation under the *true* survivor location.
            on_target = (drone_xy == survivor_xy)
            p1 = self.sensor.p_hit if on_target else self.sensor.p_fp
            o = int(rng.random() < p1)
            b = bayes_update(b, o=o, drone_state=xy_to_state(drone_xy),
                             sensor=self.sensor)
            entropies.append(entropy(b))
            if drone_xy == survivor_xy:
                success = True
                break
            # QMDP plans against the belief argmax mode (the operator
            # in qmdp_action expects a dict of (xy -> prob)).
            a, _ = qmdp_action(drone_xy, _belief_over_xy(b))
            drone_xy = step_pos(drone_xy, ACTIONS[a])
            path.append(drone_xy)
            steps += 1
        return {
            "agent": "qmdp",
            "success": bool(success),
            "steps": int(steps),
            "final_entropy": float(entropies[-1]),
            "entropies": entropies,
            "path": path,
        }
