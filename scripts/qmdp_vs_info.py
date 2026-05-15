r"""V3 Mini-4 demo: QMDP vs information-gathering on the 5x5 drone task.

Empirically confirms the V2 analysis: QMDP, being myopic over the MDP-Q,
under-performs an entropy-minimising baseline whenever the belief is
multi-modal or the observations are noisy. This script runs both agents
over a grid of (sensor noise, seed) settings, computes success rate and
mean steps-to-success, and writes a JSON summary plus a comparison
figure.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Tuple

import numpy as np

from mini4_rl.problems.grid_belief import SensorModel, uniform_belief
from mini4_rl.agents import QMDPSequentialAgent, InfoGatheringAgent


def _run_one(noise: float, seed: int, max_steps: int,
             drone_xy: Tuple[int, int], survivor_xy: Tuple[int, int]
             ) -> Dict[str, Any]:
    sensor = SensorModel(p_hit=1.0 - noise, p_fp=noise)
    qmdp = QMDPSequentialAgent(sensor=sensor, max_steps=max_steps, seed=seed)
    info = InfoGatheringAgent(sensor=sensor, max_steps=max_steps, seed=seed)
    rngQ = np.random.default_rng(seed)
    rngI = np.random.default_rng(seed)
    rQ = qmdp.run_trial(drone_xy=drone_xy, survivor_xy=survivor_xy, rng=rngQ)
    rI = info.run_trial(drone_xy=drone_xy, survivor_xy=survivor_xy, rng=rngI)
    return {"qmdp": rQ, "info": rI}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--noises", type=float, nargs="+",
                    default=[0.05, 0.15, 0.25, 0.35])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(20)))
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--drone", type=int, nargs=2, default=[1, 1])
    ap.add_argument("--survivor", type=int, nargs=2, default=[4, 4])
    ap.add_argument("--log", default="data/qmdp/qmdp_vs_info.json")
    ap.add_argument("--fig", default="docs/report/figures/fig_v3_qmdp_vs_info.pdf")
    args = ap.parse_args()

    drone_xy = (args.drone[0], args.drone[1])
    survivor_xy = (args.survivor[0], args.survivor[1])

    summary = {"noises": args.noises, "seeds": args.seeds,
               "max_steps": args.max_steps,
               "drone": drone_xy, "survivor": survivor_xy,
               "rows": []}
    for noise in args.noises:
        succ_q, succ_i, steps_q, steps_i = [], [], [], []
        for seed in args.seeds:
            r = _run_one(noise, seed, args.max_steps, drone_xy, survivor_xy)
            succ_q.append(r["qmdp"]["success"])
            succ_i.append(r["info"]["success"])
            # If the trial failed, count it as max_steps for the steps stat.
            steps_q.append(r["qmdp"]["steps"] if r["qmdp"]["success"]
                           else args.max_steps)
            steps_i.append(r["info"]["steps"] if r["info"]["success"]
                           else args.max_steps)
        summary["rows"].append({
            "noise": noise,
            "qmdp_success_rate":  float(np.mean(succ_q)),
            "info_success_rate":  float(np.mean(succ_i)),
            "qmdp_mean_steps":    float(np.mean(steps_q)),
            "info_mean_steps":    float(np.mean(steps_i)),
            "qmdp_std_steps":     float(np.std(steps_q)),
            "info_std_steps":     float(np.std(steps_i)),
        })
        print("noise=%.2f  QMDP succ=%.2f steps=%.1f | INFO succ=%.2f steps=%.1f"
              % (noise, np.mean(succ_q), np.mean(steps_q),
                 np.mean(succ_i), np.mean(steps_i)))

    if args.log:
        os.makedirs(os.path.dirname(os.path.abspath(args.log)) or ".",
                    exist_ok=True)
        with open(args.log, "w") as fh:
            json.dump(summary, fh, indent=2)
        print("[qmdp_vs_info] wrote", args.log)

    if args.fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rows = summary["rows"]
        noises = [r["noise"] for r in rows]
        os.makedirs(os.path.dirname(os.path.abspath(args.fig)) or ".",
                    exist_ok=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.4))
        ax1.plot(noises, [r["qmdp_success_rate"] for r in rows],
                 "o-", color="tab:orange", label="QMDP")
        ax1.plot(noises, [r["info_success_rate"] for r in rows],
                 "o-", color="tab:blue", label="info-gathering")
        ax1.set_xlabel("sensor noise (= p_fp = 1 - p_hit)")
        ax1.set_ylabel("success rate (over %d seeds)" % len(args.seeds))
        ax1.set_title("Success rate vs noise")
        ax1.set_ylim(-0.02, 1.05)
        ax1.legend(loc="lower left", fontsize=9)
        ax1.grid(True, alpha=0.3)

        ax2.plot(noises, [r["qmdp_mean_steps"] for r in rows],
                 "o-", color="tab:orange", label="QMDP")
        ax2.plot(noises, [r["info_mean_steps"] for r in rows],
                 "o-", color="tab:blue", label="info-gathering")
        ax2.set_xlabel("sensor noise")
        ax2.set_ylabel("mean steps to success (max=%d)" % args.max_steps)
        ax2.set_title("Steps to success vs noise")
        ax2.legend(loc="upper left", fontsize=9)
        ax2.grid(True, alpha=0.3)

        fig.suptitle("V3 Mini-4: empirical confirmation of QMDP myopia")
        fig.tight_layout(); fig.savefig(args.fig, bbox_inches="tight")
        plt.close(fig)
        print("[qmdp_vs_info] wrote", args.fig)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
