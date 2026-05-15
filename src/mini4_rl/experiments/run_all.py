"""End-to-end experiment driver for Mini-4 (writeup-supporting demos).

Produces every figure consumed by ``docs/report/report.tex`` and a
``data/results.json`` summary. Mini-4 explicitly says "No implementation is
required"; the demos here only *back up* claims in the writeup with
verifiable numerical checks.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mini4_rl.problems.grid_belief import (
    SensorModel,
    bayes_update,
    bimodal_qmdp_failure_demo,
    closed_form_first_ping,
    entropy,
    repeated_misses_curve,
    uniform_belief,
    xy_to_state,
    N_STATES,
)
from mini4_rl.problems.marl_demo import (
    igm_counterexample,
    joint_arrival_diagnostic,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
FIG_DIR = REPO_ROOT / "docs" / "report" / "figures"
DATA_DIR = REPO_ROOT / "data"
FIG_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _saveplot(fig, name: str) -> None:
    out = FIG_DIR / f"{name}.pdf"
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}")


def run_problem1(results: Dict) -> None:
    print("\n=== Problem 1 — Belief tracking and QMDP ===")

    cf = closed_form_first_ping()
    print(f"  b_1((3,3)) = {cf['b_target']:.6f}, "
          f"closed form = {cf['closed_form_target']:.6f}")
    print(f"  b_1(other) = {cf['b_other_one']:.6f}, "
          f"closed form = {cf['closed_form_other']:.6f}")
    results["problem1_q1a"] = cf

    misses = repeated_misses_curve(steps=30)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    axes[0].plot(misses["b_target"], "o-", lw=1.5, ms=4)
    axes[0].set_xlabel("step (0 = after the first ping)")
    axes[0].set_ylabel(r"$b_t((3,3))$")
    axes[0].set_title("belief at the drone's cell")
    axes[0].grid(alpha=0.3)
    axes[1].plot(misses["H"], "o-", lw=1.5, ms=4, color="C1")
    axes[1].set_xlabel("step")
    axes[1].set_ylabel(r"$H(b_t)$ (nats)")
    axes[1].set_title("belief entropy")
    axes[1].grid(alpha=0.3)
    _saveplot(fig, "p1_repeated_misses")
    results["problem1_q1b"] = {
        "b_target_after_one_ping":  float(misses["b_target"][0]),
        "b_target_after_5_misses":  float(misses["b_target"][5]),
        "b_target_after_10_misses": float(misses["b_target"][10]),
        "b_target_after_30_misses": float(misses["b_target"][30]),
        "entropy_after_one_ping":   float(misses["H"][0]),
        "entropy_after_30_misses":  float(misses["H"][30]),
    }

    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    grid = [(0.9, 0.1), (0.95, 0.05), (0.7, 0.3), (0.55, 0.45)]
    for p_hit, p_fp in grid:
        out = repeated_misses_curve(steps=30, sensor=SensorModel(p_hit, p_fp))
        ax.plot(out["b_target"], lw=1.4,
                label=fr"$p_h={p_hit}$, $p_{{fp}}={p_fp}$")
    ax.axhline(1.0 / N_STATES, color="k", ls=":", lw=0.8,
               label=r"uniform = 1/25")
    ax.set_xlabel("step (0 = after the first ping)")
    ax.set_ylabel(r"$b_t((3,3))$")
    ax.set_title("asymmetry of the per-step likelihood ratio")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    _saveplot(fig, "p1_asymmetry_sweep")

    failure = bimodal_qmdp_failure_demo()
    print(f"  QMDP greedy action on bimodal belief: {failure['qmdp_action']}")
    print(f"  Belief-aware preferred action:        {failure['belief_aware_action']}")
    results["problem1_q2a"] = {
        "drone": failure["drone"],
        "belief": {f"{k}": float(v) for k, v in failure["belief"].items()},
        "qmdp_action": failure["qmdp_action"],
        "qmdp_eq": {k: float(v) for k, v in failure["qmdp_eq"].items()},
        "belief_aware_action": failure["belief_aware_action"],
        "belief_aware_values": {k: float(v) for k, v in failure["belief_aware_values"].items()},
    }

    sensor = SensorModel()
    rng = np.random.default_rng(7)
    H_trace = []
    actions = []
    drone_xy_trace = []
    drone_xy = (1, 1)
    survivor_xy = (4, 4)
    survivor_state = xy_to_state(survivor_xy)
    b = uniform_belief()
    b[:] = 0.0
    b[xy_to_state((2, 2))] = 0.5
    b[xy_to_state((4, 4))] = 0.5
    H_trace.append(entropy(b))
    actions.append("init")
    drone_xy_trace.append(drone_xy)
    from mini4_rl.problems.grid_belief import ACTIONS, step_pos
    for t, move in enumerate(["right", "down", "left", "up", "right", "down",
                              "left", "up", "right", "down"]):
        drone_xy = step_pos(drone_xy, ACTIONS[move])
        drone_state = xy_to_state(drone_xy)
        true_o_prob = sensor.p_hit if drone_state == survivor_state else sensor.p_fp
        o = int(rng.random() < true_o_prob)
        b = bayes_update(b, o=o, drone_state=drone_state, sensor=sensor)
        H_trace.append(entropy(b))
        actions.append(move)
        drone_xy_trace.append(drone_xy)
    fig, ax = plt.subplots(figsize=(5.5, 3))
    ax.plot(H_trace, "o-", lw=1.4, ms=4)
    ax.set_xticks(range(len(actions)))
    ax.set_xticklabels(actions, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(r"$H(b_t)$ (nats)")
    ax.set_title("entropy stays high while the drone oscillates")
    ax.grid(alpha=0.3)
    _saveplot(fig, "p1_qmdp_entropy_pattern")
    results["problem1_q2b"] = {
        "H_trace": [float(h) for h in H_trace],
        "actions": actions,
        "drone_trace": drone_xy_trace,
    }


def run_problem2(results: Dict) -> None:
    print("\n=== Problem 2 — Cooperative MARL credit + IGM/QMIX ===")

    diag = joint_arrival_diagnostic()
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for name, color in [("good_indiv_bad_coord", "C0"),
                        ("neither_learned", "C1"),
                        ("fully_coordinated", "C2")]:
        ax.plot(diag[name]["joint_prob_by_step"], lw=1.5, color=color, label=name)
    ax.set_xlabel("step in episode")
    ax.set_ylabel(r"$\Pr(\text{both at target by step } t)$")
    ax.set_title("joint-arrival probability disambiguates failure modes")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _saveplot(fig, "p2_joint_arrival_curves")

    fig, ax = plt.subplots(figsize=(6, 3.2))
    bins = np.arange(0, 32) - 0.5
    for name, color in [("good_indiv_bad_coord", "C0"),
                        ("neither_learned", "C1"),
                        ("fully_coordinated", "C2")]:
        ax.hist(diag[name]["first_joint_step"], bins=bins, alpha=0.4,
                label=name, color=color)
    ax.set_xlabel("first joint-arrival step")
    ax.set_ylabel("episodes")
    ax.set_title("distribution of first joint-arrival step")
    ax.legend(fontsize=8)
    _saveplot(fig, "p2_first_joint_step_hist")
    results["problem2_q1b"] = {
        name: {
            "mean_first_joint_step": float(np.mean(d["first_joint_step"])),
            "median_first_joint_step": float(np.median(d["first_joint_step"])),
            "fraction_arrived_by_step_15": float(d["joint_prob_by_step"][15]),
            "fraction_arrived_by_step_30": float(d["joint_prob_by_step"][30]),
        }
        for name, d in diag.items()
    }

    igm = igm_counterexample()
    Q = igm["Q_table"]
    print(f"  Q table:\n{Q}")
    print(f"  individual-greedy joint = {igm['individual_greedy_joint']}, "
          f"value = {igm['value_at_individual_greedy']}")
    print(f"  globally optimal joint = {igm['globally_optimal_joint']}, "
          f"value = {igm['value_at_global_optimum']}")
    print(f"  violates IGM: {igm['violates_IGM']}")
    fig, ax = plt.subplots(figsize=(4, 3))
    im = ax.imshow(Q, cmap="RdBu_r", vmin=-12, vmax=12)
    for i in range(Q.shape[0]):
        for j in range(Q.shape[1]):
            ax.text(j, i, str(int(Q[i, j])), ha="center", va="center", fontsize=14)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels([r"$a_2 = 0$", r"$a_2 = 1$"])
    ax.set_yticklabels([r"$a_1 = 0$", r"$a_1 = 1$"])
    ax.set_title("Q-table that violates IGM (anti-coordination)")
    plt.colorbar(im, ax=ax, shrink=0.7)
    _saveplot(fig, "p2_igm_counterexample")
    results["problem2_q2"] = {
        "Q_table":                   Q.tolist(),
        "u1":                        igm["u1"].tolist(),
        "u2":                        igm["u2"].tolist(),
        "individual_greedy_joint":   list(igm["individual_greedy_joint"]),
        "value_at_individual_greedy": igm["value_at_individual_greedy"],
        "globally_optimal_joint":    list(igm["globally_optimal_joint"]),
        "value_at_global_optimum":   igm["value_at_global_optimum"],
        "violates_IGM":              bool(igm["violates_IGM"]),
    }


def main() -> None:
    print("mini4 — running all demos")
    results: Dict = {}
    run_problem1(results)
    run_problem2(results)
    out = DATA_DIR / "results.json"
    with open(out, "w") as fh:
        json.dump(results, fh, indent=2, default=lambda x: float(x) if hasattr(x, "item") else str(x))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
