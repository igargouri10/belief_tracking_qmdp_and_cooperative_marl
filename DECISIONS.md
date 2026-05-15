# V3 Decisions

*Mini-4 repository, EECS 590 Sp26. This file is the artifact V3 grades
under "Final Content": it lists every post-V2 class topic and records,
for each one, whether I implemented it, why, and where to find the
implementation. The intent is transparency, not justification by
volume --- V3 explicitly penalizes "implements everything" as much as
"implements nothing."*

## TL;DR

Mini-4 is the outlier of the four mini-projects in this series. Its
V1 prompt explicitly states *"Choose one. No implementation is
required. We are testing whether you can reason about why an
algorithm breaks, not whether you can run it."* The V2 stance, in
keeping with that contract, was to deliver the analyses (Bayesian
belief math for Problem 1; cooperative-MARL credit assignment and
the QMIX/IGM counterexample for Problem 2) rather than running RL
training. V3 keeps that stance.

V3 makes **one** addition: a small empirical confirmation of the QMDP
failure mode that Section 1.2 of the V2 report proves analytically.
Concretely, two sequential agents (`QMDPSequentialAgent` and
`InfoGatheringAgent`) plus a multi-noise / multi-seed comparison
script that demonstrates QMDP's success rate collapses to 0\,\% as
soon as the sensor is non-trivially noisy, while a greedy
expected-posterior-entropy baseline degrades gracefully.

I deliberately did **not** implement, for reasons detailed below:

* Bayesian hyperparameter optimization (no tunable learning agent in
  the analysis-only V2 stance).
* A particle filter (Problem 1 already does *exact* discrete Bayes
  on the 25-state belief; a PF would be strictly worse).
* Multi-agent / swarm / IQL / VDN / QMIX (the V2 prompt's
  analysis-only contract still holds; running IQL or QMIX on the
  Problem 2 counterexample would re-implement what the analysis
  already proves).

## 1. Implemented: empirical confirmation of QMDP myopia (V3)

**Code.** `src/mini4_rl/agents/qmdp.py` and
`src/mini4_rl/agents/info_gathering.py`. CLI at
`scripts/qmdp_vs_info.py`. Tests in `tests/test_v3.py` (4 unit
assertions; **4 / 4 pass**). Artifacts: trial log
`data/qmdp/qmdp_vs_info.json`, comparison figure
`docs/report/figures/fig_v3_qmdp_vs_info.pdf`.

**Why.** The V2 report proves that QMDP picks the action that
maximizes the belief-weighted MDP-Q value $a_t = \arg\max_a \sum_s
b_t(s)\, Q^{\star}(x_t, a; s)$, which by construction has zero value
of information --- it never picks an action whose only purpose is to
refine the belief (Littman, Cassandra, Kaelbling 1995). The V2
report shows this analytically on a bimodal-belief case study. V3
adds the empirical companion: run QMDP on the 5x5 grid drone task
across a sweep of sensor noise levels, verify the success rate
collapses, verify a textbook information-gathering policy
(Cassandra, Kaelbling & Kurien 1996; Roy & Thrun 1999) does not.

**Empirical finding (20 seeds per cell).** Drone starts at $(1,1)$;
survivor is at $(4,4)$; uniform initial belief; 40-step horizon.

| Sensor noise | QMDP success rate | Info-gathering success rate | QMDP mean steps | Info-gathering mean steps |
|---|---|---|---|---|
| 0.05 | 0.85 | 1.00 | 11.2 | 18.5 |
| 0.15 | **0.00** | 0.95 | 40.0 (cap) | 26.6 |
| 0.25 | **0.00** | 0.70 | 40.0 (cap) | 31.4 |
| 0.35 | **0.00** | 0.30 | 40.0 (cap) | 36.5 |

Two findings. *First*, QMDP collapses entirely at noise levels where
the info-gathering policy still succeeds 95 % of the time, exactly
matching the V2 prediction. *Second*, the info-gathering policy
*pays an exploration cost* in the easy regime (noise = 0.05): when
the sensor is nearly perfect, QMDP's commit-immediately policy is
faster (11.2 vs 18.5 steps mean). The take-away the V3 report makes
explicit: QMDP is the right action selector when belief is
near-deterministic; information-gathering is the right action
selector everywhere else.

The info-gathering policy is the simplest baseline that has *some*
value of information --- one-step expected-posterior-entropy
minimisation, with a 0.85-MAP commit threshold so it transitions to
greedy navigation once it knows where to go. It is not POMDP-optimal
(POMCP / DESPOT / SARSOP would do better) and we do not claim it is.
Its purpose is to establish a comparison floor that makes QMDP's
0 % success rate visible.

## 2. Skipped: Bayesian hyperparameter optimization

**Why skipped.** The other three mini-projects' V3 work used
Bayesian HPO precisely because they had learning agents whose
hyperparameters were V2 hand-tunes. Mini-4 has no learning agent
inside its V2 analysis. QMDP's only "tunable" is the planning
horizon (we use one), and the info-gathering policy's only knob is
the commit threshold (we use 0.85, a textbook value from
Cassandra et al. 1996). Adding BO over a single scalar would be
overkill and would dilute the analysis-first narrative.

## 3. Skipped: particle filter

**Why skipped.** Problem 1 already does *exact* discrete Bayesian
update on a 25-state categorical posterior --- the closed-form
update is the right tool here, and a 200-particle Monte Carlo
approximation would be strictly worse. (Mini-3 used a particle
filter precisely because the reactor's latent state is *continuous*;
Mini-4's latent state is finite and small.)

## 4. Skipped: multi-agent / swarm / IQL / QMIX

**Why skipped.** Problem 2's IGM counterexample is a 2x2 joint-action
table. Running IQL or QMIX on it would not teach anything beyond what
the V2 closed-form analysis already proves: independent greedy play
converges to the wrong joint action. The V3 brief specifically warns
against implementations that "make as little sense as a repository
that includes nothing." A multi-agent training loop on a $2\times 2$
table is exactly that.

## 5. Structural-readiness changes

* Removed `__pycache__/` and stale LaTeX intermediates
  (`.aux`, `.bbl`, `.blg`, `.log`, `.out`, `.toc`).
* Created `src/mini4_rl/agents/` package and `data/qmdp/` artifact dir
  with `.gitkeep`.
* Added `scripts/qmdp_vs_info.py`, `tests/test_v3.py`, and this
  `DECISIONS.md`.
* Added Littman-Cassandra-Kaelbling (QMDP, 1995),
  Cassandra-Kaelbling-Kurien (info-gathering, 1996), and Roy-Thrun
  (1999) to `docs/report/references.bib`.
* Extended `README.md` (V3 section) and `docs/report/report.tex` (new
  V3 subsection) so the empirical confirmation is discoverable and
  reproducible.

## 6. What I'd add if I had another week

In rough order of payoff:

1. **POMCP or DESPOT on the 5x5 grid.** A real POMDP planner would
   beat the info-gathering baseline by a known gap; quantifying it
   would close the QMDP-vs-optimal triangle.
2. **VDN and QMIX implementations** on the Problem 2 counterexample,
   to *empirically* confirm the V2 analytical claim that
   monotonic factorisation cannot represent the optimal joint
   action.
3. **Multi-survivor extension** of Problem 1, to revive the bimodal
   belief case where QMDP's failure has its sharpest analytical bite.

---

*Author: Ismail Gargouri. No human collaborator on the V3 work; I
consulted Kaelbling, Littman & Cassandra (1998), Littman, Cassandra &
Kaelbling (1995), Cassandra, Kaelbling & Kurien (1996), and Roy & Thrun
(1999) for the QMDP and information-gathering background. All
references appear in `docs/report/references.bib` and are cited in
the V3 subsection of `docs/report/report.pdf`.*
