# mini4\_rl — EECS 590 Mini-4

A short, math-first treatment of two reinforcement-learning failure modes,
with NumPy demos that back up every quantitative claim in the writeup.

## Scope

The Mini-4 prompt explicitly says *"Choose one. No implementation is
required. We are testing whether you can reason about why an algorithm
breaks, not whether you can run it."* Per the user's request we answer
**both** problems, and we include lightweight NumPy demos only where they
materially confirm a numerical claim — not as a deliverable on their own.

## Contents

```
mini4_rl_repo/
├── data/
│   └── results.json          # numerical outputs of run_all.py
├── docs/
│   ├── notes/
│   │   ├── project-log.md
│   │   └── technical-challenges.md
│   └── report/
│       ├── figures/          # 5 PDF figures used by the report
│       ├── references.bib    # IEEE-style bibliography (20 entries)
│       ├── report.tex        # LaTeX source
│       └── report.pdf        # compiled report (9 pages)
├── src/mini4_rl/
│   ├── problems/
│   │   ├── grid_belief.py    # 5x5 grid + Bayesian belief tracker (Problem 1)
│   │   └── marl_demo.py      # arrival diagnostic + IGM counterexample (Problem 2)
│   └── experiments/
│       └── run_all.py        # driver: figures + data/results.json
├── tests/test_smoke.py       # unittest smoke tests
├── requirements.txt
├── setup.py
└── .gitignore
```

## One-line reproduction

```
pip install -r requirements.txt
PYTHONPATH=src python -m mini4_rl.experiments.run_all
cd docs/report && pdflatex report && bibtex report && pdflatex report && pdflatex report
```

`run_all.py` writes the 5 PDF figures and `data/results.json`. The LaTeX
build produces the final 9-page report.

## V2-style justification

The V2 grading rubric asks for at least one deep-RL algorithm and a saliency
utility. Mini-4 explicitly disclaims any need for implementation and tests
*reasoning* about why named algorithms (QMDP, REINFORCE-style policy
gradients, QMIX) break. We therefore did not add a DRL training loop or a
saliency utility for this assignment; our V2-style contributions are the
named-algorithm analyses themselves (QMDP, policy-gradient credit assignment,
and QMIX/IGM), each grounded in an IEEE-cited paragraph and backed by a
small demo that confirms the math. Difficulties and surprises are logged in
`docs/notes/technical-challenges.md`.

## Smoke tests

```
PYTHONPATH=src python -m unittest tests.test_smoke -v
```

## V3 addition (minimal-V3 framing)

V3 keeps Mini-4's "analysis-first, no implementation required"
contract from V1 / V2 but adds **one** small empirical confirmation:
a sequential `QMDPSequentialAgent` and a textbook
`InfoGatheringAgent` (greedy expected-posterior-entropy minimisation
with a 0.85-MAP commit threshold), plus a multi-noise / multi-seed
comparison script. Full implemented-vs-skipped justification is in
`DECISIONS.md`.

Empirical headline (drone $(1,1)$, survivor $(4,4)$, 20 seeds, 40-step
horizon):

| Sensor noise | QMDP success | Info-gathering success |
|---|---|---|
| 0.05 | 85 % | 100 % |
| 0.15 | **0 %** | 95 % |
| 0.25 | **0 %** | 70 % |
| 0.35 | **0 %** | 30 % |

QMDP collapses to 0 % as soon as noise is non-trivial --- the V2
analytical claim that QMDP has zero value of information becomes
empirically visible. The info-gathering baseline degrades gracefully
and *pays an exploration cost in the easy regime* (slower than QMDP
when noise = 0.05), exposing the QMDP-vs-info trade-off explicitly.

```bash
PYTHONPATH=src python scripts/qmdp_vs_info.py \
    --noises 0.05 0.15 0.25 0.35 \
    --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 \
    --max-steps 40 --drone 1 1 --survivor 4 4 \
    --log data/qmdp/qmdp_vs_info.json \
    --fig docs/report/figures/fig_v3_qmdp_vs_info.pdf
```

### V3 references

Littman, Cassandra & Kaelbling (1995); Cassandra, Kaelbling & Kurien
(1996); Roy & Thrun (1999) --- all added to
`docs/report/references.bib`.

## Author

* Ismail Gargouri (`igargouri1@gmail.com`).
* No human collaborators on any part of this repository.
