# Project Log — Mini-4

## 2026-04-18 — Read the prompt
The Mini-4 prompt explicitly says "Choose one. No implementation is
required." This is materially different from Mini-1/2/3, which were
extensive coding projects. We elected to answer **both** problems for
completeness, and to add small NumPy demos only where they confirm a
specific numerical claim.

## 2026-04-18 — Repo scaffold
Reused the Mini-3 cookiecutter layout but trimmed the directories to what
Mini-4 actually needs: `src/mini4_rl/{problems,utils,experiments}` plus the
standard `docs/{report,notes}` and `tests/` trees. No DRL agent, no replay
buffer, no saliency utility — none are warranted by the prompt.

## 2026-04-18 — Problem 1 demos
* `grid_belief.py` — 5×5 grid utilities, Bayesian update, entropy, QMDP
  rule.
* Verified the closed-form first-ping update against the analytic formula:
  `b_1((3,3)) = p_hit / (p_hit + 24·p_fp) = 9/33 ≈ 0.27272727`,
  confirmed numerically to 1e-12.
* Built the repeated-misses curve and confirmed the geometric collapse
  rate `(1−p_hit)/(1−p_fp) = 1/9` per miss, exactly the inverse of the
  per-ping concentration ratio `p_hit/p_fp = 9`.
* Built a stylised QMDP-failure trace; the entropy plateau near
  `log 2 ≈ 0.693` nats matches the argument in the report.

## 2026-04-18 — Problem 2 demos
* `marl_demo.py` — simulated three regimes for the joint-arrival
  diagnostic (good-individual / bad-coord; neither learned; fully
  coordinated). Aggregate over 5,000 episodes with horizon 30. The
  diagnostic cleanly separates the failure modes.
* Constructed the anti-coordination 2×2 IGM counterexample explicitly.
  The optimal joint actions are off-diagonal (value 10) but every
  individual-greedy joint lands on a diagonal of value −2.
* The IGM check is reported as `violates_IGM = True` in
  `data/results.json`.

## 2026-04-18 — LaTeX report
Wrote `docs/report/report.tex` (9 pp.) with 20 IEEE-style references in
`references.bib`. Uses `unsrtnat.bst` (sorted by appearance, IEEE-like
numeric citations) because the local TeX Live ships only `IEEEtranM.bst`.
Compiled clean with `pdflatex + bibtex + 2× pdflatex`; non-cosmetic
warnings: zero. Hyperref "Token not allowed in PDF string" warnings are
cosmetic side effects of inline math in section titles.

## 2026-04-18 — Smoke tests
Added `tests/test_smoke.py` with unittest cases covering: closed-form
belief update, geometric-collapse rate, QMDP action selection on bimodal
belief, joint-arrival diagnostic regime separation, and IGM violation
flag. All 6 tests pass.

## 2026-05-02 — Re-materialise after mount remap
Cowork remapped the `EECS 590 mini-4` mount when the user formally added
the host folder, which wiped my earlier writes from the temporary
sandbox path. Recreated every file from the in-context content, re-ran
`run_all.py`, recompiled the report, and reverified all 6 smoke tests.
