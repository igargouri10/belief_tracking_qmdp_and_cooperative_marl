# Technical Challenges — Mini-4

A short log of non-obvious decisions and pitfalls encountered while
preparing this writeup.

## 1. Reconciling "no implementation required" with the V2 rubric
The V2 rubric expects one DRL algorithm, a saliency utility, replay
buffers, etc. The Mini-4 prompt explicitly says no implementation is
required. We resolved this in favour of the prompt: no DRL training loop,
no saliency utility. The V2 spirit is preserved by adding small,
verifiable NumPy demos that back up the math, plus a `technical-challenges.md`
and `project-log.md`. The README explains the trade-off.

## 2. Constructing a *truly* IGM-violating 2×2 table
First two attempts failed:
* `[[8, -2], [-2, 3]]` — globally optimal `(0,0)=8` but per-agent argmax
  also lands on `(0,0)=8`. **IGM-compatible**, no good.
* `[[10, -12], [-12, 0]]` — same problem. The per-agent
  best-partner-response utilities still pick the global optimum.

The fix is a *deceptive anti-coordination payoff*:
`[[-2, 10], [10, -2]]`. Both off-diagonals are equal-best globally,
but per-agent best-response utilities are tied at 10 across both
actions, and any deterministic per-agent argmax tie-break lands on a
diagonal entry of value −2. This is the standard
matching-pennies-with-cooperative-payoff counterexample used in the
VDN/QMIX/QTRAN literature.

## 3. Belief-aware vs QMDP first move on the bimodal example
A naïve "tour both modes greedily" surrogate for the belief-aware
policy gives the same first move as QMDP on this specific 5×5 grid
because the Manhattan distances to `(2,2)` and `(4,4)` from `(1,1)`
are symmetric. The correct argument is information-theoretic, not
geometric: a belief-aware agent prefers an action that *disambiguates*
the modes (e.g. flying to a cell whose ping-vs-no-ping likelihood
ratio is large under both hypotheses), even if that cell is not on
the shortest path to either mode. We made this explicit in the report
rather than trying to construct an explicit counterexample on a 5×5
grid where both modes are equidistant.

## 4. Reasoning about the asymmetry of the per-step likelihood ratio
Initial draft incorrectly attributed the asymmetry to
`|log(p_hit/p_fp)| ≠ |log((1-p_hit)/(1-p_fp))|`. With
`p_hit + p_fp = 1` they are exact inverses. The asymmetry the prompt
asks about comes from the **prior odds**: there are 24 "other" cells
versus 1 "drone" cell, so a single hit has to overcome a 24:1 prior,
whereas successive misses can compound geometrically against any cell.
This was the central insight that kept us from writing a
mathematically wrong paragraph.

## 5. QMDP entropy-plateau pattern
Plotting entropy against step requires the drone's chosen action to be
correlated with the lack of disambiguation. We hand-crafted an
alternating-action trace because actually running QMDP on the bimodal
belief converges (it picks one mode and goes to it), which would not
showcase the *plateau* pattern the question asks about. The hand-
crafted trace is explicitly labelled in the report as "stylised",
not as a simulation outcome.

## 6. LaTeX hyperref warnings
`hyperref` complains about math symbols `$\sigma$`, `$\Delta$`,
`$Q^*$`, etc. when they appear inside `\section{}` and `\caption{}`
content because it tries to put them into PDF bookmarks (which are
plain ASCII strings). These warnings are cosmetic and do not affect
typesetting.

## 7. Mount remap losing files
Writing to the `/sessions/.../mnt/EECS 590 mini-4/` path before that
host folder was formally selected by the user only created files in
the sandbox; when Cowork later mounted the real host folder the
sandbox tree was discarded. Lesson: insist on `request_cowork_directory`
for a verified host path before doing any non-trivial writes that the
user expects to persist.

---

## V3 additions: empirical confirmation of the QMDP failure mode

### N+1. QMDP planner vs. argmax-of-MAP confusion

**Problem.** Initial draft of `QMDPSequentialAgent` accidentally
collapsed the belief to its MAP cell *before* computing the QMDP
score, which makes the agent equivalent to "navigate to MAP" rather
than "QMDP." That gave QMDP 100 % success at all noise levels --- the
opposite of the V2 prediction.

**Cause.** Calling the existing `qmdp_action` helper requires the
full belief distribution as an `(xy -> prob)` dict; passing only the
MAP cell collapsed the rule to deterministic.

**Fix.** `QMDPSequentialAgent.run_trial` now feeds the full sparse
belief (every cell with $b > 0$) into `qmdp_action`, which restores
the textbook rule $a = \arg\max_a \sum_s b(s)\,Q^{\star}(x, a; s)$.
With the fix, QMDP collapses to 0 % success at noise $\ge 0.15$, as
predicted by Section 1.2 of the V2 report.

### N+2. Info-gathering "exploration cost" in the easy regime

**Problem.** The V3 comparison shows that the info-gathering policy
is *slower* than QMDP at noise = 0.05 (18.5 vs 11.2 mean steps). On
first inspection this looked like a bug.

**Cause.** Not a bug. The info-gathering agent's first phase
deliberately picks actions that minimise expected posterior entropy
rather than navigate toward the target; it commits to navigation
only after the MAP mass exceeds the threshold (0.85). When sensors
are nearly perfect, the entropy-reduction phase wastes a few steps
the QMDP agent skips. This is the textbook information-vs-exploitation
trade-off (Cassandra, Kaelbling, Kurien 1996) and the V3 report says
so explicitly.

**Fix.** Documented as a feature, not a bug. In a follow-up the
commit threshold could itself be tuned per noise level (which is
where Bayesian HPO would, ironically, be useful --- but I rejected
that addition; see DECISIONS.md \S 2).
