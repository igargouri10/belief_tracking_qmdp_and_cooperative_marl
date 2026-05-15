r"""V3 sequential agents for the Mini-4 Problem 1 drone task.

The repository's V2 deliverable proves analytically that QMDP is
suboptimal on a bimodal belief because it is a one-step myopic planner
over the MDP-Q function with no value of information. V3 adds a small
empirical confirmation: a multi-step QMDPSequentialAgent and a
matched InfoGatheringAgent that picks the action minimizing
expected posterior entropy. Both are trial-driven from
``mini4_rl.problems.grid_belief``.

See ``DECISIONS.md`` at the repository root for the implemented-vs-
skipped V3 reasoning.
"""

from .qmdp import QMDPSequentialAgent
from .info_gathering import InfoGatheringAgent

__all__ = ["QMDPSequentialAgent", "InfoGatheringAgent"]
