"""Fit node models (MLP, boosted trees, GNNs) on dev-train streams for given kinds and seeds.

Usage: python scripts/fit_nodes.py gcn,sage 0,1,2,3,4
Models are cached under cache/models/devtrain and reused by tuning and evaluation.
"""

from __future__ import annotations

import sys
import time

from csmm.arms import Fitted
from csmm.world import World


def main() -> None:
    kinds, seeds = sys.argv[1].split(","), [int(s) for s in sys.argv[2].split(",")]
    f = Fitted(World())
    for seed in seeds:
        for kind in kinds:
            t = time.time()
            f.node_model(kind, seed)
            f._mem.clear()
            print(f"{kind} seed {seed}: {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
