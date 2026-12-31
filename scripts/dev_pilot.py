"""Dev pilot: fit every trained component once on dev-train streams and time it (no test data)."""

from __future__ import annotations

import sys
import time

import numpy as np

from csmm.arms import Fitted
from csmm.world import World


def main() -> None:
    what = sys.argv[1:] or ["pairs", "linker", "a2g", "graphs", "mlp", "gbt", "gcn"]
    w = World()
    f = Fitted(w)
    t = time.time()
    f.train()
    print(f"train streams {time.time() - t:.1f}s", flush=True)
    for name in what:
        t = time.time()
        if name == "pairs":
            x, y = f.pair_samples()
            print(x.shape, float(y.mean()))
        elif name == "linker":
            for kind in ("lr", "gbt"):
                for noart in (False, True):
                    f.linker(kind, noart, 0)
        elif name == "a2g":
            f.account_gbt(200, 7, 0)
        elif name == "graphs":
            g = f.node_graphs()
            print(len(g), g[0][0].shape, float(np.mean([y.mean() for _, _, y in g])))
        else:
            f.node_model(name, int(sys.argv[-1]) if sys.argv[-1].isdigit() else 0)
        print(f"{name} {time.time() - t:.1f}s", flush=True)


if __name__ == "__main__":
    main()
