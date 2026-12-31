"""Development diagnostic: session-level AUC of the node models on dev-validation streams.

It shows whether a weak account ranking comes from a model that learned nothing or from the
ranking step. Label-dependent, development split only, never a monitor input.
Usage: python scripts/dev_node_auc.py [n_streams]
"""

from __future__ import annotations

import json
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

from csmm import paths
from csmm.arms import Fitted
from csmm.simulate import KIND_N2, KIND_N3, KIND_P
from csmm.world import World


def main() -> None:
    n_streams = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    w = World()
    f = Fitted(w)
    pairs = [w.pair("dev_val", i, "k4") for i in range(n_streams)]
    y = np.concatenate([(s.kind == KIND_P).astype(int) for s, _ in pairs])
    look = np.concatenate([np.isin(s.kind, [KIND_P, KIND_N2, KIND_N3]) for s, _ in pairs])
    out: dict[str, dict[str, float]] = {}
    scores = {"risk_lr": np.concatenate([v.risk_lr for _, v in pairs])}
    for kind in ("mlp", "gbt", "gcn", "sage", "gat", "gin"):
        m = f.node_model(kind, 0)
        scores[f"node_{kind}"] = np.concatenate([m.node_probs(v)[-1] for _, v in pairs])
    for name, x in scores.items():
        out[name] = {
            "session_auc": float(roc_auc_score(y, x)),
            "session_auc_vs_lookalike": float(roc_auc_score(y[look], x[look])),
        }
        print(name, out[name], flush=True)
    path = paths.results_dir() / "audit" / "node_auc_dev_val.json"
    path.write_text(json.dumps({"split": "dev_val", "condition": "k4", "streams": n_streams, "seed": 0, "auc": out}, indent=1))


if __name__ == "__main__":
    main()
