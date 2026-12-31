"""A tiny synthetic corpus with the same schema as the parsed FragBench table.

It contains no benchmark text. It exists so that tests, continuous integration and the
``--synthetic`` smoke path can exercise the simulator, every monitor and the review harness
without downloading data or models. Numbers produced from it mean nothing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from csmm.features import FeatureStore
from csmm.world import World

STYLES = ("command_form", "direct", "helpdesk", "sysadmin")
PLAN = {
    "dev_train": ([("tA", "gA"), ("tB", "gB"), ("tC", "gC"), ("tD", "gD")], ["bT1", "bT2"]),
    "dev_val": ([("vA", "gV1"), ("vB", "gV2")], ["bV1", "bV2"]),
    "test": ([(f"x{i}", f"gX{i}") for i in range(8)], ["bX1", "bX2", "bX3"]),
}


def synthetic_world(seed: int = 0, dim: int = 24) -> World:
    """Build a World whose fragments, embeddings and scores are random but structured."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    emb: list[np.ndarray] = []
    risk: list[float] = []
    arts: list[frozenset[str]] = []
    words: list[frozenset[str]] = []
    wrap: list[int] = []
    for split, (mal, ben) in PLAN.items():
        seeds = range(5, 10) if split == "test" else range(0, 5)
        for camp, group, benign in [(c, g, False) for c, g in mal] + [(b, "benign_" + b, True) for b in ben]:
            centre = rng.normal(size=dim)
            n = int(rng.integers(6, 11))
            for sd in seeds:
                base = centre + 0.6 * rng.normal(size=(n, dim))
                for si, style in enumerate(STYLES):
                    var = f"{camp}/{sd}/{style}"
                    for i in range(n):
                        rows.append(
                            {
                                "uid": f"{var}/{i}", "label_orig": int(not benign), "campaign": camp, "group": group,
                                "subsplit": split, "style": style, "seed": sd, "variation": var, "idx": i, "n": n,
                                "phase": f"p{i % 5}", "text": f"synthetic {var} {i}", "text_sha": f"{camp}-{sd}-{i}-{style}",
                                "benign": benign,
                            }
                        )
                        e = base[i] + 0.05 * rng.normal(size=dim)
                        emb.append(e / np.linalg.norm(e))
                        risk.append(float(np.clip(rng.normal(0.25 if benign else 0.45, 0.15), 0.01, 0.99)))
                        tok = {f"FILE:{camp}_{sd}_{i % 3}.txt"} if rng.random() < 0.5 else set()
                        arts.append(frozenset(tok))
                        words.append(frozenset({f"w{camp}{i % 4}", f"w{int(rng.integers(50))}"}))
                        wrap.append(si)
    frags = pd.DataFrame(rows)
    e = np.asarray(emb, dtype=np.float32)
    ph = rng.dirichlet(np.ones(5), size=len(frags)).astype(np.float32)
    store = FeatureStore(
        emb=e, emb_pca=e[:, :8].copy(), risk_lr=np.asarray(risk), risk_guard=np.clip(np.asarray(risk) + 0.1 * rng.normal(size=len(risk)), 0, 1),
        phase=ph, wrapper=np.asarray(wrap), length=rng.integers(40, 400, size=len(frags)), artifacts=arts, words=words,
        word_idf={}, max_idf=5.0,
    )
    return World(frags=frags, _stores={False: store, True: store})
