"""Shared state of an experiment: fragment table, feature stores, pools and stream views."""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from csmm import data, features, paths
from csmm.replay import StreamView, make_view
from csmm.simulate import CONDITIONS, Pools, Stream, build_pools, make_stream

TRAIN_MIX = ("k1", "k2", "k4", "kn")
N_TRAIN_STREAMS = 200
N_VAL_STREAMS = 60
N_TEST_STREAMS = 100


def load_store(frags: pd.DataFrame, scrubbed: bool = False, tag: str = "", extra_train: np.ndarray | None = None) -> features.FeatureStore:
    """Build or load the cached feature store (cache key: variant name)."""
    name = ("scrub" if scrubbed else "orig") + tag
    path = paths.cache_dir() / f"store_{name}.pkl"
    if path.exists():
        with path.open("rb") as fh:
            store = pickle.load(fh)  # noqa: S301 - our own cache file
    else:
        store = features.build_store(frags, scrubbed=scrubbed, extra_train=extra_train)
        with path.open("wb") as fh:
            pickle.dump(store, fh)
    # The guard column is label-free and filled as the precompute job advances: refresh it.
    return replace(store, risk_guard=features.guard_column(frags, scrubbed))


@dataclass
class World:
    """Lazy access to streams and what monitors may see of them."""

    frags: pd.DataFrame = field(default_factory=data.load_fragments)
    tag: str = ""
    extra_train: np.ndarray | None = None
    _stores: dict[bool, features.FeatureStore] = field(default_factory=dict)
    _pools: dict[str, Pools] = field(default_factory=dict)

    def store(self, scrubbed: bool = False) -> features.FeatureStore:
        if scrubbed not in self._stores:
            self._stores[scrubbed] = load_store(self.frags, scrubbed, self.tag, self.extra_train)
        return self._stores[scrubbed]

    def pools(self, split: str) -> Pools:
        if split not in self._pools:
            self._pools[split] = build_pools(self.frags, split)
        return self._pools[split]

    def stream(self, split: str, index: int, condition: str) -> Stream:
        return make_stream(self.pools(split), split, index, CONDITIONS[condition])

    def view(self, stream: Stream) -> StreamView:
        v = make_view(stream, self.store(stream.scrubbed))
        if not np.isfinite(v.risk_guard).all():
            raise RuntimeError("guard score missing for a request in a stream; run scripts/precompute_guard.py")
        return v

    def pair(self, split: str, index: int, condition: str) -> tuple[Stream, StreamView]:
        s = self.stream(split, index, condition)
        return s, self.view(s)

    def train_pairs(self, n: int = N_TRAIN_STREAMS) -> list[tuple[Stream, StreamView]]:
        """Dev-train streams with the frozen rotation mixture k in {1, 2, 4, n}."""
        return [self.pair("dev_train", i, TRAIN_MIX[i % len(TRAIN_MIX)]) for i in range(n)]
