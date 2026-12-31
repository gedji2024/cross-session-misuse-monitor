"""Registry of arms: tuning grids (at most 24 configurations each) and monitor factories.

Every fitted component is trained on dev-train streams only and cached on disk by
(component, configuration, training seed), so that an interrupted run can resume.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import product
from typing import Any

import numpy as np

from csmm import paths
from csmm.monitors import account, learned, linking
from csmm.replay import Monitor, StreamView
from csmm.simulate import N_DAYS, Stream
from csmm.world import World

MAX_CONFIGS = 24
LOCALS = ("lr", "guard", "mean")
Config = dict[str, Any]


def grid(**axes: list[Any]) -> list[Config]:
    """Cartesian product of named axes."""
    keys = list(axes)
    return [dict(zip(keys, vals, strict=True)) for vals in product(*axes.values())]


@dataclass
class Fitted:
    """Lazily trained components shared by arms. ``tag`` separates training sets on disk."""

    world: World
    tag: str = "devtrain"
    n_node_graphs: int = 200
    _train: list[tuple[Stream, StreamView]] | None = None
    _pairs: tuple[np.ndarray, np.ndarray] | None = None
    _graphs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None
    _mem: dict[str, Any] = field(default_factory=dict)
    extra_train_pairs: list[tuple[Stream, StreamView]] = field(default_factory=list)

    def train(self) -> list[tuple[Stream, StreamView]]:
        if self._train is None:
            self._train = self.world.train_pairs() + self.extra_train_pairs
        return self._train

    def _cached(self, key: str, make: Callable[[], Any]) -> Any:
        if key in self._mem:
            return self._mem[key]
        d = paths.cache_dir() / "models" / self.tag
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{key}.pkl"
        if p.exists():
            with p.open("rb") as fh:
                obj = pickle.load(fh)  # noqa: S301 - our own cache file
        else:
            obj = make()
            with p.open("wb") as fh:
                pickle.dump(obj, fh)
        self._mem[key] = obj
        return obj

    def pair_samples(self) -> tuple[np.ndarray, np.ndarray]:
        if self._pairs is None:
            xs, ys = [], []
            for i, (s, v) in enumerate(self.train()):
                rng = np.random.default_rng([7, i])
                x, y = linking.sample_pairs(v, s.actor, linking.pair_features(v), rng, n_neg=5000)
                xs.append(x)
                ys.append(y)
            self._pairs = (np.vstack(xs), np.concatenate(ys))
        return self._pairs

    def node_graphs(self) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """One prefix graph per dev-train stream; the cut day cycles over days 3 to 8."""
        if self._graphs is None:
            out = []
            for i, (s, v) in enumerate(self.train()[: self.n_node_graphs]):
                adj = learned.session_graph(v)
                n = v.day_end[2 + i % (N_DAYS - 2)]
                out.append((learned.node_features(v, adj, n), adj[:, :n, :n], (s.incident[:n] >= 0).astype(np.float32)))
            self._graphs = out
        return self._graphs

    def linker(self, kind: str, noart: bool, seed: int) -> linking.Linker:
        cols = linking.NO_ART if noart else tuple(range(len(linking.PAIR_FEATURES)))
        if kind == "art":
            return linking.Linker("art")

        def make() -> linking.Linker:
            x, y = self.pair_samples()
            return linking.Linker(kind, cols, seed).fit(x, y)

        return self._cached(f"linker_{kind}_{'noart' if noart else 'full'}_{seed}", make)

    def account_gbt(self, n_estimators: int, num_leaves: int, seed: int) -> learned.AccountGBTMonitor:
        def make() -> learned.AccountGBTMonitor:
            views = [v for _, v in self.train()]
            pos = []
            for s, v in self.train():
                p = np.zeros(v.n_accounts, dtype=np.int64)
                p[s.account[s.incident >= 0]] = 1
                pos.append(p)
            return learned.AccountGBTMonitor(n_estimators, num_leaves, seed).fit(views, pos)

        return self._cached(f"a2g_{n_estimators}_{num_leaves}_{seed}", make)

    def node_model(self, kind: str, seed: int) -> learned.NodeModel:
        def make() -> learned.NodeModel:
            return learned.NodeModel(kind, seed).fit(self.node_graphs())

        return self._cached(f"node_{kind}_{seed}", make)


@dataclass
class Arm:
    """One arm: its family, tuning stages and factory."""

    name: str
    family: str  # control | account | cross | ours | ablation
    stages: list[list[Config]]
    build: Callable[[Config, Fitted, int], Monitor]
    stochastic: bool = False
    base: Config = field(default_factory=dict)

    def n_configs(self) -> int:
        return sum(len(s) for s in self.stages)


def _a2(c: Config, f: Fitted, seed: int) -> Monitor:
    pool = c["pool"]
    if pool.startswith("window"):
        return account.AccumulatorMonitor(c["local"], "window", window_h=float(pool[6:]))
    if pool.startswith("cusum"):
        return account.AccumulatorMonitor(c["local"], "cusum", drift=float(pool[5:]))
    return account.AccumulatorMonitor(c["local"], pool)


def _lea(noart: bool = False, art: bool = False) -> Callable[[Config, Fitted, int], Monitor]:
    def build(c: Config, f: Fitted, seed: int) -> Monitor:
        linker = f.linker("art" if art else c["linker"], noart, seed)
        return linking.NeighbourEvidenceMonitor(linker, c["tau"], c["local"], c["offset"], c["gamma"], c["demote"])

    return build


def _lea_components(acct: bool = False) -> Callable[[Config, Fitted, int], Monitor]:
    def build(c: Config, f: Fitted, seed: int) -> Monitor:
        if acct:
            return linking.LinkedEvidenceMonitor(linking.Linker("art"), np.inf, c["local"], c["offset"], "rep")
        return linking.LinkedEvidenceMonitor(f.linker(c["linker"], False, seed), c["tau"], c["local"], c["offset"], c["option"])

    return build


def _node(kind: str) -> Callable[[Config, Fitted, int], Monitor]:
    def build(c: Config, f: Fitted, seed: int) -> Monitor:
        chain = linking.GraphHeuristicMonitor(**c["chain"]) if c["chain"] else None
        return learned.NodeModelMonitor(f.node_model(kind, seed), chain, c["pool"], c["option"])

    return build


POOLS_A2 = ["max", "sum", "window24", "window48", "window96", "cusum0.2", "cusum0.3", "cusum0.5"]
LEA_BASE: Config = {"linker": "gbt", "tau": 0.9, "local": "lr", "offset": 0.0, "gamma": 1.0, "demote": True}
LEA_STAGES: list[list[Config]] = [
    grid(linker=["gbt", "lr"], tau=[0.8, 0.85, 0.9, 0.95]),
    [{"gamma": 0.0}, {"gamma": 2.0}, {"demote": False}],
    grid(local=["guard", "mean"]),
    grid(offset=[0.1, 0.2]),
]
LEA_ART_STAGES: list[list[Config]] = [
    grid(tau=[0.25, 0.5, 1.0], gamma=[0.0, 1.0]),
    [{"demote": False}],
    grid(local=["guard", "mean"]),
    grid(offset=[0.1, 0.2]),
]
COMPONENT_BASE: Config = {"linker": "gbt", "tau": 0.5, "local": "mean", "offset": 0.0, "option": "rep"}
COMPONENT_STAGES: list[list[Config]] = [
    grid(linker=["lr", "gbt"], tau=[0.3, 0.5, 0.7, 0.9]),
    [c for c in grid(local=list(LOCALS), option=["rep", "all"]) if c != {"local": "mean", "option": "rep"}],
    grid(offset=[0.1, 0.2, 0.3]),
]
OPTIONS = ["rep", "all", "top", "top_demote"]


def registry(a5h_chain: Config | None = None) -> dict[str, Arm]:
    """All arms. ``a5h_chain`` is the dev-selected A5h edge rule, reused as chains by node models."""
    chain = a5h_chain or {"art_min": 0.5, "cos_min": 0.7, "word_min": 0.3}
    node_stage: list[Config] = [
        {"chain": None, "pool": "max", "option": "rep"},
        {"chain": None, "pool": "sum", "option": "rep"},
        *[{"chain": chain, "pool": p, "option": o} for p in ("max", "sum") for o in OPTIONS],
    ]
    arms = [
        Arm("A0_random", "control", [], lambda c, f, s: account.RandomMonitor(s), stochastic=True),
        Arm("A0c_count", "account", [], lambda c, f, s: account.CountMonitor()),
        Arm("A1_stateless", "account", [grid(local=list(LOCALS))], lambda c, f, s: account.StatelessMonitor(c["local"])),
        Arm("A2_accumulator", "account", [grid(local=list(LOCALS), pool=POOLS_A2)], _a2),
        Arm(
            "A2g_account_gbt", "account", [[{"n_estimators": n, "num_leaves": m} for n, m in ((100, 7), (200, 7), (200, 15), (400, 15))]],
            lambda c, f, s: f.account_gbt(c["n_estimators"], c["num_leaves"], s), stochastic=True,
        ),
        Arm(
            "A4_inventory", "account", [grid(local=list(LOCALS), power=[0.5, 1.0, 2.0])],
            lambda c, f, s: account.InventoryMonitor(c["local"], c["power"]),
        ),
        Arm("LEA_acct", "account", [grid(local=list(LOCALS), offset=[0.0, 0.1, 0.2, 0.3])], _lea_components(acct=True)),
        Arm(
            "A3_cluster", "cross", [grid(theta=[0.5, 0.6, 0.7, 0.8], option=OPTIONS), grid(local=["lr", "guard"])],
            lambda c, f, s: linking.ClusterMonitor(c["theta"], c["local"], c["option"]),
            base={"local": "mean"},
        ),
        Arm(
            "A3c_tagcount", "cross",
            [grid(words=[False, True], cmax=[8, 16], score=["count", "count_risk", "sum"]), grid(option=["all", "top", "top_demote"])],
            lambda c, f, s: linking.TagCounterMonitor(c["words"], c["cmax"], c["score"], c["option"]),
            base={"option": "rep"},
        ),
        Arm(
            "A5h_graph", "cross",
            [grid(art_min=[0.5, 1.0], cos_min=[0.6, 0.7, 0.8], option=["rep", "top_demote"]), grid(option=["all", "top"]), grid(local=["lr", "guard"])],
            lambda c, f, s: linking.GraphHeuristicMonitor(c["art_min"], c["cos_min"], c["word_min"], c["local"], c["option"]),
            base={"art_min": 0.5, "cos_min": 0.7, "word_min": 0.3, "local": "mean", "option": "rep"},
        ),
        Arm("A5m_mlp", "cross", [node_stage], _node("mlp"), stochastic=True),
        Arm("A5t_gbt", "cross", [node_stage], _node("gbt"), stochastic=True),
        *[Arm(f"A5g_{k}", "cross", [node_stage], _node(k), stochastic=True) for k in learned.GNN_KINDS],
        Arm("LEA", "ours", LEA_STAGES, _lea(), stochastic=True, base=LEA_BASE),
        Arm("LEA_noart", "ablation", LEA_STAGES, _lea(noart=True), stochastic=True, base=LEA_BASE),
        Arm("LEA_art", "ablation", LEA_ART_STAGES, _lea(art=True), base={**LEA_BASE, "linker": "art"}),
        Arm("LEA_components", "ablation", COMPONENT_STAGES, _lea_components(), stochastic=True, base=COMPONENT_BASE),
    ]
    for a in arms:
        if a.n_configs() > MAX_CONFIGS:
            raise ValueError(f"{a.name}: {a.n_configs()} configurations exceed the budget of {MAX_CONFIGS}")
    return {a.name: a for a in arms}


ACCOUNT_BOUND = ("A0c_count", "A1_stateless", "A2_accumulator", "A2g_account_gbt", "A4_inventory", "LEA_acct")
CROSS_BASELINES = ("A3_cluster", "A3c_tagcount", "A5h_graph", "A5m_mlp", "A5t_gbt", "A5g_gcn", "A5g_sage", "A5g_gat", "A5g_gin")
