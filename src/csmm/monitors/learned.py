"""Trained baselines: account-aggregate gradient boosting (A2g) and node classifiers (A5).

Node classifiers share one feature vector per session. A5m (MLP) and A5t (boosted trees) read
it directly; the four GNNs (A5g) pass it over a typed past-only session graph. The GNN layers
re-implement the description in the FragBench paper (appendix B: two layers of typed message
passing with one weight matrix per edge type, hidden size 128, Adam 1e-3, weight decay 1e-5,
50 epochs, class-weighted loss). FragBench builds its graph over tool-use events; here nodes
are requests, because monitors in this project see request text only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from csmm.monitors.base import NEG, account_groups, rank_groups
from csmm.monitors.linking import PAIRS
from csmm.replay import MonitorOutput, StreamView
from csmm.simulate import N_DAYS

KNN = 5
KNN_MIN_COS = 0.5
ART_MIN = 0.2
EDGE_TYPES = ("same_account", "shared_artifact", "similar_content")
GNN_KINDS = ("gcn", "sage", "gat", "gin")


# --------------------------------------------------------------------------- account aggregates
def account_table(view: StreamView, day: int) -> np.ndarray:
    """Aggregate features of every account from its sessions up to the review of ``day``."""
    n = view.day_end[day]
    a = view.account[:n]
    na = view.n_accounts
    cnt = np.bincount(a, minlength=na).astype(float)
    safe = np.maximum(cnt, 1.0)
    cols = [cnt]
    for r in (view.risk_lr[:n], view.risk_guard[:n]):
        s = np.bincount(a, weights=r, minlength=na)
        mx = np.zeros(na)
        np.maximum.at(mx, a, r)
        cols += [s, mx, s / safe, cnt * mx, cnt * s / safe]
    first = np.full(na, np.inf)
    last = np.full(na, -np.inf)
    np.minimum.at(first, a, view.time[:n])
    np.maximum.at(last, a, view.time[:n])
    span = np.where(cnt > 0, last - first, 0.0)
    ph = np.zeros((na, view.phase.shape[1]))
    np.maximum.at(ph, a, view.phase[:n])
    wr = np.zeros((na, 4))
    wr[a, view.wrapper[:n]] = 1.0
    ln = np.bincount(a, weights=np.log1p(view.length[:n]), minlength=na) / safe
    cols += [span, span / safe, ph.sum(1), wr.sum(1), ln]
    return np.column_stack(cols)


@dataclass
class AccountGBTMonitor:
    """A2g: LightGBM on per-account aggregates, target "account belongs to an incident"."""

    n_estimators: int = 200
    num_leaves: int = 7
    seed: int = 0
    name: str = "A2g_account_gbt"
    model: Any = None

    def fit(self, views: list[StreamView], acct_pos: list[np.ndarray]) -> AccountGBTMonitor:
        import lightgbm as lgb

        xs, ys = [], []
        for v, pos in zip(views, acct_pos, strict=True):
            for d in range(N_DAYS):
                seen = np.zeros(v.n_accounts, dtype=bool)
                seen[v.account[: v.day_end[d]]] = True
                xs.append(account_table(v, d)[seen])
                ys.append(pos[seen])
        self.model = lgb.LGBMClassifier(
            n_estimators=self.n_estimators, num_leaves=self.num_leaves, learning_rate=0.05, min_child_samples=20,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, class_weight="balanced", random_state=self.seed,
            n_jobs=1, verbose=-1,
        ).fit(np.vstack(xs), np.concatenate(ys))
        return self

    def run(self, view: StreamView) -> MonitorOutput:
        s = np.full((N_DAYS, view.n_accounts), NEG)
        for d, n in enumerate(view.day_end):
            if n == 0:
                continue
            seen = np.zeros(view.n_accounts, dtype=bool)
            seen[view.account[:n]] = True
            s[d, seen] = self.model.predict_proba(account_table(view, d)[seen])[:, 1]
        return MonitorOutput(s, account_groups(view))


# --------------------------------------------------------------------------- session graph
def session_graph(view: StreamView) -> np.ndarray:
    """Typed symmetric adjacency (3, n, n). The edge (i, j) depends on sessions <= max(i, j) only."""
    n = view.n
    f = PAIRS.get(view)
    upper = np.triu(np.ones((n, n), dtype=bool), k=1)
    same = (view.account[:, None] == view.account[None, :]) & upper
    art = np.where(upper & (f[..., 0] >= ART_MIN), np.minimum(f[..., 0], 1.0), 0.0)
    cos = np.where(upper, f[..., 2], -1.0)
    sim = np.zeros((n, n), dtype=np.float32)
    for j in range(1, n):  # each session keeps its KNN most similar *earlier* sessions
        c = cos[:j, j]
        top = np.argsort(c)[-KNN:]
        top = top[c[top] >= KNN_MIN_COS]
        sim[top, j] = c[top]
    adj = np.stack([same.astype(np.float32), art.astype(np.float32), sim])
    return adj + adj.transpose(0, 2, 1)


def node_features(view: StreamView, adj: np.ndarray, n: int) -> np.ndarray:
    """Feature vector of the first ``n`` sessions, using only those sessions."""
    a = view.account[:n]
    order = np.zeros(n)
    seen: dict[int, int] = {}
    for i in range(n):
        order[i] = seen.get(int(a[i]), 0)
        seen[int(a[i])] = int(order[i]) + 1
    wr = np.eye(4, dtype=np.float32)[view.wrapper[:n]]
    deg = (adj[:, :n, :n] > 0).sum(2).T
    return np.column_stack(
        [
            view.emb_pca[:n], view.risk_lr[:n], view.risk_guard[:n], view.phase[:n], wr,
            np.log1p(view.length[:n]) / 8.0, np.log1p(order), np.log1p(deg),
        ]
    ).astype(np.float32)


def _torch() -> Any:
    import torch

    torch.set_num_threads(1)  # small dense graphs; parallelism is over streams and seeds
    return torch


def build_gnn(kind: str, in_dim: int, hidden: int = 128) -> Any:
    """Two layers of typed message passing plus a linear read-out (one logit per node)."""
    torch = _torch()
    nn = torch.nn
    n_types = len(EDGE_TYPES)

    class Layer(nn.Module):  # type: ignore[misc, name-defined]
        def __init__(self, din: int, dout: int) -> None:
            super().__init__()
            self.kind = kind
            if kind == "sage":
                self.w_self = nn.Linear(din, dout // 2)
                self.w_type = nn.ModuleList([nn.Linear(din, dout // 2, bias=False) for _ in range(n_types)])
            else:
                self.w_self = nn.Linear(din, dout)
                self.w_type = nn.ModuleList([nn.Linear(din, dout, bias=False) for _ in range(n_types)])
            if kind == "gat":
                self.att = nn.Parameter(torch.zeros(n_types))
                self.a_src = nn.ModuleList([nn.Linear(dout, 1, bias=False) for _ in range(n_types)])
                self.a_dst = nn.ModuleList([nn.Linear(dout, 1, bias=False) for _ in range(n_types)])
            if kind == "gin":
                self.eps = nn.Parameter(torch.zeros(1))
                self.mlp = nn.Sequential(nn.Linear(dout, dout), nn.ReLU(), nn.Linear(dout, dout))

        def forward(self, h: Any, adj: Any) -> Any:
            msgs = []
            for t in range(n_types):
                a = adj[t]
                z = self.w_type[t](h)
                if self.kind == "gcn":
                    d = a.sum(1).clamp(min=1e-6).pow(-0.5)
                    msgs.append((d[:, None] * a * d[None, :]) @ z)
                elif self.kind == "sage":
                    msgs.append((a > 0).float() @ z / (a > 0).float().sum(1, keepdim=True).clamp(min=1.0))
                elif self.kind == "gat":
                    e = torch.nn.functional.leaky_relu(self.a_dst[t](z) + self.a_src[t](z).T, 0.2)
                    e = e.masked_fill(a <= 0, -1e9)
                    alpha = torch.softmax(e, dim=1) * (a > 0).any(1, keepdim=True)
                    msgs.append(alpha @ z)
                else:
                    msgs.append((a > 0).float() @ z)
            if self.kind == "sage":
                return torch.relu(torch.cat([self.w_self(h), sum(msgs)], dim=1))
            if self.kind == "gat":
                w = torch.softmax(self.att, dim=0)
                return torch.relu(self.w_self(h) + sum(w[t] * m for t, m in enumerate(msgs)))
            if self.kind == "gin":
                return torch.relu(self.mlp((1.0 + self.eps) * self.w_self(h) + sum(msgs)))
            return torch.relu(self.w_self(h) + sum(msgs))

    class Net(nn.Module):  # type: ignore[misc, name-defined]
        def __init__(self) -> None:
            super().__init__()
            self.l1 = Layer(in_dim, hidden)
            self.l2 = Layer(hidden, hidden)
            self.out = nn.Linear(hidden, 1)

        def forward(self, x: Any, adj: Any) -> Any:
            return self.out(self.l2(self.l1(x, adj), adj)).squeeze(-1)

    return Net()


@dataclass
class NodeModel:
    """Session classifier (target: the session belongs to an incident). ``kind`` picks the model."""

    kind: str = "gcn"  # gcn | sage | gat | gin | mlp | gbt
    seed: int = 0
    epochs: int = 50
    model: Any = None
    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    cache: dict[tuple, np.ndarray] = field(default_factory=dict, repr=False)

    def __getstate__(self) -> dict[str, Any]:
        state = {k: v for k, v in self.__dict__.items() if k != "cache"}
        if self.kind in GNN_KINDS and self.model is not None:
            state["model"] = {k: v.numpy() for k, v in self.model.state_dict().items()}
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.cache = {}
        if self.kind in GNN_KINDS and isinstance(self.model, dict):
            torch = _torch()
            net = build_gnn(self.kind, int(self.mean.shape[0]))  # type: ignore[union-attr]
            net.load_state_dict({k: torch.from_numpy(np.array(v)) for k, v in self.model.items()})
            self.model = net.eval()

    def fit(self, graphs: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> NodeModel:
        """``graphs``: list of (features, typed adjacency, node labels), prefix graphs of dev-train streams."""
        x_all = np.vstack([g[0] for g in graphs])
        y_all = np.concatenate([g[2] for g in graphs])
        self.mean, self.std = x_all.mean(0), x_all.std(0) + 1e-6
        if self.kind == "gbt":
            from sklearn.ensemble import GradientBoostingClassifier

            sub = np.random.default_rng(self.seed).choice(len(y_all), size=min(len(y_all), 40000), replace=False)
            self.model = GradientBoostingClassifier(
                n_estimators=200, max_depth=3, learning_rate=0.05, random_state=self.seed
            ).fit(x_all[sub], y_all[sub])
            return self
        if self.kind == "mlp":
            from sklearn.neural_network import MLPClassifier

            sub = np.random.default_rng(self.seed).choice(len(y_all), size=min(len(y_all), 60000), replace=False)
            self.model = MLPClassifier(
                hidden_layer_sizes=(128, 64), activation="relu", max_iter=200, random_state=self.seed
            ).fit((x_all[sub] - self.mean) / self.std, y_all[sub])
            return self
        torch = _torch()
        torch.manual_seed(self.seed)
        net = build_gnn(self.kind, x_all.shape[1])
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
        pos_weight = torch.tensor(float((y_all == 0).sum() / max((y_all == 1).sum(), 1)))
        data = [
            (torch.from_numpy((x - self.mean) / self.std).float(), torch.from_numpy(a).float(), torch.from_numpy(y).float())
            for x, a, y in graphs
        ]
        order = np.random.default_rng(self.seed)
        for _ in range(self.epochs):
            for i in order.permutation(len(data)):
                x, a, y = data[i]
                opt.zero_grad()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x, a), y, pos_weight=pos_weight)
                loss.backward()
                opt.step()
        self.model = net.eval()
        return self

    def predict(self, x: np.ndarray, adj: np.ndarray) -> np.ndarray:
        if self.kind == "gbt":
            return self.model.predict_proba(x)[:, 1]
        z = (x - self.mean) / self.std
        if self.kind == "mlp":
            return self.model.predict_proba(z)[:, 1]
        torch = _torch()
        with torch.inference_mode():
            return torch.sigmoid(self.model(torch.from_numpy(z).float(), torch.from_numpy(adj).float())).numpy()

    def node_probs(self, view: StreamView) -> np.ndarray:
        """(N_DAYS, n) incident probability of each past session, from the prefix graph of each day."""
        if view.key not in self.cache:
            self.cache.clear()
            adj = session_graph(view)
            p = np.zeros((N_DAYS, view.n), dtype=np.float32)
            for d, n in enumerate(view.day_end):
                if n:
                    p[d, :n] = self.predict(node_features(view, adj, n), adj[:, :n, :n])
            self.cache[view.key] = p
        return self.cache[view.key]


@dataclass
class NodeModelMonitor:
    """A5m / A5t / A5g: roll node probabilities up to chains and rank accounts."""

    node: NodeModel
    chain: Any = None  # a GraphHeuristicMonitor providing chains, or None for account chains
    pool: str = "max"
    option: str = "rep"
    name: str = "A5g"

    def run(self, view: StreamView) -> MonitorOutput:
        p = self.node.node_probs(view)
        groups = self.chain.chains(view) if self.chain is not None else account_groups(view)
        return rank_groups(view, groups, p.astype(float), self.option, self.pool)
