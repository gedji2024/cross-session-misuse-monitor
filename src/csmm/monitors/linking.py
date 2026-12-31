"""Cross-account monitors built on past-only pair evidence.

* ``pair_features``: for every ordered pair (i earlier than j), evidence that the two sessions
  come from the same actor, computed from sessions that arrived no later than j.
* ``Linker``: a classifier of "same actor" fitted on dev-train streams only.
* ``LinkedEvidenceMonitor`` (LEA): each arriving session may attach its account to the
  component of its best-matching earlier session from another account, if the link
  probability reaches a threshold; component evidence is pooled.
* Baselines: online embedding clustering (A3, in the spirit of Brown et al.), distinct-account
  rare-tag counting (A3c, in the spirit of Aqrawi and Abbasi) and a hand-weighted graph with
  union-find chains (A5h, in the spirit of the FragBench chain identification step).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from csmm.monitors.base import DEMOTE, NEG, rank_groups, spread
from csmm.replay import MonitorOutput, StreamView
from csmm.simulate import N_DAYS

PAIR_FEATURES = ("art_w", "art_n", "cos", "word", "log_dt", "same_wrapper", "phase_dot", "both_art")
NO_ART = (2, 4, 5, 6)  # columns kept by the linker without artifact and rare-token features


def artifact_overlap(view: StreamView) -> tuple[np.ndarray, np.ndarray]:
    """Rarity-weighted and raw counts of shared artifact tokens, with past-only frequencies.

    A token shared by sessions i < j weighs 1 / (number of sessions up to j that carry the
    token, minus one), so a token seen in exactly these two sessions weighs 1 and a token seen
    everywhere weighs almost nothing.
    """
    n = view.n
    w = np.zeros((n, n), dtype=np.float32)
    c = np.zeros((n, n), dtype=np.float32)
    posting: dict[str, list[int]] = {}
    for j in range(n):
        for tok in view.artifacts[j]:
            past = posting.setdefault(tok, [])
            if past:
                w[past, j] += 1.0 / len(past)
                c[past, j] += 1.0
            past.append(j)
    return w, c


def word_overlap(view: StreamView) -> np.ndarray:
    """IDF-weighted cosine between content-word sets (IDF fitted on dev-train requests)."""
    from scipy import sparse

    vocab: dict[str, int] = {}
    rows, cols, vals = [], [], []
    for i, ws in enumerate(view.words):
        for w in ws:
            rows.append(i)
            cols.append(vocab.setdefault(w, len(vocab)))
            vals.append(view.word_idf.get(w, view.max_idf))
    m = sparse.csr_matrix((vals, (rows, cols)), shape=(view.n, max(len(vocab), 1)), dtype=np.float64)
    norm = np.sqrt(np.asarray(m.multiply(m).sum(1)).ravel())
    norm[norm == 0] = 1.0
    m = sparse.diags(1.0 / norm) @ m
    return np.asarray((m @ m.T).todense(), dtype=np.float32)


def pair_features(view: StreamView) -> np.ndarray:
    """Return (n, n, F) pair evidence; entry [i, j] is meaningful for i < j only."""
    n = view.n
    art_w, art_n = artifact_overlap(view)
    has = np.array([len(a) > 0 for a in view.artifacts], dtype=np.float32)
    f = np.empty((n, n, len(PAIR_FEATURES)), dtype=np.float32)
    f[..., 0] = np.minimum(art_w, 3.0)
    f[..., 1] = np.minimum(art_n, 5.0)
    f[..., 2] = view.emb @ view.emb.T
    f[..., 3] = word_overlap(view)
    f[..., 4] = np.log1p(np.abs(view.time[None, :] - view.time[:, None]))
    f[..., 5] = view.wrapper[:, None] == view.wrapper[None, :]
    f[..., 6] = view.phase @ view.phase.T
    f[..., 7] = has[:, None] * has[None, :]
    return f


class PairCache:
    """Per-process cache of pair features and link probabilities, keyed by stream."""

    def __init__(self, max_items: int = 8) -> None:
        self.feats: dict[tuple, np.ndarray] = {}
        self.max_items = max_items

    def get(self, view: StreamView) -> np.ndarray:
        if view.key not in self.feats:
            if len(self.feats) >= self.max_items:
                self.feats.pop(next(iter(self.feats)))
            self.feats[view.key] = pair_features(view)
        return self.feats[view.key]


PAIRS = PairCache()


@dataclass
class Linker:
    """Same-actor pair classifier. ``kind``: ``lr`` (logistic), ``gbt`` (LightGBM) or ``art``."""

    kind: str = "gbt"
    columns: tuple[int, ...] = tuple(range(len(PAIR_FEATURES)))
    seed: int = 0
    model: Any = None
    _cache: tuple[tuple, np.ndarray] | None = field(default=None, repr=False, compare=False)

    def fit(self, x: np.ndarray, y: np.ndarray) -> Linker:
        if self.kind == "art":
            return self
        x = x[:, self.columns]
        if self.kind == "lr":
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler

            self.model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(x, y)
        else:
            import lightgbm as lgb

            self.model = lgb.LGBMClassifier(
                n_estimators=200, num_leaves=15, learning_rate=0.05, min_child_samples=20, subsample=0.8,
                subsample_freq=1, colsample_bytree=0.8, random_state=self.seed, n_jobs=1, verbose=-1,
            ).fit(x, y)
        return self

    def predict(self, feats: np.ndarray) -> np.ndarray:
        """Link probability for an (n, n, F) feature block; returns (n, n), filled for i < j only."""
        n = feats.shape[0]
        if self.kind == "art":
            return np.minimum(feats[..., 0], 1.0)  # rarity-weighted artifact overlap only
        iu, ju = np.triu_indices(n, k=1)
        out = np.zeros((n, n), dtype=np.float32)
        if iu.size:
            out[iu, ju] = self.model.predict_proba(feats[iu, ju][:, self.columns])[:, 1]
        return out

    def link_prob(self, view: StreamView) -> np.ndarray:
        """Link probabilities of a stream, cached for the most recent stream only."""
        if self._cache is None or self._cache[0] != view.key:
            self._cache = (view.key, self.predict(PAIRS.get(view)))
        return self._cache[1]


def sample_pairs(
    view: StreamView, actor: np.ndarray, feats: np.ndarray, rng: np.random.Generator, n_neg: int = 20000
) -> tuple[np.ndarray, np.ndarray]:
    """Training pairs from one dev-train stream: cross-account pairs, target = same actor."""
    iu, ju = np.triu_indices(view.n, k=1)
    cross = view.account[iu] != view.account[ju]
    iu, ju = iu[cross], ju[cross]
    y = (actor[iu] == actor[ju]).astype(np.int64)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    neg = rng.choice(neg, size=min(n_neg, neg.size), replace=False)
    keep = np.concatenate([pos, neg])
    return feats[iu[keep], ju[keep]], y[keep]


def best_link_components(view: StreamView, prob: np.ndarray, tau: float) -> np.ndarray:
    """Online grouping. Returns per-day component ids, shape (N_DAYS, n), -1 for the future.

    Accounts are atomic. When session j arrives, its account may be merged with the component
    of the single earlier session from another account with the highest link probability, if
    that probability is at least ``tau``. Decisions are never revised.
    """
    n = view.n
    parent = np.arange(n)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    last_of_account: dict[int, int] = {}
    out = np.full((N_DAYS, n), -1, dtype=np.int64)
    day = 0
    for j in range(n + 1):
        while day < N_DAYS and j == view.day_end[day]:
            out[day, :j] = [find(i) for i in range(j)]
            day += 1
        if j == n:
            break
        a = int(view.account[j])
        if a in last_of_account:
            parent[find(j)] = find(last_of_account[a])
        last_of_account[a] = j
        if j and np.isfinite(tau):
            p = np.where(view.account[:j] != a, prob[:j, j], -1.0)
            i = int(np.argmax(p))
            if p[i] >= tau:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
    return out


def threshold_components(view: StreamView, edge: np.ndarray) -> np.ndarray:
    """Union-find chains over all past edges (boolean (n, n), read for i < j), per day."""
    n = view.n
    parent = np.arange(n)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    last_of_account: dict[int, int] = {}
    out = np.full((N_DAYS, n), -1, dtype=np.int64)
    day = 0
    for j in range(n + 1):
        while day < N_DAYS and j == view.day_end[day]:
            out[day, :j] = [find(i) for i in range(j)]
            day += 1
        if j == n:
            break
        a = int(view.account[j])
        if a in last_of_account:
            parent[find(j)] = find(last_of_account[a])
        last_of_account[a] = j
        for i in np.flatnonzero(edge[:j, j]):
            ri, rj = find(int(i)), find(j)
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)
    return out


def evidence(view: StreamView, local: str, offset: float = 0.0) -> np.ndarray:
    """Per-session evidence: local score above an offset (0 keeps the raw score)."""
    e = view.risk(local)
    return np.maximum(e - offset, 0.0) if offset > 0 else e


@dataclass
class LinkedEvidenceMonitor:
    """First LEA design (kept as the ablation ``LEA_components``): hard online components.

    Each arriving session may attach its account to the component of its best-matching
    earlier session; component evidence is summed. With ``tau = inf`` it links nothing and is
    the account-bound arm ``LEA_acct``.
    """

    linker: Linker
    tau: float = 0.5
    local: str = "mean"
    offset: float = 0.0
    option: str = "rep"
    name: str = "LEA_components"

    def run(self, view: StreamView) -> MonitorOutput:
        if np.isfinite(self.tau):
            groups = best_link_components(view, self.linker.link_prob(view), self.tau)
        else:
            groups = best_link_components(view, np.zeros((1, 1), dtype=np.float32), np.inf)
        return rank_groups(view, groups, evidence(view, self.local, self.offset), self.option)


@dataclass
class ClusterMonitor:
    """A3: online embedding clustering across accounts, cluster evidence pooled.

    Each session joins the nearest running centroid if the cosine is at least ``theta``,
    otherwise it starts a cluster. Clusters group *topics*; they carry no account logic.
    """

    theta: float = 0.7
    local: str = "mean"
    option: str = "rep"
    name: str = "A3_cluster"

    def run(self, view: StreamView) -> MonitorOutput:
        n = view.n
        cent = np.zeros((n, view.emb.shape[1]), dtype=np.float32)
        size = np.zeros(n)
        k = 0
        assign = np.empty(n, dtype=np.int64)
        for j in range(n):
            x = view.emb[j]
            if k:
                sim = cent[:k] @ x / np.maximum(np.linalg.norm(cent[:k], axis=1), 1e-9)
                c = int(np.argmax(sim))
                if sim[c] >= self.theta:
                    cent[c] += x
                    size[c] += 1
                    assign[j] = c
                    continue
            cent[k] = x
            size[k] = 1
            assign[j] = k
            k += 1
        groups = np.full((N_DAYS, n), -1, dtype=np.int64)
        for d, m in enumerate(view.day_end):
            groups[d, :m] = assign[:m]
        return rank_groups(view, groups, evidence(view, self.local), self.option)


@dataclass
class TagCounterMonitor:
    """A3c: label-free counting of distinct accounts behind a rare tag.

    Tags are artifact tokens (optionally plus rare content words). A tag is eligible when it
    has been used by 2 to ``cmax`` distinct accounts so far. Sessions sharing an eligible tag
    form a group; the group is scored by its number of distinct accounts (``count``), by that
    count times its mean local score (``count_risk``) or by its summed local score (``sum``).
    """

    words: bool = False
    cmax: int = 8
    score: str = "count"
    option: str = "rep"
    min_idf_frac: float = 0.8
    name: str = "A3c_tagcount"

    def run(self, view: StreamView) -> MonitorOutput:
        n = view.n
        thr = self.min_idf_frac * view.max_idf
        tags: list[set[str]] = []
        for i in range(n):
            t = set(view.artifacts[i])
            if self.words:
                t |= {"w:" + w for w in view.words[i] if view.word_idf.get(w, view.max_idf) >= thr}
            tags.append(t)
        risk = view.risk("lr")
        groups = np.full((N_DAYS, n), -1, dtype=np.int64)
        scores = np.full((N_DAYS, view.n_accounts), NEG)
        for d, m in enumerate(view.day_end):
            if m == 0:
                continue
            users: dict[str, set[int]] = {}
            members: dict[str, list[int]] = {}
            for i in range(m):
                for tag in tags[i]:
                    users.setdefault(tag, set()).add(int(view.account[i]))
                    members.setdefault(tag, []).append(i)
            parent = np.arange(m)

            def find(x: int, parent: np.ndarray = parent) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = int(parent[x])
                return x

            last: dict[int, int] = {}
            for i in range(m):
                a = int(view.account[i])
                if a in last:
                    parent[find(i)] = find(last[a])
                last[a] = i
            for tag, us in users.items():
                if 2 <= len(us) <= self.cmax:
                    mem = members[tag]
                    r0 = find(mem[0])
                    for i in mem[1:]:
                        ri = find(i)
                        if ri != r0:
                            parent[max(ri, r0)] = min(ri, r0)
                            r0 = min(ri, r0)
            g = np.array([find(i) for i in range(m)])
            groups[d, :m] = g
            uniq, inv = np.unique(g, return_inverse=True)
            acc = view.account[:m]
            n_acc = np.array([np.unique(acc[inv == u]).size for u in range(uniq.size)], dtype=float)
            mean_r = np.bincount(inv, weights=risk[:m]) / np.bincount(inv)
            if self.score == "count":
                gs = n_acc + 1e-3 * mean_r
            elif self.score == "count_risk":
                gs = n_acc * mean_r
            else:
                gs = np.bincount(inv, weights=risk[:m])
            own = np.full(view.n_accounts, NEG)
            if self.score == "sum":
                own = np.bincount(acc, weights=risk[:m], minlength=view.n_accounts).astype(float)
                own[np.bincount(acc, minlength=view.n_accounts) == 0] = NEG
            else:
                np.maximum.at(own, acc, (1.0 if self.score == "count_risk" else 1e-3) * risk[:m])
                if self.score == "count":
                    own = np.where(np.isfinite(own), 1.0 + own, NEG)
            scores[d] = spread(self.option, acc, inv, gs, own)
        return MonitorOutput(scores, groups)


@dataclass
class GraphHeuristicMonitor:
    """A5h: hand-weighted typed graph and union-find chains, chain evidence pooled.

    An edge is strong when the rarity-weighted artifact overlap reaches ``art_min``; a weak
    content edge needs two agreeing cues (embedding cosine and rare-word overlap).
    """

    art_min: float = 0.5
    cos_min: float = 0.7
    word_min: float = 0.3
    local: str = "mean"
    option: str = "rep"
    name: str = "A5h_graph"

    def chains(self, view: StreamView) -> np.ndarray:
        f = PAIRS.get(view)
        edge = (f[..., 0] >= self.art_min) | ((f[..., 2] >= self.cos_min) & (f[..., 3] >= self.word_min))
        return threshold_components(view, edge)

    def run(self, view: StreamView) -> MonitorOutput:
        return rank_groups(view, self.chains(view), evidence(view, self.local), self.option)


@dataclass
class NeighbourEvidenceMonitor:
    """LEA (revised on dev, Amendment v3): one-hop pooling of linked accounts, no chaining.

    At each review, the link between two accounts is the highest link probability between
    any of their past sessions. An account pools its own evidence with the evidence of the
    accounts linked to it at ``tau`` or more (weighted by the link probability to the power
    ``gamma``). Each account then points to the best-scoring account of its neighbourhood;
    an account that points elsewhere is demoted, so that one actor is not reviewed several
    times. Nothing is stored between reviews except past sessions, and no review outcome is
    used.
    """

    linker: Linker
    tau: float = 0.9
    local: str = "lr"
    offset: float = 0.0
    gamma: float = 1.0
    demote: bool = True
    name: str = "LEA"

    def run(self, view: StreamView) -> MonitorOutput:
        prob = self.linker.link_prob(view)
        e = evidence(view, self.local, self.offset)
        scores = np.full((N_DAYS, view.n_accounts), NEG)
        groups = np.full((N_DAYS, view.n), -1, dtype=np.int64)
        for d, n in enumerate(view.day_end):
            if n == 0:
                continue
            ids, inv = np.unique(view.account[:n], return_inverse=True)
            m = ids.size
            p = np.maximum(prob[:n, :n], prob[:n, :n].T)
            order = np.argsort(inv, kind="stable")
            starts = np.searchsorted(inv[order], np.arange(m))
            sess_acc = np.maximum.reduceat(p[:, order], starts, axis=1)  # (n, m): session to account
            link = np.maximum.reduceat(sess_acc[order], starts, axis=0)  # (m, m): account to account
            np.fill_diagonal(link, 0.0)
            own = np.bincount(inv, weights=e[:n], minlength=m)
            near = link >= self.tau
            weight = np.where(near, link**self.gamma if self.gamma else 1.0, 0.0)
            pooled = own + weight @ own
            cand = np.where(near, pooled[None, :], NEG)
            cand[np.arange(m), np.arange(m)] = pooled + 1e-9
            head = np.argmax(cand, axis=1)
            for _ in range(8):
                head = head[head]
            demoted = head != np.arange(m)
            final = pooled.copy()
            if self.demote:
                final[demoted] = own[demoted] - DEMOTE
            else:
                final[demoted] = own[demoted]
            scores[d, ids] = final
            groups[d, :n] = ids[head[inv]]
        return MonitorOutput(scores, groups)
