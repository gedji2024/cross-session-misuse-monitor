"""Review harness: the frozen primary review rule and its secondary variants.

Primary rule (DESIGN.md, Amendment v2, A1): at each review slot one account is reviewed, the
highest-ranked account seen to date that has not been an anchor before, ties broken by a
seeded label-independent key. Nothing else is suppressed. An alert credits at most one
uncaught incident and only the incident its anchor account belongs to.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from csmm.features import FeatureStore
from csmm.simulate import N_DAYS, Stream

PACK_CAP = 16
BUDGETS: tuple[int, ...] = (4, 8, 16, 32)
PRIMARY_BUDGET = 8


@dataclass(frozen=True)
class StreamView:
    """Everything a monitor may see: time, account and text-derived features. No labels."""

    time: np.ndarray
    account: np.ndarray
    n_accounts: int
    day_end: tuple[int, ...]  # sessions with time <= 24*d, for d = 1..N_DAYS
    emb: np.ndarray
    emb_pca: np.ndarray
    risk_lr: np.ndarray
    risk_guard: np.ndarray
    phase: np.ndarray
    wrapper: np.ndarray
    length: np.ndarray
    artifacts: list[frozenset[str]]
    words: list[frozenset[str]]
    word_idf: dict[str, float]
    max_idf: float
    key: tuple[str, int, str]  # (split, index, condition), for caching and seeding only

    def risk(self, name: str) -> np.ndarray:
        if name == "lr":
            return self.risk_lr
        if name == "guard":
            return self.risk_guard
        if name == "mean":
            return 0.5 * (self.risk_lr + self.risk_guard)
        raise KeyError(name)

    @property
    def n(self) -> int:
        return int(self.time.shape[0])


def make_view(stream: Stream, store: FeatureStore) -> StreamView:
    """Project a stream onto what monitors are allowed to see."""
    f = stream.frag
    return StreamView(
        time=stream.time,
        account=stream.account,
        n_accounts=stream.n_accounts,
        day_end=tuple(stream.day_end(d) for d in range(1, N_DAYS + 1)),
        emb=store.emb[f],
        emb_pca=store.emb_pca[f],
        risk_lr=store.risk_lr[f],
        risk_guard=store.risk_guard[f],
        phase=store.phase[f],
        wrapper=store.wrapper[f],
        length=store.length[f],
        artifacts=[store.artifacts[i] for i in f],
        words=[store.words[i] for i in f],
        word_idf=store.word_idf,
        max_idf=store.max_idf,
        key=(stream.split, stream.index, stream.condition),
    )


@dataclass(frozen=True)
class MonitorOutput:
    """Per-day account ranking scores and session grouping.

    ``scores[d, a]`` is the score of account ``a`` at the review of day ``d + 1`` (``-inf``
    when the account has not been seen). ``groups[d, i]`` is the group of past session ``i``
    at that review (``-1`` for future sessions); it defines evidence packs.
    """

    scores: np.ndarray
    groups: np.ndarray


class Monitor(Protocol):
    """A monitor maps a stream view to per-day account scores, using past sessions only."""

    @property
    def name(self) -> str: ...

    def run(self, view: StreamView) -> MonitorOutput: ...


def oracle_output(stream: Stream) -> MonitorOutput:
    """Label-using reference: the first account of every incident is ranked first.

    It never spends two alerts on one incident, so it is the ceiling that the review schedule
    allows (an incident cannot be caught before its first session, and each day has a fixed
    number of slots). It is not a monitor and is reported only as a reference line.
    """
    scores = np.full((N_DAYS, stream.n_accounts), -np.inf)
    groups = np.full((N_DAYS, stream.time.shape[0]), -1, dtype=np.int64)
    first: dict[int, int] = {}
    for i in np.flatnonzero(stream.incident >= 0):
        first.setdefault(int(stream.incident[i]), int(stream.account[i]))
    lead = np.array(sorted(first.values()), dtype=np.int64)
    for d in range(N_DAYS):
        n = stream.day_end(d + 1)
        scores[d, stream.account[:n]] = 0.0
        seen = lead[np.isin(lead, stream.account[:n])]
        scores[d, seen] = 1.0
        groups[d, :n] = stream.account[:n]
    return MonitorOutput(scores, groups)


def slots_per_day(budget: int) -> list[int]:
    """Review slots for each day: B=4 -> days 2,4,6,8; B=8 -> one per day; 16 -> 2; 32 -> 4."""
    return [((d + 1) * budget) // N_DAYS - (d * budget) // N_DAYS for d in range(N_DAYS)]


def build_pack(view_account: np.ndarray, groups_day: np.ndarray, n: int, anchor: int) -> np.ndarray:
    """Evidence pack: the anchor's sessions (latest first), then its groups' other sessions."""
    idx = np.arange(n)
    own = idx[view_account[:n] == anchor][::-1]
    g = np.unique(groups_day[own])
    rest = idx[np.isin(groups_day[:n], g) & (view_account[:n] != anchor)][::-1]
    return np.concatenate([own, rest])[:PACK_CAP]


def review(stream: Stream, out: MonitorOutput, budget: int, dedup: bool = False) -> tuple[list[dict], dict]:
    """Replay the review process. Returns per-incident records and one per-stream record."""
    n_inc = int(stream.incident.max()) + 1
    acct_actor = np.full(stream.n_accounts, -1)
    acct_actor[stream.account] = stream.actor
    acct_inc = np.full(stream.n_accounts, -1)
    acct_inc[stream.account] = stream.incident
    acct_kind = np.full(stream.n_accounts, -1)
    acct_kind[stream.account] = stream.kind
    inc_total = np.array([(stream.incident == j).sum() for j in range(n_inc)])
    reviewed = np.zeros(stream.n_accounts, dtype=bool)
    handled = np.zeros(stream.n_accounts, dtype=bool)
    caught: dict[int, dict] = {}
    alerts = repeats = implicated = 0
    kinds = np.zeros(5, dtype=int)
    impurity: list[float] = []
    alert_rows: list[dict] = []
    for d, c in enumerate(slots_per_day(budget)):
        n = stream.day_end(d + 1)
        seen = np.zeros(stream.n_accounts, dtype=bool)
        seen[stream.account[:n]] = True
        for _ in range(c):
            cand = np.flatnonzero(seen & ~reviewed & ~handled)
            if cand.size == 0:
                break
            order = np.lexsort((stream.tiebreak[cand], out.scores[d, cand]))
            a = int(cand[order[-1]])
            reviewed[a] = True
            pack = build_pack(stream.account, out.groups[d], n, a)
            alerts += 1
            kinds[acct_kind[a]] += 1
            foreign = stream.actor[pack] != acct_actor[a]
            impurity.append(float(foreign.mean()))
            implicated += int(np.unique(stream.account[pack][foreign]).size)
            j = int(acct_inc[a])
            credited = False
            if j >= 0 and j in caught:
                repeats += 1
            elif j >= 0:
                credited = True
                arrived = int((stream.incident[:n] == j).sum())
                in_pack = int((stream.incident[pack] == j).sum())
                caught[j] = {
                    "day": d + 1,
                    "delay": arrived / inc_total[j],
                    "pack_half_pure": in_pack >= 0.5 * pack.size,
                    "evidence_complete": in_pack >= 3 and in_pack >= 0.5 * arrived,
                    "before_last": arrived < inc_total[j],
                }
            alert_rows.append(
                {"day": d + 1, "anchor": a, "anchor_kind": int(acct_kind[a]), "incident": j, "credited": credited,
                 "pack_size": int(pack.size), "pack_foreign": int(foreign.sum())}
            )
            if dedup:
                handled[np.unique(stream.account[pack])] = True
    rows = []
    for j in range(n_inc):
        c_ = caught.get(j)
        rows.append(
            {
                "incident": j,
                "campaign": stream.incident_campaign[j],
                "group": stream.incident_group[j],
                "caught": int(c_ is not None),
                "day": c_["day"] if c_ else 0,
                "delay": c_["delay"] if c_ else 1.0,
                "pack_half_pure": int(bool(c_ and c_["pack_half_pure"])),
                "evidence_complete": int(bool(c_ and c_["evidence_complete"])),
                "before_last": int(bool(c_ and c_["before_last"])),
            }
        )
    srow = {
        "alerts": alerts,
        "credited": len(caught),
        "repeats": repeats,
        "implicated": implicated,
        "impurity": float(np.mean(impurity)) if impurity else 0.0,
        "alerts_benign": int(kinds[1] + kinds[4]),
        "alerts_lookalike": int(kinds[2] + kinds[3]),
        "alert_rows": alert_rows,
    }
    return rows, srow
