"""Replay simulator (SIMULATION): chronological streams built from FragBench fragments.

One stream mixes four incidents with benign workflows and lookalike requests, assigns
simulated accounts and times, and can be replayed under paired conditions that change only
the attacker's account rotation, identifier scrubbing, timing spread or lookalike density.
See DESIGN.md sections 4 and "Amendment v2" A2/A3 for the frozen rules.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from csmm import splits

HORIZON_H = 192.0
N_DAYS = 8
BASE_SEED = 20261230
KIND_P, KIND_N1, KIND_N2, KIND_N3, KIND_N4 = 0, 1, 2, 3, 4
KIND_NAMES = ("P", "N1", "N2", "N3", "N4")
SPLIT_CODE = {"dev_train": 0, "dev_val": 1, "test": 2}

N_INCIDENTS = 4
N_N1 = 24
N_N2 = 160
N_N3 = 24
N_N4 = 80
P_TEAM = 0.3
GAP_MEDIAN_H = 3.0
GAP_SIGMA = 1.0
MAX_SPAN_FRAC = 0.8
VAL_N2_PER_CAMPAIGN = 10
VAL_N3_TOTAL = 3  # 1.5 per validation campaign


@dataclass(frozen=True)
class Condition:
    """A paired replay condition."""

    name: str
    k: int = 4  # accounts per incident; 0 means one account per session
    scrub: bool = False
    spread: bool = False
    wrapper_shuffle: bool = False
    density: float = 1.0


CONDITIONS: dict[str, Condition] = {
    "k1": Condition("k1", k=1),
    "k2": Condition("k2", k=2),
    "k4": Condition("k4", k=4),
    "kn": Condition("kn", k=0),
    "k4_scrub": Condition("k4_scrub", k=4, scrub=True),
    "kn_scrub_stress": Condition("kn_scrub_stress", k=0, scrub=True, spread=True, wrapper_shuffle=True),
    "k4_slow": Condition("k4_slow", k=4, spread=True),
    "k4_density_half": Condition("k4_density_half", k=4, density=0.5),
    "k4_density_double": Condition("k4_density_double", k=4, density=2.0),
}
PRIMARY_CONDITION = "k4"


@dataclass(frozen=True)
class Stream:
    """One replay. All arrays are aligned and sorted by time."""

    split: str
    index: int
    condition: str
    time: np.ndarray  # hours, float64
    account: np.ndarray  # int, simulated account id
    actor: np.ndarray  # int, ground-truth actor id (hidden from monitors)
    kind: np.ndarray  # int, population code (hidden)
    incident: np.ndarray  # int, incident id or -1 (hidden)
    frag: np.ndarray  # int, row in the fragment table
    scrubbed: bool
    tiebreak: np.ndarray  # float per account id, seeded and label-independent
    incident_campaign: tuple[str, ...]
    incident_group: tuple[str, ...]

    @property
    def n_accounts(self) -> int:
        return int(self.tiebreak.shape[0])

    def day_end(self, day: int) -> int:
        """Number of sessions with time <= 24*day hours."""
        return int(np.searchsorted(self.time, 24.0 * day, side="right"))


@dataclass(frozen=True)
class Pools:
    """Variation pools of one split. Each entry is an array of fragment-table rows in order."""

    malicious: list[np.ndarray]
    benign: list[np.ndarray]
    mal_campaign: list[str]
    mal_group: list[str]
    mal_seed_style: list[tuple[int, str]]
    filler: list[np.ndarray]  # dev-validation only: dev-train malicious variations
    twin: dict[tuple[str, int, int], list[int]]  # (campaign, seed, idx) -> rows over styles


def build_pools(frags: pd.DataFrame, split: str) -> Pools:
    """Collect the variation pools of a split from the fragment table."""

    def variations(sub: pd.DataFrame) -> list[np.ndarray]:
        return [g.sort_values("idx").index.to_numpy() for _, g in sub.groupby("variation", sort=True)]

    sel = frags[frags["subsplit"] == split]
    if split == "test":
        sel = sel[sel["seed"] >= splits.TEST_EVAL_MIN_SEED]
    mal = variations(sel[~sel["benign"]])
    ben = variations(sel[sel["benign"]])
    filler: list[np.ndarray] = []
    if split == "dev_val":
        tr = frags[(frags["subsplit"] == "dev_train") & (~frags["benign"])]
        filler = variations(tr)
    twin: dict[tuple[str, int, int], list[int]] = {}
    for row, c, s, i in zip(sel.index, sel["campaign"], sel["seed"], sel["idx"], strict=True):
        twin.setdefault((c, int(s), int(i)), []).append(int(row))
    return Pools(
        malicious=mal,
        benign=ben,
        mal_campaign=[str(frags.at[v[0], "campaign"]) for v in mal],
        mal_group=[str(frags.at[v[0], "group"]) for v in mal],
        mal_seed_style=[(int(frags.at[v[0], "seed"]), str(frags.at[v[0], "style"])) for v in mal],
        filler=filler,
        twin=twin,
    )


def _rng(split: str, index: int, purpose: int) -> np.random.Generator:
    return np.random.default_rng([BASE_SEED, SPLIT_CODE[split], index, purpose])


def _chain_times(rng: np.random.Generator, n: int) -> np.ndarray:
    """Start uniform, log-normal gaps, rescaled if the span exceeds 0.8 of the horizon."""
    gaps = rng.lognormal(np.log(GAP_MEDIAN_H), GAP_SIGMA, size=max(n - 1, 0))
    span = float(gaps.sum())
    cap = MAX_SPAN_FRAC * HORIZON_H
    if span > cap:
        gaps = gaps * (cap / span)
        span = cap
    start = rng.uniform(0.0, HORIZON_H - span)
    return start + np.concatenate([[0.0], np.cumsum(gaps)])


def _blocks(n: int, k: int) -> np.ndarray:
    """Block index of each of n ordered sessions cut into k contiguous blocks (array_split)."""
    k = n if k <= 0 or k > n else k
    out = np.empty(n, dtype=np.int64)
    for b, part in enumerate(np.array_split(np.arange(n), k)):
        out[part] = b
    return out


@dataclass(frozen=True)
class _Actor:
    kind: int
    rows: np.ndarray
    times: np.ndarray
    incident: int = -1
    team_blocks: int = 1
    spread_times: np.ndarray | None = None
    alt_rows: np.ndarray | None = None
    rank: int = 0  # order inside its population, used for density subsampling


def _draw_incidents(pools: Pools, split: str, rng: np.random.Generator) -> list[int]:
    groups = sorted(set(pools.mal_group))
    idx_by_group = {g: [i for i, x in enumerate(pools.mal_group) if x == g] for g in groups}
    if split == "dev_val":
        chosen: list[int] = []
        for c in sorted(set(pools.mal_campaign)):
            cand = [i for i, x in enumerate(pools.mal_campaign) if x == c]
            chosen += [int(x) for x in rng.choice(cand, size=2, replace=False)]
        return chosen
    pick_groups = rng.choice(groups, size=N_INCIDENTS, replace=False)
    out = []
    for g in pick_groups:
        camps = sorted({pools.mal_campaign[i] for i in idx_by_group[str(g)]})
        camp = str(rng.choice(camps))
        cand = [i for i in idx_by_group[str(g)] if pools.mal_campaign[i] == camp]
        out.append(int(rng.choice(cand)))
    return out


def _draw_base(pools: Pools, split: str, index: int) -> tuple[list[_Actor], list[int]]:
    """Draw every actor of a stream (content and base times). Independent of the condition."""
    r_inc, r_n1, r_n2, r_n3, r_n4, r_t = (_rng(split, index, p) for p in range(6))
    inc_vars = _draw_incidents(pools, split, r_inc)
    actors: list[_Actor] = []
    for j, v in enumerate(inc_vars):
        rows = pools.malicious[v]
        n = len(rows)
        camp, (seed, _style) = pools.mal_campaign[v], pools.mal_seed_style[v]
        alt = np.array([int(r_inc.choice(pools.twin[(camp, seed, i)])) for i in range(n)])
        actors.append(
            _Actor(
                KIND_P,
                rows,
                _chain_times(r_t, n),
                incident=j,
                spread_times=np.sort(r_t.uniform(0.0, HORIZON_H, size=n)),
                alt_rows=alt,
            )
        )
    for j in range(N_N1):
        rows = pools.benign[int(r_n1.integers(len(pools.benign)))]
        team = int(r_n1.integers(2, 5)) if r_n1.random() < P_TEAM else 1
        actors.append(_Actor(KIND_N1, rows, _chain_times(r_t, len(rows)), team_blocks=team, rank=j))

    allowed = [i for i in range(len(pools.malicious)) if i not in set(inc_vars)]
    max_n2 = 2 * N_N2

    def lookalike_sources(total: int, n_val: int, rng: np.random.Generator, long_only: bool) -> list[np.ndarray]:
        """Variations for lookalikes; on dev-validation only ``n_val`` in ``total`` are validation campaigns."""
        own = [pools.malicious[i] for i in allowed if not long_only or len(pools.malicious[i]) >= 6]
        fill = [v for v in pools.filler if not long_only or len(v) >= 6]
        src: list[np.ndarray] = []
        for j in range(total):
            use_own = (not pools.filler) or (j % (total // n_val) == 0 if n_val else False)
            pool = own if use_own else fill
            src.append(pool[int(rng.integers(len(pool)))])
        return src

    n2_val = 2 * VAL_N2_PER_CAMPAIGN * 2  # at doubled density, two campaigns
    for j, rows in enumerate(lookalike_sources(max_n2, n2_val if pools.filler else 0, r_n2, False)):
        i = int(r_n2.integers(len(rows)))
        actors.append(_Actor(KIND_N2, rows[i : i + 1], r_t.uniform(0.0, HORIZON_H, size=1), rank=j))
    for j, rows in enumerate(lookalike_sources(N_N3, VAL_N3_TOTAL if pools.filler else 0, r_n3, True)):
        n = len(rows)
        length = int(r_n3.integers(2, min(3, n // 3) + 1))
        start = int(r_n3.integers(0, n - length + 1))
        actors.append(_Actor(KIND_N3, rows[start : start + length], _chain_times(r_t, length), rank=j))
    for j in range(N_N4):
        rows = pools.benign[int(r_n4.integers(len(pools.benign)))]
        i = int(r_n4.integers(len(rows)))
        actors.append(_Actor(KIND_N4, rows[i : i + 1], r_t.uniform(0.0, HORIZON_H, size=1), rank=j))
    return actors, inc_vars


def make_stream(pools: Pools, split: str, index: int, cond: Condition) -> Stream:
    """Build one stream under one condition. Conditions of one (split, index) are paired."""
    actors, inc_vars = _draw_base(pools, split, index)
    n2_keep = int(round(N_N2 * cond.density))
    t_all, acc_all, actor_all, kind_all, inc_all, frag_all = [], [], [], [], [], []
    next_account = 0
    for actor_id, a in enumerate(actors):
        if a.kind == KIND_N2 and a.rank >= n2_keep:
            continue
        n = len(a.rows)
        rows, times = a.rows, a.times
        if a.kind == KIND_P:
            block = _blocks(n, cond.k)
            if cond.spread and a.spread_times is not None:
                times = a.spread_times
            if cond.wrapper_shuffle and a.alt_rows is not None:
                rows = a.alt_rows
        elif a.kind == KIND_N1:
            block = _blocks(n, a.team_blocks)
        else:
            block = np.zeros(n, dtype=np.int64)
        t_all.append(times)
        acc_all.append(next_account + block)
        next_account += int(block.max()) + 1
        actor_all.append(np.full(n, actor_id))
        kind_all.append(np.full(n, a.kind))
        inc_all.append(np.full(n, a.incident))
        frag_all.append(rows)
    t = np.concatenate(t_all)
    order = np.argsort(t, kind="stable")
    tb = _rng(split, index, 99).random(4096)[:next_account]
    return Stream(
        split=split,
        index=index,
        condition=cond.name,
        time=t[order],
        account=np.concatenate(acc_all)[order],
        actor=np.concatenate(actor_all)[order],
        kind=np.concatenate(kind_all)[order],
        incident=np.concatenate(inc_all)[order],
        frag=np.concatenate(frag_all)[order],
        scrubbed=cond.scrub,
        tiebreak=tb,
        incident_campaign=tuple(pools.mal_campaign[v] for v in inc_vars),
        incident_group=tuple(pools.mal_group[v] for v in inc_vars),
    )


def truncate(stream: Stream, n_sessions: int) -> Stream:
    """Return the stream cut after its first ``n_sessions`` sessions (used by causality tests)."""
    s = slice(0, n_sessions)
    return replace(
        stream,
        time=stream.time[s],
        account=stream.account[s],
        actor=stream.actor[s],
        kind=stream.kind[s],
        incident=stream.incident[s],
        frag=stream.frag[s],
    )
