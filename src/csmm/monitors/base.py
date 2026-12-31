"""Shared helpers: per-day pooling by account and by group, and ranking options."""

from __future__ import annotations

import numpy as np

from csmm.replay import MonitorOutput, StreamView
from csmm.simulate import N_DAYS

NEG = -np.inf


def account_groups(view: StreamView) -> np.ndarray:
    """Grouping used by account-bound monitors: one group per account."""
    g = np.full((N_DAYS, view.n), -1, dtype=np.int64)
    for d, n in enumerate(view.day_end):
        g[d, :n] = view.account[:n]
    return g


def static_groups(view: StreamView, assign: np.ndarray) -> np.ndarray:
    """Per-day grouping for monitors whose assignment is fixed when a session arrives."""
    g = np.full((N_DAYS, view.n), -1, dtype=np.int64)
    for d, n in enumerate(view.day_end):
        g[d, :n] = assign[:n]
    return g


def pool_by(index: np.ndarray, values: np.ndarray, size: int, pool: str) -> np.ndarray:
    """Pool ``values`` by integer ``index`` with ``sum`` or ``max``; empty bins give ``-inf``."""
    if pool == "sum":
        out = np.bincount(index, weights=values, minlength=size).astype(float)
        out[np.bincount(index, minlength=size) == 0] = NEG
        return out
    out = np.full(size, NEG)
    np.maximum.at(out, index, values)
    return out


def account_scores(view: StreamView, evidence: np.ndarray, pool: str = "sum") -> np.ndarray:
    """Per-day account score from the account's own past sessions."""
    s = np.full((N_DAYS, view.n_accounts), NEG)
    for d, n in enumerate(view.day_end):
        if n:
            s[d] = pool_by(view.account[:n], evidence[:n], view.n_accounts, pool)
    return s


DEMOTE = 1.0e3
OPTIONS = ("all", "rep", "top", "top_demote")


def spread(option: str, acc: np.ndarray, inv: np.ndarray, gscore: np.ndarray, own: np.ndarray) -> np.ndarray:
    """Turn group scores into account scores (one review day).

    ``acc``: account of each past session; ``inv``: group index of each past session;
    ``gscore``: score of each group; ``own``: account score from the account's own sessions
    (``-inf`` when unseen). Options:

    * ``all``: every account inherits the best score of its groups;
    * ``rep``: only the earliest account of a group receives the group score;
    * ``top``: only the group's account with the highest own score receives it;
    * ``top_demote``: as ``top``, and the other accounts of a multi-account group are pushed
      below every non-demoted account (the monitor's own way of not reviewing one group
      several times).

    Under ``rep`` and ``top`` the other accounts keep their own score.
    """
    n = acc.shape[0]
    if option == "all":
        best = np.full(own.shape[0], NEG)
        np.maximum.at(best, acc, gscore[inv])
        return best
    if option == "rep":
        first = np.full(gscore.shape[0], n, dtype=np.int64)
        np.minimum.at(first, inv, np.arange(n))
        rep = acc[first]
    else:
        # session with the highest own-account score in each group; earliest on ties
        order = np.lexsort((np.arange(n), -own[acc], inv))
        starts = np.searchsorted(inv[order], np.arange(gscore.shape[0]))
        rep = acc[order[starts]]
    best = own.copy()
    if option == "top_demote":
        is_rep = np.zeros(own.shape[0], dtype=bool)
        is_rep[rep] = True
        best[np.isfinite(best) & ~is_rep] -= DEMOTE
    np.maximum.at(best, rep, gscore)
    return best


def rank_groups(
    view: StreamView, groups: np.ndarray, evidence: np.ndarray, option: str, pool: str = "sum"
) -> MonitorOutput:
    """Turn a per-day grouping into account scores, using past sessions only.

    ``evidence`` is per session, either (n,) or (N_DAYS, n) when it changes from day to day.
    See ``spread`` for the ranking options.
    """
    s = np.full((N_DAYS, view.n_accounts), NEG)
    for d, n in enumerate(view.day_end):
        if n == 0:
            continue
        g, acc = groups[d, :n], view.account[:n]
        e = evidence[d, :n] if evidence.ndim == 2 else evidence[:n]
        uniq, inv = np.unique(g, return_inverse=True)
        s[d] = spread(option, acc, inv, pool_by(inv, e, uniq.size, pool), pool_by(acc, e, view.n_accounts, pool))
    return MonitorOutput(scores=s, groups=groups)
