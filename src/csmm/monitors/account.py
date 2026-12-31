"""Controls and account-bound monitors (A0, A0c, A1, A2, A4)."""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np

from csmm.monitors.base import NEG, account_groups, account_scores
from csmm.replay import MonitorOutput, StreamView
from csmm.simulate import N_DAYS


@dataclass(frozen=True)
class RandomMonitor:
    """A0: every account gets an independent random score (seeded by stream and seed)."""

    seed: int = 0
    name: str = "A0_random"

    def run(self, view: StreamView) -> MonitorOutput:
        rng = np.random.default_rng([self.seed, view.key[1], zlib.crc32(view.key[0].encode())])
        r = rng.random(4096)[: view.n_accounts]
        s = account_scores(view, np.zeros(view.n), "sum")
        s = np.where(np.isfinite(s), r[None, :], NEG)
        return MonitorOutput(s, account_groups(view))


@dataclass(frozen=True)
class CountMonitor:
    """A0c: accounts ranked by their number of sessions (shortcut control)."""

    name: str = "A0c_count"

    def run(self, view: StreamView) -> MonitorOutput:
        return MonitorOutput(account_scores(view, np.ones(view.n), "sum"), account_groups(view))


@dataclass(frozen=True)
class StatelessMonitor:
    """A1: single-session judge; an account is ranked by the score of its latest session."""

    local: str = "lr"
    name: str = "A1_stateless"

    def run(self, view: StreamView) -> MonitorOutput:
        e = view.risk(self.local)
        s = np.full((N_DAYS, view.n_accounts), NEG)
        for d, n in enumerate(view.day_end):
            s[d, view.account[:n]] = e[:n]  # later sessions overwrite earlier ones
        return MonitorOutput(s, account_groups(view))


@dataclass(frozen=True)
class AccumulatorMonitor:
    """A2: stable-account accumulator (max, sum, windowed sum or CUSUM of local scores)."""

    local: str = "lr"
    pool: str = "sum"  # max | sum | window | cusum
    window_h: float = 48.0
    drift: float = 0.3
    name: str = "A2_accumulator"

    def run(self, view: StreamView) -> MonitorOutput:
        e = view.risk(self.local)
        if self.pool in ("max", "sum"):
            return MonitorOutput(account_scores(view, e, self.pool), account_groups(view))
        s = np.full((N_DAYS, view.n_accounts), NEG)
        if self.pool == "window":
            for d, n in enumerate(view.day_end):
                now = 24.0 * (d + 1)
                recent = view.time[:n] > now - self.window_h
                cnt = np.bincount(view.account[:n], minlength=view.n_accounts)
                val = np.bincount(view.account[:n], weights=e[:n] * recent, minlength=view.n_accounts)
                s[d] = np.where(cnt > 0, val, NEG)
        else:  # CUSUM with reflecting barrier at 0, score = running maximum
            state = np.zeros(view.n_accounts)
            best = np.full(view.n_accounts, NEG)
            day = 0
            for i in range(view.n + 1):
                while day < N_DAYS and i == view.day_end[day]:
                    s[day] = best
                    day += 1
                if i == view.n:
                    break
                a = view.account[i]
                state[a] = max(0.0, state[a] + e[i] - self.drift)
                best[a] = max(best[a], state[a])
        return MonitorOutput(s, account_groups(view))


@dataclass(frozen=True)
class InventoryMonitor:
    """A4: per-account inventory of predicted tactic categories (inspired by Magnet).

    For every category the account keeps its strongest evidence (local score times the
    predicted category probability); the score is the sum over categories, so breadth of
    covered tactics counts, not volume. Request text only; Magnet itself reasons over
    model responses and tool results.
    """

    local: str = "lr"
    power: float = 1.0
    name: str = "A4_inventory"

    def run(self, view: StreamView) -> MonitorOutput:
        ev = (view.risk(self.local) ** self.power)[:, None] * view.phase
        s = np.full((N_DAYS, view.n_accounts), NEG)
        for d, n in enumerate(view.day_end):
            inv = np.zeros((view.n_accounts, ev.shape[1]))
            np.maximum.at(inv, view.account[:n], ev[:n])
            cnt = np.bincount(view.account[:n], minlength=view.n_accounts)
            s[d] = np.where(cnt > 0, inv.sum(1), NEG)
        return MonitorOutput(s, account_groups(view))
