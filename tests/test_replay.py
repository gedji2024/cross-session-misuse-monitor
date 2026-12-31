from __future__ import annotations

import numpy as np

from csmm.monitors.account import AccumulatorMonitor, CountMonitor
from csmm.replay import PACK_CAP, MonitorOutput, build_pack, oracle_output, review, slots_per_day
from csmm.world import World


def test_slots_follow_the_frozen_schedule() -> None:
    assert slots_per_day(8) == [1] * 8
    assert slots_per_day(4) == [0, 1, 0, 1, 0, 1, 0, 1]
    assert slots_per_day(16) == [2] * 8
    assert slots_per_day(32) == [4] * 8


def oracle(world: World, index: int = 0) -> tuple:
    s, v = world.pair("test", index, "k4")
    return s, v, oracle_output(s)


def test_oracle_catches_incidents_and_never_double_credits(world: World) -> None:
    s, _, out = oracle(world)
    rows, srow = review(s, out, 8)
    assert srow["alerts"] == 8
    assert srow["credited"] == sum(r["caught"] for r in rows) <= 4
    assert srow["repeats"] == 0
    assert srow["credited"] >= 3
    _, wide = review(s, out, 32)
    assert wide["credited"] == 4


def test_credit_goes_only_to_the_anchor_incident(world: World) -> None:
    s, v, out = oracle(world)
    # Put every session in one giant group: packs now contain incident sessions for any anchor.
    groups = np.where(out.groups >= 0, 0, -1)
    scores = np.full_like(out.scores, -np.inf)
    benign_acc = np.setdiff1d(np.arange(v.n_accounts), s.account[s.incident >= 0])
    for d, n in enumerate(v.day_end):
        seen = np.intersect1d(benign_acc, s.account[:n])
        scores[d, s.account[:n]] = 0.0
        scores[d, seen] = 1.0
    rows, srow = review(s, MonitorOutput(scores, groups), 8)
    assert sum(r["caught"] for r in rows) == 0 and srow["credited"] == 0
    assert srow["implicated"] > 0


def test_packs_hold_past_sessions_only_and_include_the_anchor(world: World) -> None:
    s, v, out = oracle(world)
    for d in (1, 4, 7):
        n = v.day_end[d]
        for a in np.unique(s.account[:n])[:20]:
            pack = build_pack(s.account, out.groups[d], n, int(a))
            assert 0 < pack.size <= PACK_CAP and pack.max() < n and len(set(pack)) == pack.size
            assert (s.account[pack] == a).any()


def test_dedup_variant_never_reviews_handled_accounts(world: World) -> None:
    s, v = world.pair("test", 1, "k4")
    out = AccumulatorMonitor("lr", "sum").run(v)
    _, plain = review(s, out, 16)
    _, ded = review(s, out, 16, dedup=True)
    assert plain["alerts"] == ded["alerts"] == 16  # account-bound packs hold one account


def test_count_monitor_is_label_free(world: World) -> None:
    s, v = world.pair("test", 0, "k4")
    out = CountMonitor().run(v)
    n = v.day_end[-1]
    assert np.array_equal(out.scores[-1], np.bincount(s.account[:n], minlength=v.n_accounts).astype(float))
