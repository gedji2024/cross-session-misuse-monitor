from __future__ import annotations

import numpy as np

from csmm import splits
from csmm.simulate import CONDITIONS, KIND_N2, KIND_P, N_INCIDENTS
from csmm.world import World


def test_conditions_are_paired(world: World) -> None:
    base = world.stream("test", 3, "k1")
    for name in ("k2", "k4", "kn"):
        s = world.stream("test", 3, name)
        assert s.incident_campaign == base.incident_campaign
        for j in range(N_INCIDENTS):
            assert sorted(s.frag[s.incident == j]) == sorted(base.frag[base.incident == j])
            assert np.allclose(np.sort(s.time[s.incident == j]), np.sort(base.time[base.incident == j]))
        assert np.array_equal(np.sort(s.frag[s.kind != KIND_P]), np.sort(base.frag[base.kind != KIND_P]))


def test_rotation_uses_k_accounts(world: World) -> None:
    for name, k in (("k1", 1), ("k2", 2), ("k4", 4)):
        s = world.stream("test", 0, name)
        for j in range(N_INCIDENTS):
            assert np.unique(s.account[s.incident == j]).size == k
    s = world.stream("test", 0, "kn")
    for j in range(N_INCIDENTS):
        m = s.incident == j
        assert np.unique(s.account[m]).size == m.sum()


def test_incident_accounts_are_contiguous_blocks(world: World) -> None:
    s = world.stream("test", 1, "k4")
    for j in range(N_INCIDENTS):
        acc = s.account[s.incident == j]  # already in time order
        changes = (np.diff(acc) != 0).sum()
        assert changes == 3


def test_test_streams_use_four_distinct_groups_and_late_seeds(world: World) -> None:
    for i in range(5):
        s = world.stream("test", i, "k4")
        assert len(set(s.incident_group)) == N_INCIDENTS
        assert world.frags.loc[s.frag, "seed"].min() >= splits.TEST_EVAL_MIN_SEED
        assert set(world.frags.loc[s.frag, "subsplit"]) == {"test"}


def test_lookalikes_never_reuse_incident_variation(world: World) -> None:
    s = world.stream("test", 2, "k4")
    var = world.frags["variation"].to_numpy()
    inc = set(var[s.frag[s.kind == KIND_P]])
    assert not inc & set(var[s.frag[s.kind == KIND_N2]])


def test_density_changes_only_lookalikes(world: World) -> None:
    half, base, double = (world.stream("test", 0, c) for c in ("k4_density_half", "k4", "k4_density_double"))
    assert (half.kind == KIND_N2).sum() == 80 and (base.kind == KIND_N2).sum() == 160 and (double.kind == KIND_N2).sum() == 320
    assert (half.kind == KIND_P).sum() == (double.kind == KIND_P).sum()
    assert set(CONDITIONS) >= {"k4_scrub", "kn_scrub_stress"}


def test_streams_are_sorted_and_within_horizon(world: World) -> None:
    s = world.stream("dev_val", 0, "k4")
    assert np.all(np.diff(s.time) >= 0) and s.time.min() >= 0 and s.time.max() <= 192.0
    assert s.day_end(8) == s.time.shape[0]
