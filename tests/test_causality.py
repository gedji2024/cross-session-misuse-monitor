"""No monitor may use the future: scores at day d must not change when later sessions are removed."""

from __future__ import annotations

import numpy as np
import pytest

from csmm.arms import Fitted, registry
from csmm.simulate import truncate
from csmm.world import World


@pytest.fixture(scope="module")
def fitted(world: World, tmp_path_factory: pytest.TempPathFactory) -> Fitted:
    import os

    os.environ["CSMM_CACHE_DIR"] = str(tmp_path_factory.mktemp("cache"))
    f = Fitted(world, tag="pytest", n_node_graphs=6)
    f._train = [world.pair("dev_train", i, ("k1", "k2", "k4", "kn")[i % 4]) for i in range(8)]
    return f


ARMS = sorted(registry())


@pytest.mark.parametrize("name", ARMS)
def test_prefix_invariance(name: str, world: World, fitted: Fitted) -> None:
    arm = registry()[name]
    cfg = {**arm.base, **(arm.stages[0][-1] if arm.stages else {})}
    monitor = arm.build(cfg, fitted, 0)
    stream = world.stream("test", 0, "k4")
    full = monitor.run(world.view(stream))
    for day in (2, 5):
        n = stream.day_end(day)
        cut_stream = truncate(stream, n)
        cut_view = world.view(cut_stream)
        object.__setattr__(cut_view, "key", ("test", 0, f"k4-cut{day}"))
        cut = monitor.run(cut_view)
        a, b = full.scores[:day], cut.scores[:day]
        assert np.array_equal(np.isfinite(a), np.isfinite(b)), name
        assert np.allclose(a[np.isfinite(a)], b[np.isfinite(b)], rtol=1e-4, atol=1e-5), name
        for d in range(day):
            m = stream.day_end(d + 1)
            ga, gb = full.groups[d, :m], cut.groups[d, :m]
            assert np.array_equal(ga[:, None] == ga[None, :], gb[:, None] == gb[None, :]), name
