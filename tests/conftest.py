from __future__ import annotations

import pytest

from csmm.synthetic import synthetic_world
from csmm.world import World


@pytest.fixture(scope="session")
def world() -> World:
    return synthetic_world()
