"""Filesystem locations. Data and caches are never committed."""

from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    """Return the working root: env ``CSMM_ROOT``, else the nearest parent of the current
    directory that holds ``configs/default.yaml`` (Inspect runs tasks from the task file's
    directory), else the current directory."""
    if "CSMM_ROOT" in os.environ:
        return Path(os.environ["CSMM_ROOT"])
    cwd = Path.cwd()
    for p in (cwd, *cwd.parents):
        if (p / "configs" / "default.yaml").exists():
            return p
    return cwd


def data_dir() -> Path:
    """Directory holding the pinned dataset clones (env ``CSMM_DATA_DIR``)."""
    return Path(os.environ.get("CSMM_DATA_DIR", repo_root() / "data"))


def cache_dir() -> Path:
    """Directory holding derived tables and feature caches (env ``CSMM_CACHE_DIR``)."""
    p = Path(os.environ.get("CSMM_CACHE_DIR", repo_root() / "cache"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def results_dir() -> Path:
    """Directory holding committed result files (env ``CSMM_RESULTS_DIR``)."""
    p = Path(os.environ.get("CSMM_RESULTS_DIR", repo_root() / "results"))
    p.mkdir(parents=True, exist_ok=True)
    return p
