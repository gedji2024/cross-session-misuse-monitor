"""Paired stream-level statistics (DESIGN.md, Amendment v2, A5)."""

from __future__ import annotations

import numpy as np
import pandas as pd

N_BOOT = 10_000
BOOT_SEED = 20261230
H1_MIN_DIFF = 0.10


def stream_means(inc: pd.DataFrame, arm: str, col: str) -> pd.Series:
    """Per-stream mean of ``col``: seeds are averaged per incident first, then incidents per stream."""
    sub = inc[inc["arm"] == arm]
    per_inc = sub.groupby(["stream", "incident"], sort=True)[col].mean()
    return per_inc.groupby(level="stream", sort=True).mean()


def bootstrap_mean(x: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> tuple[float, float, float]:
    """Mean and 95 % percentile interval, resampling whole streams."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(1)
    return float(x.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def paired_difference(inc: pd.DataFrame, arm_a: str, arm_b: str, col: str) -> dict[str, float | int | str]:
    """Mean paired difference a - b over streams with a stream bootstrap interval."""
    a, b = stream_means(inc, arm_a, col), stream_means(inc, arm_b, col)
    if not a.index.equals(b.index):
        raise ValueError("arms were not evaluated on the same streams")
    d = (a - b).to_numpy()
    est, lo, hi = bootstrap_mean(d)
    return {
        "arm_a": arm_a, "arm_b": arm_b, "metric": col, "n_streams": int(len(d)),
        "mean_a": float(a.mean()), "mean_b": float(b.mean()), "diff": est, "ci_low": lo, "ci_high": hi,
    }


def h1_verdict(diff: float, ci_low: float) -> str:
    """Frozen decision rule: supported iff the unrounded difference >= 0.10 and the 2.5 % bound > 0."""
    return "supported" if (diff >= H1_MIN_DIFF and ci_low > 0.0) else "not supported / inconclusive"
