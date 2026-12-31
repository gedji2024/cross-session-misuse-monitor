"""The committed summary must be recomputable from the committed per-incident outputs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from csmm import report, stats

RESULTS = Path(__file__).resolve().parents[1] / "results"


@pytest.mark.parametrize("split", ["test", "dev_val"])
def test_headline_is_recomputed_from_raw_outputs(split: str) -> None:
    raw = RESULTS / split / "incidents_k4.csv.gz"
    summary_path = RESULTS / f"report_{split}" / "summary.json"
    if not raw.exists() or not summary_path.exists():
        pytest.skip(f"no committed outputs for {split}")
    summary = json.loads(summary_path.read_text())
    inc = pd.read_csv(raw)
    h1 = summary["h1"]
    again = stats.paired_difference(inc, h1["arm_a"], h1["arm_b"], "caught_b8")
    for key in ("mean_a", "mean_b", "diff", "ci_low", "ci_high"):
        assert again[key] == pytest.approx(h1[key], abs=1e-9)
    assert stats.h1_verdict(float(again["diff"]), float(again["ci_low"])) == h1["verdict"]
    # by hand, without the package helpers: seeds -> incident -> stream -> mean
    for arm, key in ((h1["arm_a"], "mean_a"), (h1["arm_b"], "mean_b")):
        per_inc = inc[inc["arm"] == arm].groupby(["stream", "incident"])["caught_b8"].mean()
        assert per_inc.groupby(level=0).mean().mean() == pytest.approx(h1[key], abs=1e-9)


def test_selected_comparator_matches_the_tuning_log() -> None:
    tuning = RESULTS / "dev" / "tuning.csv"
    summary_path = RESULTS / "report_dev_val" / "summary.json"
    if not tuning.exists() or not summary_path.exists():
        pytest.skip("no committed development outputs")
    log = pd.read_csv(tuning)
    best = log.groupby("arm")["recall_b8"].max()
    top = max(report.ACCOUNT_BOUND, key=lambda a: best.get(a, -1.0))
    assert json.loads(summary_path.read_text())["dev_selected_account_bound"] == top
