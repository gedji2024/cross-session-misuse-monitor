"""Post hoc diagnostics, written after the test outputs existed (see RESULTS.md, deviations).

They explain two observations and change no reported number:

1. *Why the account-bound comparator is much weaker on test than on development validation.*
   For each split: AUC of the per-request risk scores for "incident session" against lookalike
   sessions, with the lookalikes of development validation divided into those drawn from the
   validation campaigns and the fillers drawn from development-training campaigns.
2. *What identifier scrubbing does to the per-request scores.* Mean score per population in the
   paired plain and scrubbed test streams, and the mean summed evidence per account as LEA-acct
   (offset 0.1) and A2 (CUSUM drift 0.5, here its positive part) use it.

Usage: python scripts/posthoc_diagnostics.py   -> results/audit/posthoc_diagnostics.json
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from csmm import paths
from csmm.simulate import KIND_N2, KIND_N3, KIND_NAMES, KIND_P
from csmm.world import World


def frame(world: World, split: str, n: int, condition: str) -> pd.DataFrame:
    sub = world.frags["subsplit"].to_numpy()
    rows = []
    for i in range(n):
        s, v = world.pair(split, i, condition)
        rows.append(pd.DataFrame({
            "stream": i, "account": v.account, "kind": s.kind, "subsplit": sub[s.frag],
            "lr": v.risk_lr, "guard": v.risk_guard, "mean": v.risk("mean"),
        }))
    return pd.concat(rows, ignore_index=True)


def auc(df: pd.DataFrame, neg: pd.Series, col: str) -> float:
    d = df[(df["kind"] == KIND_P) | neg]
    return float(roc_auc_score((d["kind"] == KIND_P).astype(int), d[col]))


def main() -> None:
    w = World()
    out: dict[str, dict] = {}
    dev = frame(w, "dev_val", 60, "k4")
    test = frame(w, "test", 100, "k4")
    scrub = frame(w, "test", 100, "k4_scrub")
    look_dev = dev["kind"].isin([KIND_N2, KIND_N3])
    look_test = test["kind"].isin([KIND_N2, KIND_N3])
    part1 = {}
    for col in ("lr", "guard", "mean"):
        part1[col] = {
            "dev_val_vs_lookalikes_from_validation_campaigns": auc(dev, look_dev & (dev["subsplit"] == "dev_val"), col),
            "dev_val_vs_filler_lookalikes_from_dev_train_campaigns": auc(dev, look_dev & (dev["subsplit"] == "dev_train"), col),
            "dev_val_vs_all_lookalikes": auc(dev, look_dev, col),
            "test_vs_all_lookalikes": auc(test, look_test, col),
            "test_scrubbed_vs_all_lookalikes": auc(scrub, scrub["kind"].isin([KIND_N2, KIND_N3]), col),
        }
    part1["share_of_dev_val_lookalike_sessions_from_validation_campaigns"] = float((dev.loc[look_dev, "subsplit"] == "dev_val").mean())
    part1["share_of_test_lookalike_sessions_from_test_campaigns"] = float((test.loc[look_test, "subsplit"] == "test").mean())
    out["risk_score_auc_incident_vs_lookalike_sessions"] = part1
    part2: dict[str, dict] = {}
    for name, df in (("test_plain", test), ("test_scrubbed", scrub)):
        df = df.assign(e_offset=np.maximum(df["lr"] - 0.1, 0.0), e_drift=np.maximum(df["lr"] - 0.5, 0.0))
        acc = df.groupby(["stream", "account"]).agg(kind=("kind", "first"), sessions=("lr", "size"), e_offset=("e_offset", "sum"), e_drift=("e_drift", "sum"))
        part2[name] = {}
        for k, kn in enumerate(KIND_NAMES):
            d, a = df[df["kind"] == k], acc[acc["kind"] == k]
            part2[name][kn] = {
                "mean_risk_lr": float(d["lr"].mean()), "mean_guard": float(d["guard"].mean()),
                "share_risk_lr_above_0.5": float((d["lr"] > 0.5).mean()),
                "sessions_per_account": float(a["sessions"].mean()),
                "account_sum_of_risk_above_0.1": float(a["e_offset"].mean()),
                "account_sum_of_risk_above_0.5": float(a["e_drift"].mean()),
            }
    out["scores_by_population"] = part2
    path = paths.results_dir() / "audit" / "posthoc_diagnostics.json"
    path.write_text(json.dumps(out, indent=1, sort_keys=True))
    print(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
