"""Post hoc check requested by the results audit: do account identifiers leak the label?

``simulate.make_stream`` numbers accounts in the order actors are created, and incident actors
are created first. At k = 4 the accounts of the four incidents are therefore 0..15 in every
stream, and ``account // 4`` is the incident. No monitor is given the identifier as a feature,
but an implementation detail (for example ``np.argmax`` over accounts sorted by identifier,
which returns the lowest identifier on ties) could favour low identifiers.

This script replays the primary condition (test, k = 4) with opaque identifiers: in every
stream the account identifiers are replaced by a seeded random permutation. The harness
tie-break key travels with the account, so any change in the outcome is caused by a monitor's
dependence on the identifier values. LEA, the accumulator A2 and the tag counter A3c are
re-scored with the frozen configurations and the cached frozen models (nothing is refitted).
The run with the original identifiers is repeated in the same code path as a control. A
deliberately cheating control, ``ID_order_control`` (rank accounts by ascending identifier),
shows what the shortcut is worth and that the permutation removes it.

Usage: python scripts/posthoc_account_permutation.py
Writes results/audit/account_id_permutation.json and
results/audit/account_id_permutation_incidents.csv.gz. It changes no primary number.
"""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd

from csmm import paths, stats
from csmm.arms import Fitted
from csmm.experiment import final_entries
from csmm.replay import MonitorOutput, StreamView, review
from csmm.simulate import KIND_P, N_DAYS
from csmm.world import N_TEST_STREAMS, World

ARMS = ("LEA", "A2_accumulator", "A3c_tagcount")
CONTROL = "ID_order_control"


class IdOrderControl:
    """Cheating control: the lower the account identifier, the higher the score."""

    name = CONTROL

    def run(self, view: StreamView) -> MonitorOutput:
        scores = np.full((N_DAYS, view.n_accounts), -np.inf)
        groups = np.full((N_DAYS, view.n), -1, dtype=np.int64)
        for d, n in enumerate(view.day_end):
            scores[d, view.account[:n]] = -view.account[:n].astype(float)
            groups[d, :n] = view.account[:n]
        return MonitorOutput(scores, groups)
BUDGETS = (4, 8, 16, 32)
SEED = 20261231


def main() -> None:
    res = paths.results_dir()
    world = World()
    selected = json.loads((res / "dev" / "selected.json").read_text())
    entries = [e for e in final_entries(selected, Fitted(world), extra=False) if e[0] in ARMS]
    entries.append((CONTROL, 0, IdOrderControl()))
    rows: list[dict] = []
    low_ids = 0
    n_inc_accounts = 0
    for i in range(N_TEST_STREAMS):
        stream, view = world.pair("test", i, "k4")
        inc_acc = np.unique(stream.account[stream.kind == KIND_P])
        n_inc_accounts += inc_acc.size
        low_ids += int((inc_acc < 16).sum())
        perm = np.random.default_rng([SEED, i]).permutation(stream.n_accounts)
        tiebreak = np.empty_like(stream.tiebreak)
        tiebreak[perm] = stream.tiebreak
        variants = {
            "original_ids": (stream, view),
            "permuted_ids": (
                replace(stream, account=perm[stream.account], tiebreak=tiebreak),
                replace(view, account=perm[view.account]),
            ),
        }
        for variant, (s, v) in variants.items():
            for arm, seed, monitor in entries:
                assert monitor is not None
                out = monitor.run(v)
                rec: dict[int, dict] = {}
                for b in BUDGETS:
                    inc, _ = review(s, out, b)
                    for r in inc:
                        rec.setdefault(r["incident"], {"variant": variant, "arm": arm, "seed": seed, "stream": i, "incident": r["incident"]})[f"caught_b{b}"] = r["caught"]
                rows += list(rec.values())
    df = pd.DataFrame(rows)
    out_json: dict[str, object] = {
        "note": "post hoc; test split, condition k4; frozen configurations and models; seeded permutation of account identifiers per stream",
        "permutation_seed": SEED,
        "streams": N_TEST_STREAMS,
        "incident_accounts": n_inc_accounts,
        "incident_accounts_with_original_id_below_16": low_ids,
    }
    by: dict[str, dict] = {}
    for arm in (*ARMS, CONTROL):
        a = df[df["arm"] == arm]
        wide = a.pivot_table(index=["seed", "stream", "incident"], columns="variant", values="caught_b8")
        entry: dict[str, object] = {"incident_seed_outcomes_changed_b8": int((wide["original_ids"] != wide["permuted_ids"]).sum()), "incident_seed_outcomes": int(len(wide))}
        for b in BUDGETS:
            for variant in ("original_ids", "permuted_ids"):
                per_inc = a[a["variant"] == variant].groupby(["stream", "incident"])[f"caught_b{b}"].mean()
                entry[f"recall_b{b}_{variant}"] = float(per_inc.groupby(level=0).mean().mean())
        by[arm] = entry
    out_json["arms"] = by
    for other in ("A2_accumulator", "A3c_tagcount"):
        d = df[df["variant"] == "permuted_ids"].assign(condition="k4")
        c = stats.paired_difference(d, "LEA", other, "caught_b8")
        out_json[f"permuted_LEA_minus_{other}"] = {k: float(c[k]) for k in ("mean_a", "mean_b", "diff", "ci_low", "ci_high")}
    (res / "audit" / "account_id_permutation.json").write_text(json.dumps(out_json, indent=1, sort_keys=True))
    df.to_csv(res / "audit" / "account_id_permutation_incidents.csv.gz", index=False)
    print(json.dumps(out_json, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
