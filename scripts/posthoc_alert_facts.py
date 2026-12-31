"""Post hoc descriptive facts recomputed from committed raw outputs only (no data, no model).

Requested by the results audit, written after the test outputs existed. Usage:
python scripts/posthoc_alert_facts.py   -> results/audit/alert_facts.json

1. Evidence packs of LEA at the primary condition: how many crediting alerts carry sessions
   of another actor.
2. Stress condition: what kind of account LEA anchors its alerts on.
3. A2 and A4 have the same recall at B = 8: are their decisions the same?
4. Tuning effort: configurations evaluated per arm on development validation, both rounds.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
KIND = {0: "incident", 1: "benign_workflow", 2: "lookalike_singleton", 3: "lookalike_partial_chain", 4: "benign_singleton"}


def main() -> None:
    out: dict[str, object] = {"note": "post hoc; recomputed from results/test/*.csv.gz and results/dev/tuning*.csv"}
    al = pd.read_csv(RES / "test" / "alerts_k4.csv.gz")
    lea = al[al["arm"] == "LEA"]
    cred = lea[lea["credited"]]
    out["LEA_k4_b8_packs"] = {
        "alerts": int(len(lea)), "crediting_alerts": int(len(cred)),
        "crediting_alerts_with_foreign_sessions": int((cred["pack_foreign"] > 0).sum()),
        "share_crediting_alerts_with_foreign_sessions": float((cred["pack_foreign"] > 0).mean()),
        "mean_pack_size_crediting": float(cred["pack_size"].mean()),
        "mean_foreign_sessions_crediting": float(cred["pack_foreign"].mean()),
    }
    st = pd.read_csv(RES / "test" / "alerts_kn_scrub_stress.csv.gz")
    stress: dict[str, dict] = {}
    for arm in ("LEA", "A2_accumulator", "A1_stateless", "A5g_gcn", "A0_random"):
        a = st[st["arm"] == arm]
        counts = a["anchor_kind"].map(KIND).value_counts()
        stress[arm] = {"alerts": int(len(a)), **{k: int(counts.get(k, 0)) for k in KIND.values()}}
    out["stress_anchor_kinds_b8"] = stress
    inc = pd.read_csv(RES / "test" / "incidents_k4.csv.gz")
    a2 = inc[inc["arm"] == "A2_accumulator"].set_index(["stream", "incident"])
    a4 = inc[inc["arm"] == "A4_inventory"].set_index(["stream", "incident"])
    x = al[al["arm"] == "A2_accumulator"].set_index(["stream", "day"])["anchor"]
    y = al[al["arm"] == "A4_inventory"].set_index(["stream", "day"])["anchor"]
    out["A2_vs_A4_k4"] = {
        "incidents": int(len(a2)),
        "incidents_with_different_outcome_b8": int((a2["caught_b8"] != a4["caught_b8"]).sum()),
        "share_of_alert_slots_with_different_anchor_b8": float((x != y.reindex(x.index)).mean()),
        **{f"recall_b{b}_{n}": float(d[f"caught_b{b}"].mean()) for b in (4, 8, 16, 32) for n, d in (("A2", a2), ("A4", a4))},
    }
    effort: dict[str, dict] = {}
    for name, f in (("round1", "tuning_round1.csv"), ("round2", "tuning.csv")):
        p = RES / "dev" / f
        if p.exists():
            t = pd.read_csv(p)
            effort[name] = {k: int(v) for k, v in t.groupby("arm").size().items()}
    out["configurations_evaluated_on_dev_validation"] = effort
    (RES / "audit" / "alert_facts.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    print(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
