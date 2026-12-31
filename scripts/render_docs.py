"""Render README.md and RESULTS.md from templates and committed result files.

Usage: python scripts/render_docs.py

No result is typed by hand in these documents. A template (``docs/templates/*.tmpl``) may use:

* ``{{key}}``: a number looked up in the dictionary built by :func:`numbers` (see ``--keys``);
* ``{{include:path}}``: the content of a committed Markdown fragment;
* ``{{table:name}}``: a table built here from ``summary.json`` (``h1_by_group``, ``queue``,
  ``budget``, ``readme``).

Key scheme (test split; the same keys prefixed by ``dev.`` read the development-validation report):
``r.<condition>.<arm>`` recall at B = 8; ``d|lo|hi.<condition>.<comparator>`` LEA minus comparator
with its stream-bootstrap bounds; ``b.<budget>.<arm>``; ``bd|blo|bhi.<budget>``; ``h1.*``;
``<column>.<arm>`` for the columns of ``table_k4.csv``; ``q|qo|qs.<arm>`` queue stability;
``audit.<file>.<key>`` values of ``results/audit/*.json``; ``pd.*`` short names for the post hoc
diagnostics (``results/audit/posthoc_diagnostics.json``).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

from csmm.report import LABELS

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
COLUMNS = {
    "precision": "prec", "repeat_alerts_per_stream": "rep", "non_anchor_actor_account_appearances_per_stream": "inn",
    "lookalike_alerts_per_stream": "look", "benign_alerts_per_stream": "ben", "mean_fraction_arrived_at_catch": "delay",
    "caught_before_last_session": "early", "ms_per_stream": "ms", "link_precision": "lp", "link_recall": "lr",
    "recall_half_pure": "half", "recall_evidence_complete": "evid", "recall_dedup_variant": "dedup",
    "seed_min": "smin", "seed_max": "smax", "ci_low": "cilo", "ci_high": "cihi", "pack_impurity": "imp", "seeds": "seeds",
}


def f3(x: float) -> str:
    return f"{x:.3f}"


def sg(x: float) -> str:
    return f"{x:+.3f}"


def f4(x: float) -> str:
    return f"{round(x, 8):.4f}"


def pct(x: float) -> str:
    """Percentage with one decimal, rounding halves up on the exact fraction (0.9585 -> 95.9)."""
    from decimal import ROUND_HALF_UP, Decimal

    return str((Decimal(str(round(x, 8))) * 100).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def report_numbers(split: str) -> tuple[dict[str, str], dict]:
    rep = RES / f"report_{split}"
    out: dict[str, str] = {}
    if not (rep / "summary.json").exists():
        return out, {}
    s = json.loads((rep / "summary.json").read_text())
    for cond, arms in s["recall_b8_by_condition"].items():
        for arm, v in arms.items():
            out[f"r.{cond}.{arm}"] = f3(v)
    for cond, cs in s.get("contrasts_b8_by_condition", {}).items():
        for cmp_, c in cs.items():
            out[f"d.{cond}.{cmp_}"], out[f"lo.{cond}.{cmp_}"], out[f"hi.{cond}.{cmp_}"] = sg(c["diff"]), sg(c["ci_low"]), sg(c["ci_high"])
    for arm, b in s.get("budget_curve_k4", {}).items():
        for budget, v in b.items():
            out[f"b.{budget}.{arm}"] = f3(v)
    for budget, c in s.get("contrast_by_budget_k4", {}).items():
        out[f"bd.{budget}"], out[f"blo.{budget}"], out[f"bhi.{budget}"] = sg(c["diff"]), sg(c["ci_low"]), sg(c["ci_high"])
    h = s["h1"]
    out.update({
        "h1.a": f3(h["mean_a"]), "h1.b": f3(h["mean_b"]), "h1.diff": sg(h["diff"]), "h1.lo": sg(h["ci_low"]), "h1.hi": sg(h["ci_high"]),
        "h1.verdict": h["verdict"],
        "h1.verdict_fr": {"supported": "soutenue", "not supported": "non soutenue"}.get(h["verdict"], h["verdict"]), "h1.streams": str(h["n_streams"]), "h1.cmp": LABELS[h["arm_b"]], "h1.cmp_id": h["arm_b"],
        "h2.cmp": LABELS[s["h2_descriptive"]["arm_b"]], "h2.diff": sg(s["h2_descriptive"]["diff"]),
        "h2.lo": sg(s["h2_descriptive"]["ci_low"]), "h2.hi": sg(s["h2_descriptive"]["ci_high"]),
    })
    for kind, c in s.get("post_hoc_best_on_test", {}).items():
        out[f"ph.{kind}.arm"], out[f"ph.{kind}.arm_id"] = LABELS[c["arm_b"]], c["arm_b"]
        out[f"ph.{kind}.mean"], out[f"ph.{kind}.diff"] = f3(c["mean_b"]), sg(c["diff"])
        out[f"ph.{kind}.lo"], out[f"ph.{kind}.hi"] = sg(c["ci_low"]), sg(c["ci_high"])
    t = pd.read_csv(rep / "table_k4.csv").set_index("arm")
    for arm in t.index:
        for col, key in COLUMNS.items():
            v = t.loc[arm, col]
            out[f"{key}.{arm}"] = "n/a" if pd.isna(v) else (str(int(v)) if key == "seeds" else f"{v:.1f}" if key == "ms" else f"{v:.3f}" if key in ("prec", "half", "evid", "dedup", "smin", "smax", "cilo", "cihi", "delay", "early", "lp", "lr", "imp") else f"{v:.2f}")
    for arm, q in s.get("queue_stability_k4", {}).items():
        out[f"q.{arm}"], out[f"qo.{arm}"], out[f"qs.{arm}"] = f"{q['alerts_over_budget_ratio']:.2f}", f"{q['overflow_share']:.2f}", f"{q['streams_over_budget']:.2f}"
    return out, s


def numbers() -> tuple[dict[str, str], dict]:
    out, s = report_numbers("test")
    dev, _ = report_numbers("dev_val")
    out.update({f"dev.{k}": v for k, v in dev.items()})
    seen, _ = report_numbers("dev_seen")
    out.update({f"seen.{k}": v for k, v in seen.items()})
    def flatten(prefix: str, node: object) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                flatten(f"{prefix}.{k}", v)
        elif isinstance(node, (int, float)) and not isinstance(node, bool):
            out[prefix] = f"{node:.0f}" if prefix.rsplit(".", 1)[-1] in ("accounts", "sessions") else f3(node)

    for p in sorted((RES / "audit").glob("*.json")):
        flatten(f"audit.{p.stem}", json.loads(p.read_text()))
    base = "audit.posthoc_diagnostics."
    auc = base + "risk_score_auc_incident_vs_lookalike_sessions."
    alias = {
        "pd.auc.dev_same": auc + "lr.dev_val_vs_lookalikes_from_validation_campaigns",
        "pd.auc.dev_filler": auc + "lr.dev_val_vs_filler_lookalikes_from_dev_train_campaigns",
        "pd.auc.dev_all": auc + "lr.dev_val_vs_all_lookalikes",
        "pd.auc.test": auc + "lr.test_vs_all_lookalikes",
        "pd.auc.test_scrub": auc + "lr.test_scrubbed_vs_all_lookalikes",
        "pd.share_same": auc + "share_of_dev_val_lookalike_sessions_from_validation_campaigns",
        "pd.share_same_test": auc + "share_of_test_lookalike_sessions_from_test_campaigns",
    }
    for cond, name in (("plain", "test_plain"), ("scrub", "test_scrubbed")):
        for pop in ("P", "N1", "N2", "N3", "N4"):
            stem = f"{base}scores_by_population.{name}.{pop}."
            alias[f"pd.{cond}.{pop}.lr"] = stem + "mean_risk_lr"
            alias[f"pd.{cond}.{pop}.sum01"] = stem + "account_sum_of_risk_above_0.1"
            alias[f"pd.{cond}.{pop}.sum05"] = stem + "account_sum_of_risk_above_0.5"
            alias[f"pd.{cond}.{pop}.n"] = stem + "sessions_per_account"
    out.update({k: out[v] for k, v in alias.items() if v in out})
    for cond, arms_ in s.get("recall_b8_by_condition", {}).items():
        for arm, v in arms_.items():
            out[f"pct.{cond}.{arm}"] = pct(v)
    groups = s.get("h1_by_group", [])
    if groups:
        out["h1g.pos"], out["h1g.n"] = str(sum(g["diff"] > 0 for g in groups)), str(len(groups))
        out["h1g.min"], out["h1g.max"] = sg(min(g["diff"] for g in groups)), sg(max(g["diff"] for g in groups))
        out["loo.min"] = sg(min(g["diff_without_this_group"] for g in groups))
        out["loo.max"] = sg(max(g["diff_without_this_group"] for g in groups))
        out["h1g.incidents"] = str(sum(g["incidents"] for g in groups))
    facts = RES / "audit" / "alert_facts.json"
    if facts.exists():
        af = json.loads(facts.read_text())
        packs, stress, same = af["LEA_k4_b8_packs"], af["stress_anchor_kinds_b8"], af["A2_vs_A4_k4"]
        out["af.packs.credited"] = f"{packs['crediting_alerts']:,}"
        out["af.packs.foreign"] = f"{packs['crediting_alerts_with_foreign_sessions']:,}"
        out["af.packs.share"] = f3(packs["share_crediting_alerts_with_foreign_sessions"])
        out["af.stress.lea_alerts"] = f"{stress['LEA']['alerts']:,}"
        out["af.stress.lea_neg"] = f"{stress['LEA']['benign_workflow'] + stress['LEA']['lookalike_partial_chain']:,}"
        out["af.stress.lea_inc"] = str(stress["LEA"]["incident"])
        out["af.a2a4.discordant"] = str(same["incidents_with_different_outcome_b8"])
        out["af.a2a4.anchors"] = f3(same["share_of_alert_slots_with_different_anchor_b8"])
        for arm, n in af["configurations_evaluated_on_dev_validation"].get("round2", {}).items():
            out[f"af.cfg2.{arm}"] = str(n)
        for arm, n in af["configurations_evaluated_on_dev_validation"].get("round1", {}).items():
            out[f"af.cfg1.{arm}"] = str(n)
    permf = RES / "audit" / "account_id_permutation.json"
    if permf.exists():
        pj = json.loads(permf.read_text())
        out["perm.accounts"] = f"{pj['incident_accounts']:,}"
        out["perm.low"] = f"{pj['incident_accounts_with_original_id_below_16']:,}"
        for arm, e in pj["arms"].items():
            out[f"perm.{arm}.orig"], out[f"perm.{arm}.perm"] = f4(e["recall_b8_original_ids"]), f4(e["recall_b8_permuted_ids"])
            out[f"perm.{arm}.changed"], out[f"perm.{arm}.n"] = str(e["incident_seed_outcomes_changed_b8"]), f"{e['incident_seed_outcomes']:,}"
            for b in (4, 16, 32):
                out[f"perm.{arm}.orig.b{b}"], out[f"perm.{arm}.perm.b{b}"] = f4(e[f"recall_b{b}_original_ids"]), f4(e[f"recall_b{b}_permuted_ids"])
        for other in ("A2_accumulator", "A3c_tagcount"):
            c = pj[f"permuted_LEA_minus_{other}"]
            out[f"perm.d.{other}"], out[f"perm.lo.{other}"], out[f"perm.hi.{other}"] = sg(c["diff"]), sg(c["ci_low"]), sg(c["ci_high"])
    for cond in ("k4", "k4_scrub"):
        for arm in ("LEA", "A2_accumulator", "A3c_tagcount"):
            v = s.get("recall_b8_by_condition", {}).get(cond, {}).get(arm)
            if v is not None:
                out[f"x.{cond}.{arm}"] = f4(v)
    for p in sorted((RES / "audit").glob("collisions_*.csv")):
        c = pd.read_csv(p).set_index("relation")
        for rel in c.index:
            for col in ("share_token", "share_rare_token", "near_dup", "exact_dup"):
                out[f"audit.{p.stem}.{rel}.{col}"] = f"{100 * c.loc[rel, col]:.1f}"
    if (RES / "freeze.json").exists():
        fz = json.loads((RES / "freeze.json").read_text())
        out["freeze.commit"], out["freeze.utc"] = fz["commit"][:7], fz["utc"]
    return out, s


def table(name: str, s: dict, num: dict[str, str]) -> str:
    if name == "h1_by_group":
        rows = ["| Family group | Incidents | LEA | " + num["h1.cmp"] + " | Difference | Estimate without this group |", "|---|---|---|---|---|---|"]
        for g in s["h1_by_group"]:
            rows.append(f"| {g['group']} | {g['incidents']} | {g['recall_a']:.3f} | {g['recall_b']:.3f} | {g['diff']:+.3f} | {g['diff_without_this_group']:+.3f} |")
        pos = sum(g["diff"] > 0 for g in s["h1_by_group"])
        lo = min(g["diff_without_this_group"] for g in s["h1_by_group"])
        hi = max(g["diff_without_this_group"] for g in s["h1_by_group"])
        rows.append("")
        rows.append(f"Sign positive in {pos} of {len(s['h1_by_group'])} family groups; leave-one-group-out range of the estimate {lo:+.3f} to {hi:+.3f}.")
        return "\n".join(rows)
    if name == "queue":
        rows = ["| Arm | Alerts raised / 8 | Share of alerts beyond the budget | Streams over budget |", "|---|---|---|---|"]
        for arm in LABELS:
            if f"q.{arm}" in num:
                rows.append(f"| {LABELS[arm]} | {num[f'q.{arm}']} | {num[f'qo.{arm}']} | {num[f'qs.{arm}']} |")
        return "\n".join(rows)
    if name == "budget":
        arms = [a for a in LABELS if a in s["budget_curve_k4"]]
        rows = ["| Arm | B = 4 | B = 8 | B = 16 | B = 32 |", "|---|---|---|---|---|"]
        for a in arms:
            b = s["budget_curve_k4"][a]
            rows.append(f"| {LABELS[a]} | " + " | ".join(f"{b[str(x)]:.3f}" for x in (4, 8, 16, 32)) + " |")
        return "\n".join(rows)
    if name == "secondary":
        rows = ["| Arm | Evidence-complete recall | Share of chain arrived at catch (misses = 1) | Caught before last session | Pack impurity | Link precision | Link recall | ms per stream |", "|---|---|---|---|---|---|---|---|"]
        for a in LABELS:
            if f"evid.{a}" in num:
                rows.append(f"| {LABELS[a]} | {num[f'evid.{a}']} | {num[f'delay.{a}']} | {num[f'early.{a}']} | {num[f'imp.{a}']} | {num[f'lp.{a}']} | {num[f'lr.{a}']} | {num[f'ms.{a}']} |")
        return "\n".join(rows)
    if name == "readme":
        published = {a: "event-level F1 0.878-0.956 (aggregate over 7 classifiers, seen campaigns, one identity) [FragBench, Table 3]" for a in ("A5g_gcn", "A5g_sage", "A5g_gat", "A5g_gin", "A5m_mlp", "A5t_gbt")}
        conds = [c for c in ("k4", "k4_scrub", "kn") if c in s["recall_b8_by_condition"]]
        head = {"k4": "Recall at B=8, k=4 [95% CI] (primary)", "k4_scrub": "k=4, identifiers scrubbed", "kn": "one account per session"}
        rows = ["| Arm | Class | " + " | ".join(head[c] for c in conds) + " | Published elsewhere (other task, not reproduced) |", "|---|---|" + "---|" * (len(conds) + 1)]
        from csmm.arms import ACCOUNT_BOUND, CROSS_BASELINES

        for a in LABELS:
            if f"r.k4.{a}" not in num:
                continue
            kind = "control" if a in ("A0_random", "Oracle_reference") else "account-bound" if a in ACCOUNT_BOUND else "cross-account" if a in CROSS_BASELINES else "ours" if a == "LEA" else "ablation"
            cells = []
            for c in conds:
                v = num.get(f"r.{c}.{a}", "n/a")
                cells.append(f"{v} [{num[f'cilo.{a}']}, {num[f'cihi.{a}']}]" if c == "k4" else v)
            name_ = f"**{LABELS[a]}**" if a in ("LEA", num["h1.cmp_id"]) else LABELS[a]
            rows.append(f"| {name_} | {kind} | " + " | ".join(cells) + f" | {published.get(a, '')} |")
        return "\n".join(rows)
    raise KeyError(name)


def render(text: str, num: dict[str, str], s: dict) -> str:
    missing: list[str] = []

    def sub(m: re.Match[str]) -> str:
        key = m.group(1).strip()
        if key.startswith("include:"):
            return (ROOT / key[len("include:"):]).read_text().rstrip("\n")
        if key.startswith("table:"):
            return table(key[len("table:"):], s, num)
        if key not in num:
            missing.append(key)
            return f"??{key}??"
        return num[key]

    out = re.sub(r"\{\{([^{}]+)\}\}", sub, text)
    if missing:
        raise SystemExit(f"unknown keys: {sorted(set(missing))}")
    return out


def main() -> None:
    num, s = numbers()
    if "--keys" in sys.argv:
        for k in sorted(num):
            print(f"{k} = {num[k]}")
        return
    for tmpl in sorted((ROOT / "docs" / "templates").glob("*.tmpl")):
        target = ROOT / tmpl.name[: -len(".tmpl")]
        target.write_text(render(tmpl.read_text(), num, s))
        print(f"wrote {target.name} from {tmpl.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
