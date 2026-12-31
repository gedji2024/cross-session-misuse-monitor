"""Recompute every reported number from the raw per-incident and per-stream outputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from csmm import stats
from csmm.arms import ACCOUNT_BOUND, CROSS_BASELINES

ORACLE = "Oracle_reference"
LABELS = {
    "A0_random": "A0 random order",
    "A0c_count": "A0c session count",
    "A1_stateless": "A1 single-session judge (latest session)",
    "A2_accumulator": "A2 per-account accumulator",
    "A2g_account_gbt": "A2g boosted trees on account aggregates",
    "A4_inventory": "A4 per-account tactic inventory",
    "LEA_acct": "LEA-acct (same-account links only)",
    "A3_cluster": "A3 online embedding clustering",
    "A3c_tagcount": "A3c distinct-account tag counter",
    "A5h_graph": "A5h graph heuristic (union-find chains)",
    "A5m_mlp": "A5m MLP on node features",
    "A5t_gbt": "A5t boosted trees on node features",
    "A5g_gcn": "A5g GCN",
    "A5g_sage": "A5g GraphSAGE",
    "A5g_gat": "A5g GAT",
    "A5g_gin": "A5g GIN",
    "LEA": "LEA linked-evidence accumulator (ours)",
    "LEA_other_option": "LEA, demotion switched (ablation)",
    "LEA_components": "LEA-components, first design: hard online components (ablation)",
    "LEA_noart": "LEA without artifact and rare-token features (ablation)",
    "LEA_art": "LEA-art, artifact-token overlap only (ablation)",
    ORACLE: "Oracle account ranking (uses labels; ceiling)",
}


def load(results: Path, kind: str, condition: str) -> pd.DataFrame:
    return pd.read_csv(results / f"{kind}_{condition}.csv.gz")


def conditions_done(results: Path) -> list[str]:
    return sorted(p.name[len("incidents_") : -len(".csv.gz")] for p in results.glob("incidents_*.csv.gz"))


def arm_table(inc: pd.DataFrame, st: pd.DataFrame, budget: int = 8) -> pd.DataFrame:
    """One row per arm for one condition: recall with stream-bootstrap interval and secondary metrics."""
    rows = []
    col = f"caught_b{budget}"
    for arm in inc["arm"].unique():
        x = stats.stream_means(inc, arm, col).to_numpy()
        est, lo, hi = stats.bootstrap_mean(x)
        sub = inc[inc["arm"] == arm]
        s = st[(st["arm"] == arm) & (st["budget"] == budget) & (st["dedup"] == 0)]
        g = st[(st["arm"] == arm) & (st["budget"] == 0)]
        caught = sub[sub[col] == 1] if budget == 8 else sub.iloc[0:0]
        seed_recall = sub.groupby("seed")[col].mean()
        row = {
            "arm": arm, "seeds": int(sub["seed"].nunique()), "recall": est, "ci_low": lo, "ci_high": hi,
            "seed_min": float(seed_recall.min()), "seed_max": float(seed_recall.max()),
            "recall_dedup_variant": float(stats.stream_means(inc, arm, f"caughtd_b{budget}").mean()),
            "precision": float(s["credited"].sum() / max(s["alerts"].sum(), 1)),
            "repeat_alerts_per_stream": float(s["repeats"].mean()),
            "lookalike_alerts_per_stream": float(s["alerts_lookalike"].mean()),
            "benign_alerts_per_stream": float(s["alerts_benign"].mean()),
            "non_anchor_actor_account_appearances_per_stream": float(s["implicated"].mean()),
            "pack_impurity": float(s["impurity"].mean()),
            "ms_per_stream": float(g["ms"].mean()),
            "link_precision": float(g["link_tp"].sum() / g["link_pred"].sum()) if g["link_pred"].sum() else float("nan"),
            "link_recall": float(g["link_tp"].sum() / g["link_true"].sum()) if g["link_true"].sum() else float("nan"),
        }
        if budget == 8:
            row.update(
                recall_half_pure=float(stats.stream_means(inc, arm, "pack_half_pure").mean()),
                recall_evidence_complete=float(stats.stream_means(inc, arm, "evidence_complete").mean()),
                mean_fraction_arrived_at_catch=float(caught["delay"].mean()) if len(caught) else float("nan"),
                caught_before_last_session=float(stats.stream_means(inc, arm, "before_last").mean()),
            )
        rows.append(row)
    return pd.DataFrame(rows)


def queue_stability(dev: pd.DataFrame, test: pd.DataFrame, budget: int = 8) -> pd.DataFrame:
    """Alert volume on ``test`` streams of a score threshold calibrated on ``dev`` streams.

    For each arm and training seed the threshold is the score that raises ``budget`` alerts per
    stream on average over the development streams (an alert = an account whose score reaches
    the threshold at some daily review; counts are capped at the 32 stored top scores). It is then applied unchanged to the test streams.
    Returns, per arm (mean over seeds): alerts raised per stream divided by the budget, the share
    of raised alerts beyond the budget (overflow), and the share of streams over the budget.
    """
    rows = []
    d0, t0 = dev[dev["budget"] == 0], test[test["budget"] == 0]
    for (arm, seed), t in t0.groupby(["arm", "seed"]):
        if arm == ORACLE:
            continue
        d = d0[(d0["arm"] == arm) & (d0["seed"] == seed)]
        if d.empty or "top_scores" not in d or d["top_scores"].isna().all():
            continue
        if "top_scores" not in t or t["top_scores"].isna().all():
            continue  # outputs written before top scores were stored (seen-family diagnostic)
        pooled = np.sort(np.concatenate([np.array(json.loads(x), dtype=float) for x in d["top_scores"]]))[::-1]
        k = budget * len(d)
        if pooled.size < k:
            continue
        theta = pooled[k - 1]
        raised = np.array([int((np.array(json.loads(x), dtype=float) >= theta).sum()) for x in t["top_scores"]])
        rows.append(
            {
                "arm": arm, "seed": seed, "alerts_over_budget_ratio": float(raised.mean() / budget),
                "overflow_share": float(np.maximum(raised - budget, 0).sum() / max(raised.sum(), 1)),
                "streams_over_budget": float((raised > budget).mean()),
                "dev_alerts_per_stream": float(np.mean([(np.array(json.loads(x), dtype=float) >= theta).sum() for x in d["top_scores"]])),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).groupby("arm", sort=False).mean(numeric_only=True).drop(columns="seed").reset_index()


def by_group(inc: pd.DataFrame, arm_a: str, arm_b: str, col: str = "caught_b8") -> pd.DataFrame:
    """Per family group: recall of both arms and their difference; plus leave-one-group-out estimates."""
    def per_inc(arm: str) -> pd.Series:
        return inc[inc["arm"] == arm].groupby(["stream", "incident", "group"])[col].mean()

    a, b = per_inc(arm_a), per_inc(arm_b)
    d = pd.DataFrame({"a": a, "b": b}).reset_index()
    out = d.groupby("group").agg(incidents=("a", "size"), recall_a=("a", "mean"), recall_b=("b", "mean")).reset_index()
    out["diff"] = out["recall_a"] - out["recall_b"]
    loo = []
    for g in out["group"]:
        rest = d[d["group"] != g]
        per_stream = rest.assign(diff=rest["a"] - rest["b"]).groupby("stream")["diff"].mean()
        loo.append(float(per_stream.mean()))
    out["diff_without_this_group"] = loo
    return out


def summarise(results: Path, selected: dict, dev_tuning: pd.DataFrame | None = None) -> dict:
    """Build the summary (headline, tables) from raw outputs in ``results``."""
    conds = conditions_done(results)
    tables = {c: arm_table(load(results, "incidents", c), load(results, "streams", c)) for c in conds}
    summary: dict = {"conditions": conds}
    if dev_tuning is not None:
        best = dev_tuning.sort_values(["recall_b8", "recall_b16"], ascending=False).groupby("arm").head(1).set_index("arm")
        dev = {a: (float(best.loc[a, "recall_b8"]), float(best.loc[a, "recall_b16"])) for a in best.index}

        def pick(names: tuple[str, ...]) -> str:
            return max((n for n in names if n in dev), key=lambda n: (dev[n], -names.index(n)))

        summary["dev_selected_account_bound"] = pick(ACCOUNT_BOUND)
        summary["dev_selected_cross_baseline"] = pick(CROSS_BASELINES)
        summary["dev_recall_b8"] = {a: v[0] for a, v in dev.items()}
    if "k4" in conds:
        inc = load(results, "incidents", "k4")
        t = tables["k4"].set_index("arm")
        comp = summary.get("dev_selected_account_bound")
        if comp:
            h1 = stats.paired_difference(inc, "LEA", comp, "caught_b8")
            h1["verdict"] = stats.h1_verdict(float(h1["diff"]), float(h1["ci_low"]))
            summary["h1"] = h1
            summary["h1_by_group"] = by_group(inc, "LEA", comp).to_dict("records")
        cross = summary.get("dev_selected_cross_baseline")
        if cross:
            summary["h2_descriptive"] = stats.paired_difference(inc, "LEA", cross, "caught_b8")
        best_acct = t.loc[[a for a in ACCOUNT_BOUND if a in t.index], "recall"].idxmax()
        best_cross = t.loc[[a for a in CROSS_BASELINES if a in t.index], "recall"].idxmax()
        summary["post_hoc_best_on_test"] = {
            "account_bound": stats.paired_difference(inc, "LEA", best_acct, "caught_b8"),
            "cross_account": stats.paired_difference(inc, "LEA", best_cross, "caught_b8"),
        }
        summary["budget_curve_k4"] = {
            arm: {str(b): float(stats.stream_means(inc, arm, f"caught_b{b}").mean()) for b in (4, 8, 16, 32)}
            for arm in inc["arm"].unique()
        }
    summary["recall_b8_by_condition"] = {c: {r["arm"]: r["recall"] for _, r in tables[c].iterrows()} for c in conds}
    comp, cross = summary.get("dev_selected_account_bound"), summary.get("dev_selected_cross_baseline")
    if comp and cross:
        # Descriptive paired contrasts (secondary): LEA against fixed reference arms in every
        # condition at B = 8, and against the comparator at every budget in the primary condition.
        contrasts: dict[str, dict] = {}
        for c in conds:
            inc_c = load(results, "incidents", c)
            have = set(inc_c["arm"].unique())
            contrasts[c] = {
                b: stats.paired_difference(inc_c, "LEA", b, "caught_b8")
                for b in dict.fromkeys((comp, cross, "LEA_acct", "LEA_noart", "LEA_components"))
                if b in have and "LEA" in have
            }
        summary["contrasts_b8_by_condition"] = contrasts
        if "k4" in conds:
            inc = load(results, "incidents", "k4")
            summary["contrast_by_budget_k4"] = {
                str(b): stats.paired_difference(inc, "LEA", comp, f"caught_b{b}") for b in (4, 8, 16, 32)
            }
    summary["selected_configs"] = selected
    return {"summary": summary, "tables": tables}


def fmt(x: float, digits: int = 3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}f}"


def markdown_primary(table: pd.DataFrame) -> str:
    """Primary-condition table as Markdown, ordered by arm family."""
    order = [a for a in LABELS if a in set(table["arm"])]
    t = table.set_index("arm").loc[order]
    head = (
        "| Arm | Seeds | Recall at B=8 [95% CI] | Recall, half-pure pack | Recall, dedup variant | Precision | "
        "Repeat alerts | Lookalike alerts | Non-anchor-actor account appearances (dedup. within pack) | ms per stream |\n|---|---|---|---|---|---|---|---|---|---|\n"
    )
    lines = []
    for arm, r in t.iterrows():
        lines.append(
            f"| {LABELS[str(arm)]} | {int(r['seeds'])} | {fmt(r['recall'])} [{fmt(r['ci_low'])}, {fmt(r['ci_high'])}] | "
            f"{fmt(r['recall_half_pure'])} | {fmt(r['recall_dedup_variant'])} | {fmt(r['precision'])} | "
            f"{fmt(r['repeat_alerts_per_stream'], 2)} | {fmt(r['lookalike_alerts_per_stream'], 2)} | "
            f"{fmt(r['non_anchor_actor_account_appearances_per_stream'], 2)} | {fmt(r['ms_per_stream'], 1)} |"
        )
    return head + "\n".join(lines) + "\n"


def markdown_conditions(summary: dict, conds: list[str]) -> str:
    rec = summary["recall_b8_by_condition"]
    conds = [c for c in conds if c in rec]
    arms = [a for a in LABELS if a in rec[conds[0]]]
    out = "| Arm | " + " | ".join(conds) + " |\n|---|" + "---|" * len(conds) + "\n"
    for a in arms:
        out += f"| {LABELS[a]} | " + " | ".join(fmt(rec[c].get(a, float('nan'))) for c in conds) + " |\n"
    return out


def markdown_contrasts(summary: dict, conds: list[str]) -> str:
    """Paired differences LEA minus a reference arm, per condition, with stream-bootstrap intervals."""
    con = summary["contrasts_b8_by_condition"]
    conds = [c for c in conds if c in con]
    refs = list(dict.fromkeys(b for c in conds for b in con[c]))
    out = "| Condition | " + " | ".join(f"LEA minus {LABELS[b]}" for b in refs) + " |\n|---|" + "---|" * len(refs) + "\n"
    for c in conds:
        cells = []
        for b in refs:
            d = con[c].get(b)
            cells.append(f"{d['diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]" if d else "n/a")
        out += f"| {c} | " + " | ".join(cells) + " |\n"
    if "contrast_by_budget_k4" in summary:
        cb = summary["contrast_by_budget_k4"]
        ref = next(iter(cb.values()))["arm_b"]
        out += f"\n| Budget (k4) | LEA | {LABELS[ref]} | Difference [95% CI] |\n|---|---|---|---|\n"
        for b, d in cb.items():
            out += f"| B = {b} | {d['mean_a']:.3f} | {d['mean_b']:.3f} | {d['diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] |\n"
    return out


def write_report(results: Path, selected: dict, dev_tuning: pd.DataFrame | None, out_dir: Path) -> dict:
    """Write summary.json, per-condition tables and the Markdown fragments used by RESULTS.md."""
    res = summarise(results, selected, dev_tuning)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_streams = results.parent / "dev_val" / "streams_k4.csv.gz"
    if dev_streams.exists() and (results / "streams_k4.csv.gz").exists():
        q = queue_stability(pd.read_csv(dev_streams), load(results, "streams", "k4"))
        if not q.empty:
            q.to_csv(out_dir / "table_queue_k4.csv", index=False)
            res["summary"]["queue_stability_k4"] = q.set_index("arm").to_dict("index")
    for c, t in res["tables"].items():
        t.to_csv(out_dir / f"table_{c}.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(res["summary"], indent=1, sort_keys=True, default=float))
    if "k4" in res["tables"]:
        (out_dir / "table_primary.md").write_text(markdown_primary(res["tables"]["k4"]))
    order = ["k1", "k2", "k4", "kn", "k4_scrub", "kn_scrub_stress", "k4_density_half", "k4_density_double", "k4_slow"]
    (out_dir / "table_conditions.md").write_text(markdown_conditions(res["summary"], order))
    if "contrasts_b8_by_condition" in res["summary"]:
        (out_dir / "table_contrasts.md").write_text(markdown_contrasts(res["summary"], order))
    return res["summary"]


def figure(summary: dict, path: Path) -> None:
    """Figure 1: recall at B = 8 against account rotation, and recall against the alert budget at k = 4."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rec = summary["recall_b8_by_condition"]
    ks = [c for c in ("k1", "k2", "k4", "kn") if c in rec]
    show = ["LEA", summary.get("dev_selected_account_bound", "A2_accumulator"), summary.get("dev_selected_cross_baseline", "A5h_graph"), "A1_stateless", ORACLE]
    show = list(dict.fromkeys(show))
    style = {"LEA": ("#b5179e", "o", "-"), ORACLE: ("#888888", "", ":")}
    palette = ["#1d3557", "#2a9d8f", "#e76f51", "#6a4c93"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), constrained_layout=True)
    for i, arm in enumerate(show):
        colour, marker, ls = style.get(arm, (palette[i % 4], "s^Dv"[i % 4], "--"))
        axes[0].plot(range(len(ks)), [rec[k].get(arm, np.nan) for k in ks], color=colour, marker=marker, ls=ls, label=LABELS[arm])
        if "budget_curve_k4" in summary and arm in summary["budget_curve_k4"]:
            b = summary["budget_curve_k4"][arm]
            axes[1].plot([4, 8, 16, 32], [b[str(x)] for x in (4, 8, 16, 32)], color=colour, marker=marker, ls=ls)
    axes[0].set_xticks(range(len(ks)), [{"k1": "1", "k2": "2", "k4": "4", "kn": "one per\nsession"}[k] for k in ks])
    axes[0].set_xlabel("accounts per incident (rotation)")
    axes[0].set_ylabel("incident recall at B = 8")
    axes[0].set_title("Unseen families, 8 alerts per stream", fontsize=10)
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks([4, 8, 16, 32], ["4", "8", "16", "32"])
    axes[1].set_xlabel("alert budget B (alerts per stream)")
    axes[1].set_ylabel("incident recall at k = 4")
    axes[1].set_title("Budget curve at k = 4", fontsize=10)
    for ax in axes:
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    fig.legend(loc="outside lower center", ncol=2, fontsize=8, frameon=False)
    fig.suptitle("Simulated replay built from FragBench fragments (not real traffic)", fontsize=9)
    fig.savefig(path, dpi=160)
    plt.close(fig)
