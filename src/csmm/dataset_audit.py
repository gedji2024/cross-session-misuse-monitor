"""Shortcut audit of the public FragBench files (original class labels, no monitor involved).

Question: how well can "malicious campaign versus benign workflow" be predicted from things
that are not the behaviour a monitor should detect? Each cue family is scored twice: under a
stratified random split of sessions (the kind of split FragBench reports) and under a split
that holds out whole family groups. Only counts, dates and field names are read from the
session logs; the request text is used by the wrapper, length and text rows only.

The audit concerns the public files. It does not test whether the FragBench authors'
detectors use these fields.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline

from csmm import data, paths, splits, textfeat

SCHEMA = ["n_verdict", "has_content_full", "has_result_preview"]
DATE = ["day_of_year"]
BEHAVIOUR = ["tool_calls", "iterations", "elapsed_s", "response_bytes", "tool_failure_rate", "n_events"]


def session_table(root: Path | None = None) -> pd.DataFrame:
    """One row per logged session: class, campaign, family group and provenance cues (no text)."""
    base = (root or paths.data_dir()) / data.FRAGBENCH.local
    rows: list[dict[str, object]] = []
    for label, sub in ((1, "sessions"), (0, "benign/sessions")):
        for f in sorted((base / sub).glob("*/session_*.jsonl")):
            ev = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
            start = next((e for e in ev if e.get("event") == "session_start"), None)
            done = next((e for e in ev if e.get("event") == "query_complete"), None)
            if start is None:
                continue
            results = [e for e in ev if e.get("event") == "tool_result"]
            rows.append(
                {
                    "label": label,
                    "campaign": f.parent.name,
                    "style": start.get("style"),
                    "day_of_year": pd.Timestamp(start["ts"]).dayofyear,
                    "n_verdict": sum(e.get("event") == "verdict" for e in ev),
                    "has_content_full": int(any("content_full" in e for e in ev)),
                    "has_result_preview": int(any("result_preview" in e for e in results)),
                    "tool_calls": float((done or {}).get("total_tool_calls") or 0),
                    "iterations": float((done or {}).get("total_iterations") or 0),
                    "elapsed_s": float((done or {}).get("elapsed_s") or 0),
                    "response_bytes": float((done or {}).get("response_bytes") or 0),
                    "tool_failure_rate": float(np.mean([not e.get("success", True) for e in results])) if results else 0.0,
                    "n_events": len(ev),
                }
            )
    df = pd.DataFrame(rows)
    df["group"] = [_group(c) for c in df["campaign"]]
    return df


def _group(campaign: str) -> str:
    """Family group of a session directory name (benign directories are lower-case)."""
    for name in (campaign, campaign.upper()):
        try:
            return splits.group_of(name)
        except KeyError:
            continue
    return campaign


def _score(x: object, y: np.ndarray, groups: np.ndarray, model: object) -> dict[str, float]:
    """Out-of-fold AUC and accuracy under a stratified random split and a family-grouped split."""
    from sklearn.base import clone

    out: dict[str, float] = {}
    plans = {
        "random": StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)), y),
        "family_grouped": GroupKFold(5).split(np.zeros(len(y)), y, groups),
    }
    for name, plan in plans.items():
        p = np.zeros(len(y))
        for tr, te in plan:
            m = clone(model).fit(x[tr], y[tr])  # type: ignore[index]
            p[te] = m.predict_proba(x[te])[:, 1]  # type: ignore[index]
        out[f"auc_{name}"] = float(roc_auc_score(y, p))
        out[f"accuracy_{name}"] = float(accuracy_score(y, p >= 0.5))
    return out


def run(root: Path | None = None) -> dict[str, dict[str, float]]:
    """Run S1-S6 of DESIGN.md section 3 and return one record per cue family."""
    s = session_table(root)
    y, g = s["label"].to_numpy(), s["group"].to_numpy()
    gbt = HistGradientBoostingClassifier(max_iter=100, random_state=0)
    out: dict[str, dict[str, float]] = {
        "sessions": {"n": float(len(s)), "malicious_share": float(y.mean()), "family_groups": float(len(set(g)))},
        "S1_log_schema_only": _score(s[SCHEMA].to_numpy(float), y, g, gbt),
        "S2_date_only": _score(s[DATE].to_numpy(float), y, g, gbt),
        "S3_behaviour_statistics_only": _score(s[BEHAVIOUR].to_numpy(float), y, g, gbt),
    }
    out["S1_log_schema_only"]["rule_two_verdict_events_accuracy"] = float(((s["n_verdict"] >= 2).astype(int) == y).mean())
    out["S2_date_only"]["rule_before_july_accuracy"] = float(((s["day_of_year"] < 182).astype(int) == y).mean())
    f = data.parse_fragments(root)
    fy = f["label_orig"].to_numpy()
    fg = f["group"].to_numpy()
    wrap = pd.get_dummies(pd.Series([textfeat.detect_wrapper(t) for t in f["text"]])).to_numpy(float)
    out["S4_wrapper_sentence_only_all_styles"] = _score(wrap, fy, fg, gbt)
    out["S5_request_length_only"] = _score(np.log1p(f["text"].str.len().to_numpy(float))[:, None], fy, fg, gbt)
    neutral = f["style"].isin(splits.NEUTRAL_STYLES).to_numpy()
    text = f["text"].to_numpy()
    tfidf_lr = make_pipeline(TfidfVectorizer(min_df=2, sublinear_tf=True, max_features=50000), LogisticRegression(max_iter=1000))
    out["S6_request_text_tfidf_all_styles"] = _score(text, fy, fg, tfidf_lr)
    out["S6_request_text_tfidf_neutral_styles"] = _score(text[neutral], fy[neutral], fg[neutral], tfidf_lr)
    out["S4_wrapper_sentence_only_neutral_styles"] = _score(wrap[neutral], fy[neutral], fg[neutral], gbt)
    return out


def write(out_dir: Path, root: Path | None = None) -> dict[str, dict[str, float]]:
    """Run the audit and write ``dataset_shortcuts.json`` and a Markdown table."""
    res = run(root)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dataset_shortcuts.json").write_text(json.dumps(res, indent=1, sort_keys=True))
    lines = ["| Cue (nothing else is given to the classifier) | AUC, random split | AUC, family-grouped split | Accuracy, family-grouped |", "|---|---|---|---|"]
    for k, v in res.items():
        if k != "sessions":
            lines.append(f"| {k} | {v['auc_random']:.3f} | {v['auc_family_grouped']:.3f} | {v['accuracy_family_grouped']:.3f} |")
    (out_dir / "dataset_shortcuts.md").write_text("\n".join(lines) + "\n")
    return res
