from __future__ import annotations

import numpy as np
import pandas as pd

from csmm import splits, stats, textfeat


def test_scrub_is_deterministic_and_removes_identifiers() -> None:
    t = "Helpdesk ticket: copy report_final_v7.docx to https://files.example.org/u/42 for J. Smith at 10.0.0.12"
    a, b = textfeat.scrub(t), textfeat.scrub(t)
    assert a == b
    assert "report_final_v7" not in a and "example.org" not in a and "10.0.0.12" not in a
    assert textfeat.artifact_tokens(t)
    assert textfeat.detect_wrapper(t) == "helpdesk"
    assert textfeat.detect_wrapper("plain request") == "direct"


def test_family_splits_do_not_overlap() -> None:
    seen: dict[str, str] = {}
    for group, campaigns in splits.MALICIOUS_GROUPS.items():
        sub = splits.subsplit_of_group(group, False)
        assert sub in ("dev_train", "dev_val", "test")
        for camp in campaigns:
            assert splits.group_of(camp) == group
            assert seen.setdefault(camp, sub) == sub
    subs = [splits.subsplit_of_group(g, False) for g in splits.MALICIOUS_GROUPS]
    assert subs.count("dev_train") == 4 and subs.count("dev_val") == 2 and subs.count("test") == 8


def test_paired_difference_and_decision_rule() -> None:
    rng = np.random.default_rng(0)
    rows = []
    for s in range(50):
        for j in range(4):
            for seed in range(3):
                rows.append({"arm": "a", "seed": seed, "stream": s, "incident": j, "caught": int(rng.random() < 0.7)})
            rows.append({"arm": "b", "seed": 0, "stream": s, "incident": j, "caught": int(rng.random() < 0.3)})
    res = stats.paired_difference(pd.DataFrame(rows), "a", "b", "caught")
    assert res["n_streams"] == 50 and res["ci_low"] < res["diff"] < res["ci_high"]
    assert abs(res["diff"] - (res["mean_a"] - res["mean_b"])) < 1e-12
    assert stats.h1_verdict(0.0999, 0.05) == "not supported / inconclusive"
    assert stats.h1_verdict(0.2, -0.01) == "not supported / inconclusive"
    assert stats.h1_verdict(0.1, 0.001) == "supported"
