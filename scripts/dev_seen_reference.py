"""Development diagnostic: the frozen configurations on *seen* families.

Runs every selected arm (training seed 0) on 60 fresh dev-train streams (indices 200-259, never
used for fitting, same campaigns as the training streams) at k = 4. It separates "the model is
broken" from "the model does not transfer to unseen families". The lookalike mix of dev-train
streams differs from validation and test streams (all 160 lookalikes come from the six training
campaigns), so absolute values are not comparable across splits. Label-dependent, development
families only.
"""

from __future__ import annotations

import json

import pandas as pd

from csmm import paths, report
from csmm.arms import Fitted
from csmm.experiment import evaluate, final_entries
from csmm.world import World


def main() -> None:
    res = paths.results_dir()
    selected = json.loads((res / "dev" / "selected.json").read_text())
    w = World()
    evaluate(w, final_entries(selected, Fitted(w), (0,)), "dev_train", range(200, 260), ("k4",), res / "dev_seen", workers=1)
    report.write_report(res / "dev_seen", selected, pd.read_csv(res / "dev" / "tuning.csv"), res / "report_dev_seen")


if __name__ == "__main__":
    main()
