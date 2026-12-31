"""Command line: ``csmm fetch | features | dataset-audit | audit | tune | freeze | evaluate | report | smoke``."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import pandas as pd
import yaml

from csmm import paths


def load_config(path: str | None) -> dict:
    p = Path(path) if path else paths.repo_root() / "configs" / "default.yaml"
    return yaml.safe_load(p.read_text())


def cmd_fetch(args: argparse.Namespace) -> None:
    from csmm import data

    for pin in data.PINS if args.all else (data.FRAGBENCH,):
        print("fetching", pin.repo, "@", pin.commit, f"({pin.licence})")
        data.fetch(pin)
    print(len(data.load_fragments(refresh=True)), "requests parsed")


def cmd_features(args: argparse.Namespace) -> None:
    """Embeddings and guard scores for every request that can occur in a replay (CPU, about 2 h)."""
    from csmm import data, encoders, splits, textfeat

    df = data.load_fragments()
    encoders.embed(df["text"].tolist())
    encoders.embed([textfeat.scrub(t) for t in df["text"]])
    if args.no_guard:
        return
    dev = df[df["subsplit"] != "test"]
    test = df[(df["subsplit"] == "test") & (df["seed"] >= splits.TEST_EVAL_MIN_SEED)]
    for texts in (dev["text"].tolist(), test["text"].tolist(), [textfeat.scrub(t) for t in test["text"]]):
        encoders.guard_scores(sorted(set(texts)), batch_size=args.batch_size, threads=args.threads, log=True)


def cmd_audit(args: argparse.Namespace) -> None:
    from csmm import audit
    from csmm.world import World

    w = World()
    out = paths.results_dir() / "audit"
    out.mkdir(parents=True, exist_ok=True)
    cues = audit.cue_audit(w, args.split, args.streams)
    (out / f"cues_{args.split}.json").write_text(json.dumps(cues, indent=1, sort_keys=True))
    audit.collision_audit(w, args.split, args.streams).to_csv(out / f"collisions_{args.split}.csv", index=False)
    print(json.dumps(cues, indent=1, sort_keys=True))


def cmd_tune(args: argparse.Namespace) -> None:
    from csmm.arms import Fitted
    from csmm.experiment import tune
    from csmm.world import World

    w = World()
    sel = tune(w, Fitted(w), paths.results_dir() / "dev", workers=args.workers, only=tuple(args.only or ()))
    print(json.dumps(sel, indent=1, sort_keys=True))


def cmd_dataset_audit(args: argparse.Namespace) -> None:
    """Shortcut audit of the public FragBench files (original labels; no monitor involved)."""
    from csmm import dataset_audit

    res = dataset_audit.write(paths.results_dir() / "audit")
    print(json.dumps(res, indent=1, sort_keys=True))


def _git(*a: str) -> str:
    return subprocess.run(["git", *a], cwd=paths.repo_root(), capture_output=True, text=True, check=True).stdout.strip()


def cmd_freeze(args: argparse.Namespace) -> None:
    """Record the commit and the selected configurations before any test output exists."""
    res = paths.results_dir()
    if any((res / "test").glob("incidents_*.csv.gz")):
        raise SystemExit("test outputs already exist; the freeze must come first")
    if _git("status", "--porcelain", "--", "src", "configs", "results/dev", "DESIGN.md"):
        raise SystemExit("commit code, configs, DESIGN.md and results/dev before freezing")
    sel = (res / "dev" / "selected.json").read_bytes()
    freeze = {
        "commit": _git("rev-parse", "HEAD"),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "selected_sha256": hashlib.sha256(sel).hexdigest(),
        "config_sha256": hashlib.sha256((paths.repo_root() / "configs" / "default.yaml").read_bytes()).hexdigest(),
        "note": "No monitor had been run on any test-family stream when this file was written.",
    }
    (res / "freeze.json").write_text(json.dumps(freeze, indent=1, sort_keys=True))
    print(json.dumps(freeze, indent=1))


def cmd_evaluate(args: argparse.Namespace) -> None:
    from csmm.arms import Fitted
    from csmm.experiment import evaluate, final_entries
    from csmm.world import World

    cfg = load_config(args.config)
    res = paths.results_dir()
    if args.split == "test" and not (res / "freeze.json").exists():
        raise SystemExit("run `csmm freeze` first: test evaluation needs a recorded freeze")
    selected = json.loads((res / "dev" / "selected.json").read_text())
    w = World()
    entries = final_entries(selected, Fitted(w), tuple(cfg["training_seeds"]))
    conds = tuple(args.conditions or cfg["conditions"])
    n = args.streams or cfg["streams"][args.split]
    evaluate(w, entries, args.split, range(n), conds, res / args.split, workers=args.workers or cfg["workers"])


def cmd_report(args: argparse.Namespace) -> None:
    from csmm import report

    res = paths.results_dir()
    selected = json.loads((res / "dev" / "selected.json").read_text())
    tuning = pd.read_csv(res / "dev" / "tuning.csv")
    summary = report.write_report(res / args.split, selected, tuning, res / f"report_{args.split}")
    report.figure(summary, res / f"report_{args.split}" / "figure1.png")
    if "h1" in summary:
        h = summary["h1"]
        print(f"H1: LEA {h['mean_a']:.4f} vs {h['arm_b']} {h['mean_b']:.4f}; diff {h['diff']:.4f} [{h['ci_low']:.4f}, {h['ci_high']:.4f}] -> {h['verdict']}")


def cmd_smoke(args: argparse.Namespace) -> None:
    """End-to-end run on the synthetic corpus (no data, no model download). Numbers mean nothing."""
    import os
    import tempfile

    from csmm import report
    from csmm.arms import Fitted
    from csmm.experiment import evaluate, final_entries, tune
    from csmm.synthetic import synthetic_world

    tmp = Path(tempfile.mkdtemp(prefix="csmm-smoke-"))
    os.environ["CSMM_CACHE_DIR"] = str(tmp / "cache")
    w = synthetic_world()
    f = Fitted(w, tag="smoke", n_node_graphs=8)
    f._train = [w.pair("dev_train", i, ("k1", "k2", "k4", "kn")[i % 4]) for i in range(12)]
    import csmm.experiment as ex

    ex.N_VAL_STREAMS = 6  # type: ignore[attr-defined]
    for g in ("gcn", "sage", "gat", "gin"):
        f._mem[f"node_{g}_0"] = None
    sel = tune(w, f, tmp / "dev", only=("A0c_count", "A1_stateless", "A2_accumulator", "A3_cluster", "A5h_graph", "LEA", "LEA_acct"))
    evaluate(w, final_entries(sel, f, (0,)), "test", range(6), ("k4", "k1"), tmp / "test")
    s = report.write_report(tmp / "test", sel, pd.read_csv(tmp / "dev" / "tuning.csv"), tmp / "report")
    print("smoke ok (synthetic data, numbers are meaningless):", {k: round(v, 3) for k, v in s["recall_b8_by_condition"]["k4"].items()})


def main() -> None:
    p = argparse.ArgumentParser(prog="csmm", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("fetch")
    a.add_argument("--all", action="store_true", help="also fetch CSTM-Bench (not used by the reported runs)")
    a.set_defaults(fn=cmd_fetch)
    a = sub.add_parser("features")
    a.add_argument("--no-guard", action="store_true")
    a.add_argument("--threads", type=int, default=3)
    a.add_argument("--batch-size", type=int, default=4, help="guard-model batch (memory only; padding is masked)")
    a.set_defaults(fn=cmd_features)
    a = sub.add_parser("audit")
    a.add_argument("--split", default="dev_val", choices=["dev_train", "dev_val", "test"])
    a.add_argument("--streams", type=int, default=60)
    a.set_defaults(fn=cmd_audit)
    sub.add_parser("dataset-audit").set_defaults(fn=cmd_dataset_audit)
    a = sub.add_parser("tune")
    a.add_argument("--workers", type=int, default=1)
    a.add_argument("--only", nargs="*")
    a.set_defaults(fn=cmd_tune)
    sub.add_parser("freeze").set_defaults(fn=cmd_freeze)
    a = sub.add_parser("evaluate")
    a.add_argument("--split", default="test", choices=["dev_val", "test"])
    a.add_argument("--conditions", nargs="*")
    a.add_argument("--streams", type=int)
    a.add_argument("--workers", type=int)
    a.add_argument("--config")
    a.set_defaults(fn=cmd_evaluate)
    a = sub.add_parser("report")
    a.add_argument("--split", default="test")
    a.set_defaults(fn=cmd_report)
    sub.add_parser("smoke").set_defaults(fn=cmd_smoke)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
