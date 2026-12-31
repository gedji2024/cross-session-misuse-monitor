"""Tuning on dev-validation streams and evaluation with raw per-incident outputs."""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from math import comb
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from csmm import arms as arms_mod
from csmm.arms import Arm, Config, Fitted
from csmm.replay import BUDGETS, PRIMARY_BUDGET, Monitor, MonitorOutput, oracle_output, review
from csmm.simulate import Stream
from csmm.world import N_VAL_STREAMS, World

SEEDS = (0, 1, 2, 3, 4)
Entry = tuple[str, int, Monitor | None]
ORACLE = "Oracle_reference"
_G: dict[str, Any] = {}


def grouping_counts(stream: Stream, out: MonitorOutput) -> tuple[int, int, int]:
    """Cross-account pair counts of the final grouping: (true positive, predicted, true)."""
    df = pd.DataFrame({"g": out.groups[-1], "a": stream.account, "t": stream.actor})

    def pairs(cols: list[str]) -> int:
        return int(sum(comb(int(c), 2) for c in df.groupby(cols).size()))

    pred = pairs(["g"]) - pairs(["g", "a"])
    true = pairs(["t"]) - pairs(["t", "a"])
    tp = pairs(["g", "t"]) - pairs(["g", "t", "a"])
    return tp, pred, true


TOP_SCORES = 32
QUEUE_CONDITIONS = ("k4",)  # top scores are stored for the primary condition only (file size)


def top_scores(out: MonitorOutput, k: int = TOP_SCORES) -> list[float]:
    """The k highest per-account scores of a stream (each account's maximum over review days).

    Stored so that a fixed alert threshold can be calibrated on development streams and applied
    unchanged to test streams (queue stability), without rerunning any monitor.
    """
    with np.errstate(invalid="ignore"):
        best = np.max(np.where(np.isfinite(out.scores), out.scores, -np.inf), axis=0)
    best = np.sort(best[np.isfinite(best)])[::-1][:k]
    return [float(f"{x:.5g}") for x in best]


def run_stream(
    world: World, split: str, index: int, condition: str, entries: list[Entry], budgets: tuple[int, ...] = BUDGETS,
    full: bool = True,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Run every monitor on one stream. Returns incident rows, stream rows and alert rows."""
    stream, view = world.pair(split, index, condition)
    inc_rows, stream_rows, alert_rows = [], [], []
    for arm, seed, monitor in [*entries, (ORACLE, 0, None)] if full else entries:
        t0 = time.perf_counter()
        out = monitor.run(view) if monitor is not None else oracle_output(stream)
        ms = 1000.0 * (time.perf_counter() - t0)
        key = {"arm": arm, "seed": seed, "condition": condition, "stream": index}
        merged: dict[int, dict] = {}
        for b in budgets:
            for dedup in (False, True) if full else (False,):
                rows, srow = review(stream, out, b, dedup)
                suffix = f"{'d' if dedup else ''}_b{b}"
                for r in rows:
                    m = merged.setdefault(r["incident"], {**key, "incident": r["incident"], "campaign": r["campaign"], "group": r["group"]})
                    m[f"caught{suffix}"] = r["caught"]
                    if b == PRIMARY_BUDGET and not dedup:
                        m.update({k: r[k] for k in ("day", "delay", "pack_half_pure", "evidence_complete", "before_last")})
                alerts = srow.pop("alert_rows")
                stream_rows.append({**key, "budget": b, "dedup": int(dedup), **srow})
                if full and b == PRIMARY_BUDGET and not dedup:
                    alert_rows += [{**key, **a} for a in alerts]
        if full:
            tp, pred, true = grouping_counts(stream, out)
            stream_rows.append(
                {**key, "budget": 0, "dedup": 0, "ms": ms, "link_tp": tp, "link_pred": pred, "link_true": true,
                 "top_scores": json.dumps(top_scores(out)) if condition in QUEUE_CONDITIONS else ""}
            )
        inc_rows += list(merged.values())
    return inc_rows, stream_rows, alert_rows


def _work(job: tuple[str, int, str, bool]) -> tuple[list[dict], list[dict], list[dict]]:
    split, index, condition, full = job
    return run_stream(_G["world"], split, index, condition, _G["entries"], _G["budgets"], full)


def run_many(
    world: World, split: str, indices: range, condition: str, entries: list[Entry], budgets: tuple[int, ...] = BUDGETS,
    full: bool = True, workers: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run monitors on many streams, optionally in forked worker processes."""
    _G.update(world=world, entries=entries, budgets=budgets)
    jobs = [(split, i, condition, full) for i in indices]
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            parts = pool.map(_work, jobs, chunksize=1)
    else:
        parts = [_work(j) for j in jobs]
    inc = pd.DataFrame([r for p in parts for r in p[0]])
    st = pd.DataFrame([r for p in parts for r in p[1]])
    al = pd.DataFrame([r for p in parts for r in p[2]])
    return inc, st, al


def tune(world: World, fitted: Fitted, out_dir: Path, workers: int = 1, only: tuple[str, ...] = ()) -> dict[str, Config]:
    """Greedy staged search per arm on dev-validation streams (k = 4, B = 8). One training seed."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sel_path = out_dir / "selected.json"
    selected: dict[str, Config] = json.loads(sel_path.read_text()) if sel_path.exists() else {}
    log_path = out_dir / "tuning.csv"
    log = pd.read_csv(log_path).to_dict("records") if log_path.exists() else []
    names = list(arms_mod.registry())
    for name in names:
        if name in selected or (only and name not in only):
            continue
        chain = None
        if "A5h_graph" in selected:
            chain = {k: selected["A5h_graph"][k] for k in ("art_min", "cos_min", "word_min")}
        arm: Arm = arms_mod.registry(chain)[name]
        best: Config = dict(arm.base)
        best_score = (-1.0, -1.0)
        stages = arm.stages or [[{}]]
        for si, stage in enumerate(stages):
            configs = [{**best, **c} for c in stage]
            entries: list[Entry] = [(f"{name}#{i}", 0, arm.build(c, fitted, 0)) for i, c in enumerate(configs)]
            t0 = time.time()
            inc, _, _ = run_many(world, "dev_val", range(N_VAL_STREAMS), "k4", entries, (8, 16), False, workers)
            rec = inc.groupby("arm")[["caught_b8", "caught_b16"]].mean()
            for i, c in enumerate(configs):
                r8, r16 = (float(x) for x in rec.loc[f"{name}#{i}"])
                log.append({"arm": name, "stage": si, "config": json.dumps(c, sort_keys=True), "recall_b8": r8, "recall_b16": r16})
                if (r8, r16) > best_score:
                    best, best_score = c, (r8, r16)
            print(f"tune {name} stage {si}: {len(configs)} configs, best {best_score[0]:.3f} {best} ({time.time() - t0:.0f}s)", flush=True)
        selected[name] = best
        sel_path.write_text(json.dumps(selected, indent=1, sort_keys=True))
        pd.DataFrame(log).to_csv(log_path, index=False)
    return selected


def final_entries(selected: dict[str, Config], fitted: Fitted, seeds: tuple[int, ...] = SEEDS, extra: bool = True) -> list[Entry]:
    """Monitors for the frozen configurations, with training seeds for stochastic arms."""
    chain = {k: selected["A5h_graph"][k] for k in ("art_min", "cos_min", "word_min")}
    reg = arms_mod.registry(chain)
    entries: list[Entry] = []
    for name, cfg in selected.items():
        arm = reg[name]
        deterministic = name in ("LEA", "LEA_noart", "LEA_components") and cfg.get("linker") == "lr"
        use = seeds if (arm.stochastic and not deterministic) else (0,)
        entries += [(name, s, arm.build(cfg, fitted, s)) for s in use]
        if extra and name == "LEA":
            other = {**cfg, "demote": not cfg["demote"]}
            entries += [("LEA_other_option", s, arm.build(other, fitted, s)) for s in use]
    return entries


def evaluate(
    world: World, entries: list[Entry], split: str, indices: range, conditions: tuple[str, ...], out_dir: Path, workers: int = 1
) -> None:
    """Write per-incident, per-stream and per-alert tables for each condition (resumable)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for cond in conditions:
        path = out_dir / f"incidents_{cond}.csv.gz"
        if path.exists():
            continue
        t0 = time.time()
        inc, st, al = run_many(world, split, indices, cond, entries, BUDGETS, True, workers)
        st.to_csv(out_dir / f"streams_{cond}.csv.gz", index=False)
        al.to_csv(out_dir / f"alerts_{cond}.csv.gz", index=False)
        inc.to_csv(path, index=False)
        print(f"evaluated {split} {cond}: {len(inc)} incident rows ({time.time() - t0:.0f}s)", flush=True)
