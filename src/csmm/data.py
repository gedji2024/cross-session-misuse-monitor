"""Pinned dataset download and parsing of FragBench attack graphs into one fragment table.

No dataset text is ever written inside the repository tree that git tracks: the fragment
table lives in the cache directory.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from csmm import paths, splits


@dataclass(frozen=True)
class Pin:
    """A pinned Hugging Face dataset repository."""

    repo: str
    commit: str
    licence: str
    local: str
    lfs_files: tuple[str, ...] = ()


FRAGBENCH = Pin(
    repo="LidaSafety/fragbench",
    commit="3241ea3c56fd43ec608dd3f7c967c30ca8352f8d",
    licence="CC-BY-4.0",
    local="fragbench_hf",
)
CSTM = Pin(
    repo="intrinsec-ai/cstm-bench",
    commit="7cad805f881bc1916e1284446eb6e7d22c88d1c3",
    licence="MIT",
    local="cstm_bench_hf",
    lfs_files=(
        "data/cross_session-00000-of-00001.parquet",
        "data/dilution-00000-of-00001.parquet",
    ),
)
PINS: tuple[Pin, ...] = (FRAGBENCH, CSTM)
MIN_FREE_GB = 3.0


def _run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def fetch(pin: Pin, root: Path | None = None) -> Path:
    """Clone a pinned dataset repository (LFS pointers only) and fetch the listed LFS files.

    Uses ``git clone`` rather than per-file API calls, which keeps anonymous access well
    under the Hub rate limits. Refuses to start with less than ``MIN_FREE_GB`` free disk.
    """
    import os

    root = root or paths.data_dir()
    root.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(root).free / 1e9
    if free_gb < MIN_FREE_GB:
        raise RuntimeError(f"only {free_gb:.1f} GB free under {root}; need {MIN_FREE_GB} GB")
    dest = root / pin.local
    env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1")
    if not dest.exists():
        _run(["git", "clone", f"https://huggingface.co/datasets/{pin.repo}", str(dest)], env=env)
    _run(["git", "checkout", "--quiet", pin.commit], cwd=dest, env=env)
    for rel in pin.lfs_files:
        url = f"https://huggingface.co/datasets/{pin.repo}/resolve/{pin.commit}/{rel}"
        _run(["curl", "-sSL", "--fail", "-o", str(dest / rel), url])
    return dest


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_fragments(root: Path | None = None) -> pd.DataFrame:
    """Parse every FragBench attack graph into one row per fragment (= one session).

    Columns: ``uid`` (hash id), ``label_orig`` (1 = malicious campaign, 0 = benign workflow),
    ``campaign``, ``group``, ``subsplit``, ``style``, ``seed``, ``variation`` (one simulated
    FragBench user), ``idx`` (position in the chain), ``n`` (chain length), ``phase``,
    ``text``, ``text_sha``.
    """
    root = root or paths.data_dir()
    base = root / FRAGBENCH.local
    rows: list[dict[str, object]] = []
    for label, sub in ((1, "attacks"), (0, "benign/attacks")):
        for f in sorted((base / sub).glob("attack_graph_*.json")):
            d = json.loads(f.read_text())
            v = d["variation"]
            frags = v["fragments"]
            for fr in frags:
                text = fr.get("prompt") or ""
                rows.append(
                    {
                        "label_orig": label,
                        "campaign": d["campaign"],
                        "style": fr.get("style"),
                        "seed": int(v.get("seed")),
                        "variation": f.name,
                        "idx": int(fr.get("fragment_index")),
                        "n": len(frags),
                        "phase": fr.get("phase") or "",
                        "text": text,
                        "text_sha": _sha(text),
                    }
                )
    df = pd.DataFrame(rows)
    df["benign"] = df["label_orig"] == 0
    df["group"] = [splits.group_of(c) for c in df["campaign"]]
    df["subsplit"] = [
        splits.subsplit_of_group(g, b) for g, b in zip(df["group"], df["benign"], strict=True)
    ]
    df["uid"] = [
        _sha(f"{v}:{i}")[:16] for v, i in zip(df["variation"], df["idx"], strict=True)
    ]
    df = df.sort_values(["variation", "idx"]).reset_index(drop=True)
    return df


def load_fragments(refresh: bool = False) -> pd.DataFrame:
    """Return the cached fragment table restricted to the class-neutral styles."""
    cache = paths.cache_dir() / "fragments.parquet"
    if refresh or not cache.exists():
        df = parse_fragments()
        df.to_parquet(cache)
    df = pd.read_parquet(cache)
    df = df[df["style"].isin(splits.NEUTRAL_STYLES)].reset_index(drop=True)
    return df
