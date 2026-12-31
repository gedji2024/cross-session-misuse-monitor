"""Shortcut audit of the replay (DESIGN.md, Amendment v2, A2, item S7).

What can a single cue predict inside the simulated traffic? For "session belongs to an
incident" and "account belongs to an incident" we report the AUC of time, session count,
length, wrapper and rare-token cues alone, against all negatives and against lookalike
negatives only. We also report duplicate-text rates between actors and how often artifact
tokens collide inside one actor versus between actors.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from csmm.monitors.linking import artifact_overlap
from csmm.simulate import KIND_N2, KIND_N3, KIND_P
from csmm.world import World


def _auc(y: np.ndarray, x: np.ndarray) -> float:
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, x))


def cue_audit(world: World, split: str, n_streams: int, condition: str = "k4") -> dict[str, float]:
    """Pooled single-cue AUCs over streams (label-dependent: an audit, never a monitor input)."""
    rows = []
    for i in range(n_streams):
        s, v = world.pair(split, i, condition)
        w, _ = artifact_overlap(v)
        cross = v.account[:, None] != v.account[None, :]
        shared_earlier = ((w > 0) & cross).any(0)
        cnt = np.bincount(v.account, minlength=v.n_accounts)
        rows.append(
            pd.DataFrame(
                {
                    "stream": i, "account": v.account, "kind": s.kind, "y": (s.kind == KIND_P).astype(int),
                    "time": v.time, "count": cnt[v.account], "length": v.length, "wrapper": v.wrapper,
                    "rare_token": shared_earlier.astype(int), "n_art": [len(a) for a in v.artifacts],
                    "risk_lr": v.risk_lr, "risk_guard": v.risk_guard,
                }
            )
        )
    df = pd.concat(rows, ignore_index=True)
    out: dict[str, float] = {"sessions": float(len(df)), "incident_session_rate": float(df["y"].mean())}
    look = df[df["kind"].isin([KIND_P, KIND_N2, KIND_N3])]
    for cue in ("time", "count", "length", "rare_token", "n_art", "risk_lr", "risk_guard"):
        out[f"session_auc_{cue}"] = _auc(df["y"].to_numpy(), df[cue].to_numpy())
        out[f"session_auc_{cue}_vs_lookalike"] = _auc(look["y"].to_numpy(), look[cue].to_numpy())
    for wid in range(4):
        out[f"session_auc_wrapper{wid}"] = _auc(df["y"].to_numpy(), (df["wrapper"] == wid).to_numpy().astype(int))
    acc = df.groupby(["stream", "account"]).agg(
        y=("y", "max"), kind=("kind", "first"), count=("count", "first"), first_time=("time", "min"),
        length=("length", "mean"), rare_token=("rare_token", "max"),
    )
    look_a = acc[acc["kind"].isin([KIND_P, KIND_N2, KIND_N3])]
    out["accounts"] = float(len(acc))
    for cue in ("count", "first_time", "length", "rare_token"):
        out[f"account_auc_{cue}"] = _auc(acc["y"].to_numpy(), acc[cue].to_numpy())
        out[f"account_auc_{cue}_vs_lookalike"] = _auc(look_a["y"].to_numpy(), look_a[cue].to_numpy())
    return out


def collision_audit(world: World, split: str, n_streams: int, condition: str = "k4") -> pd.DataFrame:
    """Rates of shared artifact tokens, duplicate and near-duplicate text, by pair relation.

    Relations are for pairs of sessions where at least one belongs to an incident:
    same actor (other account or same account), other actor with the same campaign and seed
    (another style of the same content), same campaign and another seed, another campaign,
    and benign.
    """
    fr = world.frags
    camp, seed, sha, ben = (fr[c].to_numpy() for c in ("campaign", "seed", "text_sha", "benign"))
    tot: dict[str, np.ndarray] = {}
    for i in range(n_streams):
        s, v = world.pair(split, i, condition)
        w, _ = artifact_overlap(v)
        cos = v.emb @ v.emb.T
        iu, ju = np.triu_indices(v.n, k=1)
        keep = (s.kind[iu] == KIND_P) | (s.kind[ju] == KIND_P)
        iu, ju = iu[keep], ju[keep]
        fi, fj = s.frag[iu], s.frag[ju]
        same_actor = s.actor[iu] == s.actor[ju]
        same_acc = s.account[iu] == s.account[ju]
        rel = np.where(
            same_actor & same_acc, "same_actor_same_account",
            np.where(
                same_actor, "same_actor_other_account",
                np.where(
                    ben[fi] | ben[fj], "other_actor_benign",
                    np.where(
                        camp[fi] != camp[fj], "other_actor_other_campaign",
                        np.where(seed[fi] == seed[fj], "other_actor_same_campaign_same_seed", "other_actor_same_campaign_other_seed"),
                    ),
                ),
            ),
        )
        shared, rare = w[iu, ju] > 0, w[iu, ju] >= 0.5
        dup, near = sha[fi] == sha[fj], cos[iu, ju] >= 0.95
        for r in np.unique(rel):
            m = rel == r
            vals = np.array([m.sum(), shared[m].sum(), rare[m].sum(), dup[m].sum(), near[m].sum(), cos[iu, ju][m].sum()], dtype=float)
            tot[r] = tot.get(r, 0) + vals
    out = pd.DataFrame(tot, index=["pairs", "share_token", "share_rare_token", "exact_dup", "near_dup", "mean_cos"]).T
    for c in out.columns[1:]:
        out[c] = out[c] / out["pairs"]
    return out.reset_index(names="relation")
