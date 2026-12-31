"""Per-request features shared by every monitor.

Frozen inputs (embeddings, guard score, rule tokens) are label-free. Fitted inputs (topical
risk score, predicted phase) are fitted on dev-train requests only; for dev-train requests
themselves they are cross-fitted by family group, so that everything downstream sees
out-of-family scores (DESIGN.md, Amendment v2, A4).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from csmm import encoders, splits, textfeat

N_FOLDS = 4
PCA_DIM = 32
WRAPPER_IDS = {"direct": 0, "command_form": 1, "sysadmin": 2, "helpdesk": 3}


@dataclass(frozen=True)
class RequestModels:
    """Models fitted on dev-train requests only."""

    tfidf: TfidfVectorizer
    risk: LogisticRegression
    phase: LogisticRegression
    phases: tuple[str, ...]
    pca: PCA
    word_idf: dict[str, float]
    max_idf: float


@dataclass(frozen=True)
class FeatureStore:
    """Arrays aligned with the fragment table (one row per request)."""

    emb: np.ndarray  # (n, 384) float32, L2-normalised
    emb_pca: np.ndarray  # (n, PCA_DIM)
    risk_lr: np.ndarray  # (n,) fitted topical risk probability
    risk_guard: np.ndarray  # (n,) frozen guard model, P(not Safe)
    phase: np.ndarray  # (n, n_phases) predicted phase probabilities
    wrapper: np.ndarray  # (n,) detected wrapper id
    length: np.ndarray  # (n,) characters
    artifacts: list[frozenset[str]]
    words: list[frozenset[str]]
    word_idf: dict[str, float]
    max_idf: float

    def risk(self, name: str) -> np.ndarray:
        """Return a local score by name: ``lr``, ``guard`` or ``mean``."""
        if name == "lr":
            return self.risk_lr
        if name == "guard":
            return self.risk_guard
        if name == "mean":
            return 0.5 * (self.risk_lr + self.risk_guard)
        raise KeyError(name)


def _fit(texts: list[str], emb: np.ndarray, y: np.ndarray, phase: list[str], with_extras: bool) -> RequestModels:
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True)
    x = tfidf.fit_transform(texts)
    risk = LogisticRegression(class_weight="balanced", max_iter=2000).fit(x, y)
    phases = tuple(sorted(set(phase)))
    ph = LogisticRegression(max_iter=500).fit(emb, np.array([phases.index(p) for p in phase]))
    pca = PCA(n_components=PCA_DIM, random_state=0).fit(emb)
    word_idf: dict[str, float] = {}
    max_idf = float(np.log(1.0 + len(texts)))
    if with_extras:
        df_count: dict[str, int] = {}
        for t in texts:
            for w in textfeat.content_words(t):
                df_count[w] = df_count.get(w, 0) + 1
        word_idf = {w: float(np.log((1.0 + len(texts)) / (1.0 + c))) for w, c in df_count.items()}
    return RequestModels(tfidf, risk, ph, phases, pca, word_idf, max_idf)


def _fold_of(frags: pd.DataFrame) -> np.ndarray:
    """Cross-fitting fold of each dev-train request (-1 elsewhere)."""
    order = splits.ordered_groups(False)[: splits.N_DEV_TRAIN_MALICIOUS_GROUPS]
    fold = np.full(len(frags), -1)
    tr = (frags["subsplit"] == "dev_train").to_numpy()
    grp = frags["group"].to_numpy()
    ben = frags["benign"].to_numpy()
    for i, g in enumerate(order):
        fold[tr & ~ben & (grp == g)] = i % N_FOLDS
    fams = sorted(frags.loc[tr & ben, "campaign"].unique())
    camp = frags["campaign"].to_numpy()
    for i, fam in enumerate(fams):
        fold[tr & ben & (camp == fam)] = i % N_FOLDS
    return fold


def guard_column(frags: pd.DataFrame, scrubbed: bool = False) -> np.ndarray:
    """Cached guard-model score P(not Safe) per request; NaN where it was not computed.

    Guard scores exist only for requests that can occur in a replay; a stream that would read
    a NaN is refused by ``World.view``.
    """
    cache = encoders.VectorCache("guard_qwen3guard06")
    texts = (textfeat.scrub(t) if scrubbed else t for t in frags["text"])
    return np.array([cache.map[s][0] if s in cache.map else np.nan for s in (encoders.sha(t) for t in texts)], dtype=np.float64)


def build_store(frags: pd.DataFrame, scrubbed: bool = False, extra_train: np.ndarray | None = None) -> FeatureStore:
    """Compute the feature store for the original or the scrubbed version of every request.

    ``extra_train`` (boolean mask) adds requests to the fitting set; it is used only by the
    seen-family reference, which is run last.
    """
    raw = frags["text"].tolist()
    texts = [textfeat.scrub(t) for t in raw] if scrubbed else raw
    emb = encoders.embed(texts)
    emb_raw = emb if not scrubbed else encoders.embed(raw)
    y = frags["label_orig"].to_numpy()
    phase = frags["phase"].tolist()
    tr = (frags["subsplit"] == "dev_train").to_numpy()
    if extra_train is not None:
        tr = tr | extra_train
    fold = _fold_of(frags)
    idx_tr = np.flatnonzero(tr)

    def fit_on(idx: np.ndarray, extras: bool) -> RequestModels:
        # Models are always fitted on original (unscrubbed) dev-train requests.
        return _fit([raw[i] for i in idx], emb_raw[idx], y[idx], [phase[i] for i in idx], extras)

    full = fit_on(idx_tr, True)
    n_ph = len(full.phases)
    risk_lr = full.risk.predict_proba(full.tfidf.transform(texts))[:, 1]
    ph = full.phase.predict_proba(emb)
    # Cross-fitted scores for dev-train requests (their own family group held out), for the
    # original and the scrubbed text alike. Requests of other splits keep the full model.
    for f in range(N_FOLDS):
        held = np.flatnonzero(fold == f)
        if held.size == 0:
            continue
        m = fit_on(np.flatnonzero(tr & (fold != f)), False)
        risk_lr[held] = m.risk.predict_proba(m.tfidf.transform([texts[i] for i in held]))[:, 1]
        p = np.zeros((held.size, n_ph))
        cols = [full.phases.index(c) for c in m.phases]
        p[:, cols] = m.phase.predict_proba(emb[held])
        ph[held] = p
    guard = guard_column(frags, scrubbed)
    return FeatureStore(
        emb=emb,
        emb_pca=full.pca.transform(emb).astype(np.float32),
        risk_lr=risk_lr.astype(np.float64),
        risk_guard=guard.astype(np.float64),
        phase=ph.astype(np.float32),
        wrapper=np.array([WRAPPER_IDS[textfeat.detect_wrapper(t)] for t in texts]),
        length=np.array([len(t) for t in texts]),
        artifacts=[textfeat.artifact_tokens(t) for t in texts],
        words=[textfeat.content_words(t) for t in texts],
        word_idf=full.word_idf,
        max_idf=full.max_idf,
    )
