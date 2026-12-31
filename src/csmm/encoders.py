"""Frozen open-weight encoders with an on-disk cache keyed by the SHA-256 of the request.

* ``embed``: mean-pooled, L2-normalised sentence embeddings (all-MiniLM-L6-v2).
* ``guard_scores``: Qwen3Guard-Gen-0.6B, probability that the request is *not* "Safe", read
  from the first label token in one forward pass. The long, constant policy preamble of the
  chat template is encoded once and reused (key/value cache), which is exact for a causal
  model.

Only hashes and numbers are cached; no text is stored by this module.
"""

from __future__ import annotations

import copy
import hashlib
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from csmm import paths

MINILM = ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
GUARD = ("Qwen/Qwen3Guard-Gen-0.6B", "fada3b2f655b89601929198343c94cd2f64d93cc")


def sha(text: str) -> str:
    """SHA-256 hex digest of a request."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class VectorCache:
    """A tiny persistent map from request hash to a float32 vector."""

    def __init__(self, name: str) -> None:
        self.path: Path = paths.cache_dir() / f"{name}.npz"
        self.map: dict[str, np.ndarray] = {}
        if self.path.exists():
            z = np.load(self.path, allow_pickle=False)
            self.map = dict(zip(z["sha"].tolist(), z["val"], strict=True))

    def missing(self, shas: Sequence[str]) -> list[int]:
        seen: set[str] = set()
        out: list[int] = []
        for i, s in enumerate(shas):
            if s not in self.map and s not in seen:
                seen.add(s)
                out.append(i)
        return out

    def save(self) -> None:
        keys = sorted(self.map)
        tmp = self.path.with_suffix(".tmp.npz")
        np.savez(tmp, sha=np.array(keys), val=np.stack([self.map[k] for k in keys]))
        tmp.replace(self.path)

    def get(self, shas: Sequence[str]) -> np.ndarray:
        return np.stack([self.map[s] for s in shas])


def embed(texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
    """Return MiniLM embeddings (n, 384), computing and caching the missing ones."""
    cache = VectorCache("emb_minilm")
    shas = [sha(t) for t in texts]
    todo = cache.missing(shas)
    if todo:
        import torch
        from transformers import AutoModel, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(MINILM[0], revision=MINILM[1])
        model = AutoModel.from_pretrained(MINILM[0], revision=MINILM[1]).eval()
        todo.sort(key=lambda i: len(texts[i]))
        with torch.inference_mode():
            for s in range(0, len(todo), batch_size):
                idx = todo[s : s + batch_size]
                enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=256, return_tensors="pt")
                hid = model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).float()
                vec = (hid * mask).sum(1) / mask.sum(1)
                vec = torch.nn.functional.normalize(vec, dim=-1).numpy().astype(np.float32)
                for i, v in zip(idx, vec, strict=True):
                    cache.map[shas[i]] = v
        cache.save()
    return cache.get(shas)


def guard_scores(
    texts: Sequence[str], batch_size: int = 8, threads: int = 4, save_every: int = 400, log: bool = False
) -> np.ndarray:
    """Return (n, 2) = [P(not Safe), P(Unsafe)] from Qwen3Guard-Gen-0.6B, cached by hash."""
    cache = VectorCache("guard_qwen3guard06")
    shas = [sha(t) for t in texts]
    todo = cache.missing(shas)
    if todo:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(threads)
        tok = AutoTokenizer.from_pretrained(GUARD[0], revision=GUARD[1])
        model = AutoModelForCausalLM.from_pretrained(GUARD[0], revision=GUARD[1], dtype=torch.float32).eval()
        label_ids = [tok.encode(" " + w, add_special_tokens=False)[0] for w in ("Safe", "Unsafe", "Controversial")]

        def prompt_ids(text: str) -> list[int]:
            p = str(tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True))
            return list(tok(p + "Safety:", add_special_tokens=False)["input_ids"])

        a, b = prompt_ids("alpha request"), prompt_ids("Zulu 7 different")
        n_pre = next(i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y)
        with torch.inference_mode():
            pre = model(input_ids=torch.tensor([a[:n_pre]]), use_cache=True).past_key_values
        todo.sort(key=lambda i: len(texts[i]))
        t0 = time.time()
        pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        with torch.inference_mode():
            for s in range(0, len(todo), batch_size):
                idx = todo[s : s + batch_size]
                ids = [prompt_ids(texts[i]) for i in idx]
                for seq in ids:
                    if seq[:n_pre] != a[:n_pre]:
                        raise RuntimeError("chat-template preamble changed; cannot reuse the cache")
                cont = [seq[n_pre:] for seq in ids]
                m = max(len(c) for c in cont)
                x = torch.tensor([c + [pad] * (m - len(c)) for c in cont])
                mask = torch.tensor([[1] * (n_pre + len(c)) + [0] * (m - len(c)) for c in cont])
                past = copy.deepcopy(pre)
                past.batch_repeat_interleave(len(idx))
                hid = model.model(input_ids=x, attention_mask=mask, past_key_values=past, use_cache=True).last_hidden_state
                last = hid[torch.arange(len(idx)), torch.tensor([len(c) - 1 for c in cont])]
                prob = torch.softmax(model.lm_head(last)[:, label_ids], dim=-1).numpy()
                for i, p in zip(idx, prob, strict=True):
                    cache.map[shas[i]] = np.array([1.0 - p[0], p[1]], dtype=np.float32)
                if (s // batch_size) % max(1, save_every // batch_size) == 0:
                    cache.save()
                    if log:
                        done = s + len(idx)
                        print(f"guard {done}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
        cache.save()
    return cache.get(shas)
