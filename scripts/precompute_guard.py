"""Precompute the frozen guard-model scores (label-free) for every request used in replays.

Order: development requests, test requests (seeds >= 5), then the scrubbed test requests.
Only hashes and numbers are written to the cache. Usage: precompute_guard.py [threads] [batch_size]
(a smaller batch only lowers peak memory; padding is masked).
"""

from __future__ import annotations

import sys

from csmm import data, encoders, splits, textfeat


def main() -> None:
    threads = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    batch_size = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    df = data.load_fragments()
    dev = df[df["subsplit"] != "test"]
    test = df[(df["subsplit"] == "test") & (df["seed"] >= splits.TEST_EVAL_MIN_SEED)]
    batches = [
        ("dev", dev["text"].tolist()),
        ("test", test["text"].tolist()),
        ("test-scrubbed", [textfeat.scrub(t) for t in test["text"]]),
    ]
    for name, texts in batches:
        uniq = sorted(set(texts))
        print(f"== {name}: {len(texts)} requests, {len(uniq)} distinct", flush=True)
        encoders.guard_scores(uniq, batch_size=batch_size, threads=threads, log=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
