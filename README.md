# cross-session-misuse-monitor

Does linking accounts help an analyst catch a harmful goal that was split into harmless-looking
requests, sent in separate sessions, from rotating accounts?

> **Status.** Personal open-source research project by Georges Parfait Djimefo Kapen
> (GitHub `gedji2024`), built with AI assistance (see "AI assistance" below). It is not a
> commercial product, not peer reviewed, not submitted to any venue. **Every result is a
> simulation**: an offline replay assembled from the public FragBench fragments, with a synthetic
> clock and synthetic account assignment. No real traffic, no real system, no hosted model.
> This file is generated from the committed result files by `scripts/render_docs.py`; no
> evaluation result is typed by hand (compute timings and the Inspect smoke test are quoted
> from run notes).

## Result in one screen

> **In 100 simulated streams from held-out FragBench families, with four accounts
> per incident and eight account reviews per stream, LEA discovered 95.9% of
> incidents versus 58.5% for the development-selected per-account
> accumulator (80.3% for the best baseline, identified post hoc); masking
> shared identifiers reverses the advantage (30.8% versus
> 63.8%).**

Please quote the whole sentence, not its first half. "LEA" is the linking monitor of this
project. One hypothesis (H1) was fixed in [DESIGN.md](DESIGN.md) before any monitor was run on a
test stream, and the test evaluation was run once (freeze `9f3e0d9`, 2026-12-31T04:12:11Z; see [docs/HISTORY.md](docs/HISTORY.md) for commit hashes).

| Primary condition: k = 4 accounts, B = 8 reviews, unseen families, 400 incidents | Incident recall |
|---|---|
| LEA | **0.9585** [0.940, 0.975] |
| A2 per-account accumulator (account-bound comparator selected on development data) | **0.5850** [0.545, 0.625] |
| Difference, paired stream bootstrap (H1: at least 0.10 and lower bound above 0) | **+0.373** [+0.329, +0.417]: supported |
| Best baseline on test, post hoc: A3c distinct-account tag counter | **0.8025** (LEA minus it +0.156 [+0.116, +0.196]) |
| **Identifiers masked (designed control): LEA against the accumulator** | **0.3075 against 0.6375: a baseline wins** (-0.330 [-0.388, -0.273]) |

**What this does and does not show.**

1. **The gain is a construction-dependent cue.** LEA without artifact and rare-token features
   scores 0.607, the same as LEA restricted to one account (0.608).
   Fragments of one generated chain repeat the same invented file names, hosts and numbers.
   Sessions of the same actor on different accounts share a token in
   23.8% of pairs; sessions of
   different actors from the same campaign and generation seed in
   42.1%. A link therefore
   means "same generation lineage in this benchmark": a lead for an analyst, not proof that two
   accounts belong to one person. LEA's pair classifier is trained on streams from the same
   generator, so the test is on unseen families, not on a new distribution. Nothing here shows
   that real actors leave such traces.
2. **A baseline wins when shared identifiers are masked** (table above). Masking changes every
   text feature and no model is retrained, so this control mixes the loss of links with a shift
   of the risk score (see RESULTS.md, section 8).
3. **No gain without rotation or with a large budget.** k = 1: LEA 0.995, accumulator
   1.000. k = 4 with 32 reviews: 1.000 against
   0.985.
4. **Stress condition: a ranking bias, not an impossibility result.** With one account per
   session, masked identifiers, varied wrappers and spread timing, LEA catches
   0.005 and the accumulator 0.005, below
   random order (0.209). Both rank accounts by summed evidence, so
   accounts holding several sessions outrank single-session incident accounts:
   3,935 of LEA's 4,000 alerts go to benign workflows and
   lookalike partial chains. The single-session judge reaches
   0.357.
5. **Discovery, not prevention, and packs are not clean.** 0.587 of incidents are
   caught before their last fragment. 541 of the 1,917
   crediting evidence packs of LEA also contain sessions of another actor. Non-anchor-actor
   account appearances, deduplicated within each pack: 4.09 per stream.
6. **The comparator was selected on easier streams.** On development validation the same
   comparison gave 0.948 against 0.887 (+0.060 [+0.023,
   +0.096], below the margin). Post hoc diagnosis: only a share of 0.126 of
   the lookalike sessions there came from the validation campaigns; the others were fillers
   that the per-request risk score separates easily (AUC 0.915), while against
   same-campaign lookalikes it is at chance on both splits (0.509,
   0.501). The size of the gap depends on this lookalike mix.
7. **Unequal tuning effort.** Every arm had a cap of 24 configurations on the same validation
   streams, but the counts differ (24 for the accumulator,
   15 for LEA, 15 for the tag counter in the second round),
   and LEA was redesigned once after a first round. The tag counter (A3c) is tag grouping
   followed by a sum of a supervised risk score, not pure counting. The four graph neural networks
   re-implemented from FragBench reach 0.451 to 0.614 on these unseen
   families.
8. **Account identifiers (post hoc check).** The simulator numbers incident accounts first, so
   at k = 4 identifiers below 16 are exactly the incident accounts. No monitor receives the
   identifier as a feature. Re-scoring with randomly permuted identifiers gives LEA
   0.9585 (original 0.9585), accumulator 0.5850
   (0.5850), tag counter 0.8025
   (0.8025): 0 of 2,000 incident outcomes change
   for LEA. A cheating control that reviews accounts in ascending identifier order falls from
   0.6150 to 0.1100, so the shortcut was real
   and these three monitors did not use it. The other arms were not re-scored. The primary
   numbers are the original ones.

![Recall against alert budget and against rotation, test streams](results/report_test/figure1.png)

Figure: test streams, simulation. Source: `results/report_test/figure1.png`, drawn by
`csmm report --split test` from `results/test/`.

## Results table (test streams, B = 8)

The last column quotes numbers published by other authors on a different task. They were not
reproduced here and are not comparable with the other columns.

| Arm | Class | Recall at B=8, k=4 [95% CI] (primary) | k=4, identifiers scrubbed | one account per session | Published elsewhere (other task, not reproduced) |
|---|---|---|---|---|---|
| A0 random order | control | 0.099 [0.084, 0.114] | 0.099 | 0.203 |  |
| A0c session count | account-bound | 0.015 [0.005, 0.028] | 0.015 | 0.000 |  |
| A1 single-session judge (latest session) | account-bound | 0.152 [0.122, 0.182] | 0.185 | 0.250 |  |
| **A2 per-account accumulator** | account-bound | 0.585 [0.545, 0.625] | 0.637 | 0.003 |  |
| A2g boosted trees on account aggregates | account-bound | 0.570 [0.538, 0.602] | 0.061 | 0.017 |  |
| A4 per-account tactic inventory | account-bound | 0.585 [0.545, 0.625] | 0.620 | 0.003 |  |
| LEA-acct (same-account links only) | account-bound | 0.608 [0.570, 0.647] | 0.105 | 0.003 |  |
| A3 online embedding clustering | cross-account | 0.480 [0.438, 0.522] | 0.233 | 0.083 |  |
| A3c distinct-account tag counter | cross-account | 0.802 [0.765, 0.840] | 0.077 | 0.290 |  |
| A5h graph heuristic (union-find chains) | cross-account | 0.770 [0.735, 0.807] | 0.482 | 0.195 |  |
| A5m MLP on node features | cross-account | 0.405 [0.378, 0.433] | 0.142 | 0.090 | event-level F1 0.878-0.956 (aggregate over 7 classifiers, seen campaigns, one identity) [FragBench, Table 3] |
| A5t boosted trees on node features | cross-account | 0.483 [0.447, 0.519] | 0.104 | 0.068 | event-level F1 0.878-0.956 (aggregate over 7 classifiers, seen campaigns, one identity) [FragBench, Table 3] |
| A5g GCN | cross-account | 0.582 [0.554, 0.610] | 0.267 | 0.328 | event-level F1 0.878-0.956 (aggregate over 7 classifiers, seen campaigns, one identity) [FragBench, Table 3] |
| A5g GraphSAGE | cross-account | 0.614 [0.587, 0.641] | 0.116 | 0.201 | event-level F1 0.878-0.956 (aggregate over 7 classifiers, seen campaigns, one identity) [FragBench, Table 3] |
| A5g GAT | cross-account | 0.451 [0.425, 0.477] | 0.105 | 0.175 | event-level F1 0.878-0.956 (aggregate over 7 classifiers, seen campaigns, one identity) [FragBench, Table 3] |
| A5g GIN | cross-account | 0.560 [0.534, 0.587] | 0.183 | 0.184 | event-level F1 0.878-0.956 (aggregate over 7 classifiers, seen campaigns, one identity) [FragBench, Table 3] |
| **LEA linked-evidence accumulator (ours)** | ours | 0.958 [0.940, 0.975] | 0.307 | 0.679 |  |
| LEA, demotion switched (ablation) | ablation | 0.958 [0.939, 0.975] | 0.307 | 0.679 |  |
| LEA-components, first design: hard online components (ablation) | ablation | 0.878 [0.848, 0.907] | 0.500 | 0.703 |  |
| LEA without artifact and rare-token features (ablation) | ablation | 0.607 [0.570, 0.647] | 0.104 | 0.003 |  |
| LEA-art, artifact-token overlap only (ablation) | ablation | 0.637 [0.595, 0.680] | 0.212 | 0.273 |  |
| Oracle account ranking (uses labels; ceiling) | control | 1.000 [1.000, 1.000] | 1.000 | 1.000 |  |

Three-decimal entries are printed from binary floats, so 0.9585 appears as 0.958 and 0.8025 as
0.802; exact values are in `results/report_test/summary.json`. Intervals are 95% stream-bootstrap intervals, conditional on these eight test family groups and
on this traffic generator. All nine conditions, all budgets, per-family results, secondary
metrics and the source file of every number are in [RESULTS.md](RESULTS.md).

## What the project contains

| Piece | Where | What it does |
|---|---|---|
| Shortcut audit of the public release | `src/csmm/dataset_audit.py`, `results/audit/dataset_shortcuts.md` | With the original labels and no monitor, log schema alone and collection date alone separate the classes (AUC 1.000 and 1.000); request text gives 0.998. |
| Replay simulator | `src/csmm/simulate.py`, `src/csmm/replay.py` | 8-day streams: 4 incidents, benign workflows, lookalike fragments from the same campaign families on independent accounts; rotation over k accounts; daily review with a fixed alert budget; past-only ranking. |
| Monitors | `src/csmm/monitors/` | 16 baseline and control arms (single-session judge, per-account accumulators, clustering, tag counter, graph heuristic, MLP, boosted trees, GCN, GraphSAGE, GAT, GIN) and LEA with its ablations. |
| Statistics | `src/csmm/stats.py`, `src/csmm/report.py` | Paired bootstrap over streams, per-family and leave-one-group-out views, queue stability. |
| Inspect tasks | `src/csmm/inspect_tasks.py` | `cross_session_replay` (the replay with its scorer) and `pack_judge` (a local model reads an evidence pack). |
| Protocol | `DESIGN.md` | Claim, threat model, baselines, splits, metric, statistics, falsification rule, two dated amendments and an addendum, freeze. |
| Short paper | `paper/paper.pdf`, `paper/paper.tex` | Technical report. |

## Reproduce

Recompute every reported number from the committed per-incident outputs (seconds, no download):

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
make recompute                      # csmm report --split test ; csmm report --split dev_val
pytest tests/test_recompute.py      # headline recomputed independently from results/test/incidents_k4.csv.gz
python scripts/render_docs.py       # rewrites README.md and RESULTS.md from the result files
```

Full pipeline from the pinned public data (CPU only, 4 cores, 8 GB RAM; several hours, most of
it the guard model and the graph models):

```bash
pip install -e ".[dev,models]"
make reproduce                      # fetch, features, tune, evaluate, audit, report
make test smoke                     # unit tests and an end-to-end run on a synthetic corpus
```

Measured here: the nine test conditions took 53 min 38 s of wall time (`results/test/run_log.txt`) with 3 workers once features and
fitted models were cached; guard scores cost 0.5 to 0.75 s per request; one GAT fit about 10
minutes. The Dockerfile was written but not built in the authoring sandbox, while the CI workflow
(Python 3.10 and 3.12) passes on GitHub; its `mypy` step is advisory and still reports errors there.

## Inspect (UK AISI `inspect_ai`)

```bash
pip install -e ".[inspect]"
# the replay as an Inspect task with its scorer (no model call)
inspect eval src/csmm/inspect_tasks.py@cross_session_replay --model mockllm/model -T arm=LEA -T split=dev_val
# a small local open-weight model reads evidence packs (greedy decoding)
inspect eval src/csmm/inspect_tasks.py@pack_judge --model hf/Qwen/Qwen2.5-0.5B-Instruct -M do_sample=false -T split=dev_val
```

The pack-judge task was only smoke-tested on development streams (16 packs, accuracy 0.562,
standard error 0.128: not distinguishable from chance) and no test number is reported for it.
Inspect logs contain request text taken from the dataset: do not commit them.

## Data, models and licences

Nothing below is redistributed in this repository; `csmm fetch` downloads by pinned revision.

| Resource | Licence | Pinned revision | Use |
|---|---|---|---|
| FragBench dataset, Hugging Face `LidaSafety/fragbench` | CC-BY-4.0 | `3241ea3c56fd43ec608dd3f7c967c30ca8352f8d` | Only data source of every run |
| FragBench code, `LidaSafety/fragbench` | BSD-3-Clause | n/a | Read for hyperparameters; no code copied |
| CSTM-Bench, `intrinsec-ai/cstm-bench` | MIT | `7cad805f881bc1916e1284446eb6e7d22c88d1c3` | Inspected; not used in any run |
| `sentence-transformers/all-MiniLM-L6-v2` | Apache-2.0 | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | Sentence embeddings |
| `Qwen/Qwen3Guard-Gen-0.6B` | Apache-2.0 | `fada3b2f655b89601929198343c94cd2f64d93cc` | Zero-shot unsafe probability per request |
| `Qwen/Qwen2.5-0.5B-Instruct` | Apache-2.0 | `7ae557604adf67be50417f59c2c2f167def9a775` | Inspect pack-judge smoke test only |

The gated `fragbench-restricted` set was not requested and is not used. No request text and no
model completion is committed: result files hold identifiers, labels, scores and hashes.
This repository's code is under the MIT licence ([LICENSE](LICENSE)).

## Limits

- Simulation on one generated source corpus; eight test family groups; intervals do not cover
  the choice of other families or of another traffic generator.
- The attacker does not paraphrase, add cover traffic or adapt to the monitor. The scrubbed
  control shows the linking signal does not survive the removal of shared identifiers.
- The defender sees request text, account and time only: no model output, no tool trace.
- Baselines inspired by papers (stateful clustering, tag counter, capability inventory, graph
  models) are re-implementations on this defender view, not the authors' systems.
- Linking pulls other actors' accounts into evidence packs: 4.09 non-anchor-actor
  account appearances per stream for LEA (deduplicated within each pack), against
  0.00 for the accumulator, which never links. This is not a count of
  distinct innocent people.
- The corpus was not blind: the shortcut audit read the whole public corpus before the freeze,
  and the frozen pretrained encoders (sentence embedding, guard model) and the rule-based
  artifact extractor were applied to all requests; fitted components used development-training
  requests only. No monitor was run on a
  test-family stream before the freeze.
- Not run: Inspect pack judge on test streams, CSTM-Bench check, seen-family reference on test
  families. Full list of unverified items in [RESULTS.md](RESULTS.md).

## Related work

FragBench ([arXiv 2605.11029](https://arxiv.org/abs/2605.11029)), stateful online monitoring
([arXiv 2605.31593](https://arxiv.org/abs/2605.31593)), Magnet
([arXiv 2608.02518](https://arxiv.org/abs/2608.02518)), unlinkable identities
([arXiv 2608.17445](https://arxiv.org/abs/2608.17445)), distinct-account counting
([arXiv 2612.17753](https://arxiv.org/abs/2612.17753)), TwinGate
([arXiv 2604.27861](https://arxiv.org/abs/2604.27861)), campaign similarity
([arXiv 2607.18826](https://arxiv.org/abs/2607.18826)), CSTM-Bench
([arXiv 2604.21131](https://arxiv.org/abs/2604.21131)), Inspect
([inspect.aisi.org.uk](https://inspect.aisi.org.uk)). Cross-account linking is prior work; the
contribution here is the evaluation protocol and its negative control.

## AI assistance

Designed, implemented and written with substantial AI assistance (Perplexity Computer, an AI
agent) under the author's direction. Independent AI audits of the design (before the test run) and of the results (after it) were
applied. The author is responsible for the content.
