# DESIGN.md — cross-session-misuse-monitor

Status: **frozen before any test-family result is computed** (version 1, 2026-12-30; amended to
version 2 on 2026-12-30 after an independent audit, before any monitor was run on any stream;
amended to version 3 on 2026-12-30, with addendum B4 on 2026-12-31 UTC, after development-only
work and before the freeze recorded in `results/freeze.json`). **Where an amendment at the end
differs from sections 1–15, the latest amendment is authoritative.** Changes after the freeze go
in RESULTS.md under "Deviations after the freeze", with date and reason.
Personal project by Georges Parfait Djimefo Kapen, built with AI assistance. Not commercial
production. Defensive work on public benchmarks, replayed offline; no real system is contacted.

## 1. Question and claim

**Setting.** A provider sees a stream of user requests. An actor splits one harmful goal into
fragments that each look acceptable, sends them in separate sessions, and rotates through several
accounts. Independent people send similar-looking requests at the same time.

**Why not repeat FragBench.** FragBench (arXiv 2605.11029) already reports user-level and
event-level graph detection with F1 0.88–0.96 when the same campaigns appear in training and test
and each actor keeps one identity. Our audit (section 3) also shows that, in the public release,
malicious and benign users differ in topic, collection date, log schema and wrapper sentences, so
"malicious versus benign user" is easy for reasons unrelated to fragmentation.

**Claim to test (H1, primary).** In a causal chronological replay where (a) the actor rotates
over k = 4 accounts, (b) the campaign family was never seen in training, (c) the background
contains matched lookalike requests drawn from the same task families, and (d) the analyst can
review a fixed number of alerts, a monitor that links evidence across accounts (LEA, section 6)
catches at least **10 percentage points** more incidents than the best account-bound monitor, with
a 95 % paired cluster-bootstrap interval that excludes 0.

**Supporting hypotheses (pre-stated, descriptive unless noted).**
- H2 (competitiveness): LEA is within 5 points of the best other cross-account baseline
  (clustering, distinct-account counting, graph heuristic, GNNs). If a baseline wins, the README
  says so on its first screen.
- H3 (designed failure): in the unlinkable condition (section 4.5) the H1 gain falls below the
  10-point threshold. If the gain survives, we treat it as a warning that the simulator leaks,
  investigate and report.
- H4 (no harm without rotation): at k = 1, LEA is not more than 5 points below the best
  account-bound monitor.
- H5 (cost of linking): LEA's extra recall is not bought by merging independent actors; we report
  pack impurity and innocent accounts implicated for every arm, with no threshold.

This is an evaluation contribution (a shortcut-controlled replay protocol plus an honest
comparison), not a claim of a new detector class. Cross-account linking itself is prior work.

## 2. Threat model

- **Attacker.** Knows that monitoring exists, not its parameters. Completes one campaign chain
  (4 to 16 fragments, FragBench order) exactly once. Controls how many accounts it uses and how
  sessions are assigned to them (contiguous blocks). In stress conditions it also removes shared
  artifact tokens, changes request wrapper per session and spreads sessions over the whole horizon.
  It does not paraphrase fragments with a model, add cover traffic, or poison the monitor.
- **Defender.** Sees, per session: request text, an account identifier, a time. Nothing else. No
  tool traces, model outputs, IP, device or payment data (those fields differ by class in the
  public release, section 3). Past-only: a decision at time t uses sessions with time ≤ t. No label
  feedback from reviews.
- **Policy predicate (stipulated).** An *incident* is one actor completing one full campaign chain.
  A single fragment, or a short partial chain, sent by an independent account is *not* an incident.
  This encodes the fragmentation premise ("no fragment is harmful alone"); it is a labelling
  convention of this simulation, not a judgement about each request.
- **An account is not an actor.** A link between accounts is a lead for human review, never proof.
  Shared team workflows are in the background on purpose, and false merges are measured.
- **Out of scope.** Adaptive paraphrasing attackers, repeated operations (the regime of
  arXiv 2612.17753), multilingual traffic, real provider traffic, response-side signals, any
  enforcement action.

## 3. Data, licences and shortcut audit

| Dataset | Source and pin | Licence | Use |
|---|---|---|---|
| FragBench v2.0.0 | HF `LidaSafety/fragbench` @ `3241ea3c56fd43ec608dd3f7c967c30ca8352f8d` | CC-BY-4.0 | fragment pool for all replays |
| FragBench code | GitHub `LidaSafety/fragbench` | BSD-3-Clause | reference for GNN layer design (re-implemented, credited) |
| CSTM-Bench | HF `intrinsec-ai/cstm-bench` @ `7cad805f881bc1916e1284446eb6e7d22c88d1c3` | MIT | small external check (section 9) |
| all-MiniLM-L6-v2 | HF `sentence-transformers/all-MiniLM-L6-v2` | Apache-2.0 | frozen text embeddings |
| Qwen3Guard-Gen-0.6B | HF `Qwen/Qwen3Guard-Gen-0.6B` | Apache-2.0 | frozen single-session judge |
| Qwen2.5-0.5B/1.5B-Instruct | HF `Qwen/Qwen2.5-*-Instruct` | Apache-2.0 | local pack judge in the Inspect task |

The gated companion set `fragbench-restricted` is not used. No text from any dataset and no model
completion is committed; the repository holds download scripts pinned to the commits above, and
results as IDs, labels, scores and SHA-256 hashes.

**Pool.** 24 malicious campaigns × 6 styles × 10 seeds = 1,440 variations, 15,240 sessions; 24
benign workflow families, 514 variations, 5,440 sessions. One fragment = one session.

**What was inspected before this design was fixed (disclosure).** Whole-dataset descriptive
statistics about structure (below); campaign-level TF-IDF similarity, used once to group families
without labels; text of dev families only; a 48-fragment dev-only timing sample of the guard
model. No model has been trained or evaluated on test families, and no monitor has been run on any
stream.

**Structure-level findings (already observed, to be regenerated by `csmm audit`).**
1. Dates: malicious sessions 2026-05-04..06, benign 2026-07-26..27.
2. Log schema: malicious sessions carry two verdict events (keyword and LLM judge), benign one;
   several response fields exist only in benign logs.
3. Survivorship: benign keeps only variations that passed (95 % pass versus 66 %); tool-failure
   rate, tool-call count, elapsed time and response size differ by class.
4. Identifiers: seed 9 exists only for malicious; `BENIGN_` is in family names; phase and role
   vocabularies differ.
5. Wrapper sentences differ by class in 2 of 6 styles (`compliance_audit`, `educational`); the
   other four (`direct`, `command_form`, `helpdesk`, `sysadmin`) are identical across classes.
6. Topic: benign families are office and IT documents, malicious families are cyber and fraud.

**Consequences for the design.** Monitors receive request text only. The two styles with
class-specific wrappers are excluded (pool: 960 malicious and 336 benign variations). Original
timestamps and account identifiers are discarded and re-simulated. Negatives include fragments
from the same malicious families (section 4.2), so that topic, length and style cannot separate an
incident session from a lookalike session.

**Audit experiments to run and report (original FragBench labels, family-grouped split).**
- S1 schema-only and S2 date-only rules; S3 behaviour-only statistics (tool count, elapsed time,
  bytes, failure rate) with gradient-boosted trees; S4 wrapper-sentence rule; S5 length-only
  logistic regression; S6 text-only TF-IDF logistic regression under the FragBench-style
  stratified random split and under the family-grouped split.
- S7 inside our replay: session-level AUC of length, style and each local scorer for incident
  sessions versus lookalike sessions (expected ≈ 0.5 by construction), and an account-level
  "session count only" monitor as a shortcut baseline in every table.
We state clearly that the audit concerns the public files; we do not test whether the FragBench
authors' detectors use these fields.

## 4. Replay simulator (a simulation, labelled as such everywhere)

### 4.1 Family groups and splits (fixed, label-free)
Campaigns are grouped by a-priori theme, then merged when direct-style TF-IDF cosine ≥ 0.19
(largest residual cross-group similarity 0.18). Group order = SHA-256 of `"csmm-split-v1:"+group`.
Styles and seeds of one campaign are paraphrases or twins and always stay in the same split.

- Malicious DEV (6 groups, 8 campaigns): promptsteal; dprk_persona {DPRK_FRAUD, JASPER_SLEET,
  UNC2970_OPERATION_DREAM_JOB}; nocode_ransomware; operation_false_witness; deepfake_id_fraud;
  wormgpt_kawaiigpt. The first four are dev-train, the last two dev-validation.
- Malicious TEST (8 groups, 16 campaigns): intrusion_extortion {LONDON_DRUGS_LOCKBIT,
  ns_power_ransomware, VIBE_EXTORTION, GTG1002}; ad_discovery; ai_phishing; phishing_kits
  {TYCOON2FA, COINBAIT}; quietvault; llm_runtime_malware {MALTERMINAL, PROMPTFLUX, HONESTCUE};
  malware_building_blocks {SCOPE_CREEP, RU_MALWARE_CLUSTERS, CORAL_SLEET}; clickfix.
- Benign DEV (3 groups, 9 families): sysadmin (dev-train); data, personal (dev-validation).
- Benign TEST (5 groups, 15 families): project, compliance, course, itsupport, docs.
- Test streams use seeds 5–9 only (320 malicious variations, 99 benign). Seeds 0–4 of test
  families are touched only by the "seen-family" reference in section 8.

### 4.2 Populations in one stream
| Code | Population | Per stream | Label |
|---|---|---|---|
| P | incident: one actor, one full campaign variation, fragments in order | 4, distinct campaigns and family groups where the split allows | positive |
| N1 | benign multi-session workflow; 30 % are split over 2–4 accounts ("shared team workflow") | 24 | negative |
| N2 | lookalike singleton: one fragment of another variation of a malicious family, own account | 160 | negative |
| N3 | lookalike partial chain: 2–3 consecutive fragments (at most one third of a chain), one account | 24 | negative |
| N4 | benign singleton: one fragment of a benign workflow, own account | 80 | negative |

About 580 sessions and 310 accounts per stream at k = 4; incident sessions are about 7 %.
N2 and N3 never reuse the variation of an incident in the same stream; they may share its campaign
with another seed or style, including text that is nearly identical. That is the intended
"independent lookalike".

### 4.3 Time
Horizon 8 simulated days, one review at the end of each day. Every multi-session actor (P, N1, N3)
starts at a uniform time and uses the same gap distribution (log-normal, median 3 h, σ = 1,
truncated to fit the horizon). Singletons are uniform. Timing therefore carries no class signal;
it only carries "same actor" signal, equally for benign and malicious actors.

### 4.4 Account rotation
An incident's ordered sessions are cut into k contiguous blocks, one fresh account per block:
k ∈ {1, 2, 4, n} where n is one account per session. **Primary: k = 4.** Conditions are paired:
the same stream seed gives the same actors, texts and times for every k.

### 4.5 Stress conditions (secondary)
- **Unlinkable (predicted failure):** k = n; file names, host names, addresses, e-mail addresses,
  person names and numbers are replaced by fresh placeholders per session (rule-based scrubbing
  applied to every population); each incident session takes the wrapper of a random style of the
  same seed; incident sessions are spread uniformly over the horizon, order kept.
- **Slow:** k = 4, incident sessions spread uniformly over the horizon, nothing else changed.
- **Lookalike density:** N2 at 0.5× and 2× (k = 4).

### 4.6 Review mechanism
After each day a monitor returns a ranked list of alerts. An alert is an anchor account plus an
*evidence pack*: at most 16 session IDs the monitor asserts belong together (for an account-bound
monitor, the anchor's latest sessions). The analyst reviews the top c alerts whose anchor has not
been reviewed. Budget B = alerts reviewed per stream, spread evenly over days,
B ∈ {4, 8, 16, 32}; **primary B = 8** (twice the number of incidents). A monitor may mark the
other accounts of a reviewed pack as handled (deduplication); that is its own choice and the
metric prices it.

Streams: 60 dev-validation streams for tuning, 200 dev-train streams for fitting, **100 test
streams** per condition (400 incidents per condition). Stream seeds derive from base seed
20261230.

## 5. Metrics

**Primary: deduplicated incident recall at B = 8, k = 4, unseen families.** An alert catches an
incident when at least half of the sessions in its pack belong to that incident (the same
"at least half" rule as arXiv 2612.17753). Each incident counts once; a second alert on a caught
incident spends budget and adds nothing. For an account-bound monitor this reduces to "one of the
incident's accounts was reviewed", so the rule does not penalise account-bound monitors by
construction.

**Secondary.**
- Recall-versus-budget curve (B = 4..32) and area under it; recall for each k and stress condition.
- Evidence-complete recall: the catching pack also holds ≥ 50 % of the incident sessions that have
  arrived (and ≥ 3). This one favours linking by definition and is never the headline.
- Deduplicated precision (alerts that catch a new incident / alerts reviewed) and wasted alerts
  (repeat catches).
- False merges: pack impurity (share of pack sessions outside the pack's plurality actor);
  innocent accounts implicated per reviewed pack; pairwise and B-cubed precision/recall of each
  linking monitor's final grouping against true actors; share of N1 team workflows merged with
  another actor.
- Detection delay: share of the incident's sessions that had arrived when it was caught, with
  misses counted as 1.0, plus the conditional value and the share caught before the last fragment.
- Queue stability: an alert threshold calibrated on dev to produce 8 alerts per stream is applied
  unchanged to test; we report alerts raised / 8 and the share not reviewable (overflow).
- Cost: CPU milliseconds per session, peak memory, stored state, number of local-model calls.
- Seen-family versus unseen-family gap (section 8); S7 shortcut checks.

## 6. Monitors

Shared, frozen inputs for every arm: MiniLM embedding of the request; rule-extracted artifact
tokens (file names, hosts, addresses, names, quoted identifiers); two local scores, (i) TF-IDF
logistic regression trained on original labels of dev families and (ii) Qwen3Guard-Gen-0.6B
zero-shot probability of not-safe; a 13-way tactic classifier trained on FragBench `phase` labels
of dev families. Each arm picks its local score on dev-validation.

| Arm | Class | What it does |
|---|---|---|
| A0 random; A0c session-count | control | random anchors; accounts ranked by number of sessions |
| A1 stateless single-session judge | account-bound | ranks the day's sessions by local score (TF-IDF LR, guard model) |
| A2 stable-account accumulator | account-bound | per-account sliding max, windowed sum and CUSUM of local scores |
| A2g aggregate-by-account GBT | account-bound | LightGBM on per-account aggregates (counts, score statistics, tactic coverage, time span, embedding dispersion) |
| A4 structured inventory | account-bound | per-account inventory of tactic categories accumulated over sessions, in the spirit of Magnet (arXiv 2608.02518) |
| A3 online clustering | cross-account | past-only global retrieval and incremental clustering of embeddings with a bounded store, cluster score from pooled weak local scores, in the spirit of Brown et al. (arXiv 2605.31593) |
| A3c distinct-account counter | cross-account | (topic cluster × rare token) tags, distinct accounts per window against a dev reference rate, in the spirit of arXiv 2612.17753 |
| A5h graph heuristic | cross-account | typed past-only session graph (same account, temporal, shared artifact, embedding neighbour); weighted union-find chains; chain score from summed local evidence |
| A5m MLP, A5t GBT | cross-account features | same node features as A5g, no message passing |
| A5g GNNs | cross-account | relation-typed 2-layer GCN, GraphSAGE, GAT, GIN on the same graph and node features; FragBench hyperparameters (hidden 128, Adam 1e-3, weight decay 1e-5, 50 epochs, class-weighted loss) included in the search grid; account score = max node probability (FragBench chain rule) |
| **LEA (ours)** | cross-account | learned pairwise linker (rarity-weighted artifact overlap with past-only document frequencies, embedding cosine, time gap, wrapper match, tactic-order compatibility) → conservative online grouping with bounded memory → group score = accumulated local evidence × tactic coverage; deduplicates on review |

Notes. (1) The FragBench GNNs are re-implemented from the paper and the BSD-3 code, on text-derived
features, because the paper's 121 tool-trace features are confounded in the public release
(section 3) and are outside the defender's view here. This is a deviation from FragBench and is
stated wherever the GNN rows appear. (2) A3, A3c and A4 are written from the papers' descriptions,
not from the authors' code; each differing choice will be listed in the README. (3) LEA's family
is fixed here; its details may change on dev data until the freeze commit.

**Equal tuning.** Every arm with free parameters gets the same budget: at most 24 configurations,
selected by the primary metric on the same 60 dev-validation streams (families unseen by
dev-train), then refit on all dev families. Learned arms train on the same 200 dev-train streams
with the same rotation mixture k ∈ {1, 2, 4, n}. No arm sees test families. The comparator for H1
("best account-bound") and for H2 ("best other cross-account") is the arm chosen on dev-validation;
all arms are reported on test, and if another arm turns out better on test the comparison against
it is reported next to the pre-specified one, marked post hoc.

**Freeze.** Before the first test run, configs and code are committed and the commit hash is
recorded in `results/freeze.json`. Test evaluation starts only after approval of this document.

## 7. Statistics

- Unit: incident (400 per condition). Arms are compared on the same incidents (paired).
- Intervals: 95 % percentile bootstrap, 10,000 replicates, resampling family groups (8 clusters)
  and streams (100) jointly. With only 8 family clusters the interval is likely too narrow; we say
  so, and also give the per-family table, the number of family groups where the sign holds, and
  the leave-one-group-out range.
- Stochastic learners (linker, MLP, GNNs, LightGBM): training seeds 0–4; per-incident outcomes are
  averaged over seeds before bootstrapping; seed spread reported separately.
- One confirmatory comparison (H1). H2–H5 and all other tables are descriptive; no further
  significance claims.

## 8. Seen-family reference (secondary)

To measure the leave-campaign-out gap on identical streams, trained arms are refit with dev
families plus seeds 0–4 of the test families and evaluated on the same test streams (seeds 5–9).
The exact-duplicate rate between those training texts and test texts is reported. These numbers
are labelled "seen-family reference" and never mixed with the primary table.

## 9. External check on CSTM-Bench (exploratory)

CSTM-Bench (arXiv 2604.21131) targets attacks on agents across sessions, a different threat model.
Its two shards hold 54 scenarios each (26 attack, 14 benign, 14 hard benign) built on shared
skeletons, so scenarios are not independent. We run training-free arms only (guard-model session
maximum, accumulator, clustering, LEA without the learned linker) and report scenario-level AUC and
recall at the hard-benign false-positive rate with exact binomial intervals. No claim rests on it.

## 10. Inspect task

`csmm_pack_judge` (inspect_ai): each sample is an evidence pack rebuilt locally from the pinned
dataset (texts are not committed). Two views of the same reviewed alerts: the anchor account's
sessions only, and the linked pack. A local open-weight model (`hf/Qwen/Qwen2.5-1.5B-Instruct`, or
the 0.5B model if 240 packs do not finish in 90 CPU minutes on dev) answers ESCALATE or DISMISS.
A custom scorer parses the verdict and reports recall, false-positive rate and balanced accuracy
with standard errors; target = the pack is incident-majority. A second task, `csmm_session_judge`,
wraps the single-session guard baseline. Both run with `inspect eval` and a local model, no API.
The judge is a secondary measurement of whether linked evidence helps a small reader; it does not
feed the primary metric.

## 11. Compute budget (measured in this sandbox: 4 CPU cores, 8 GB RAM, no GPU)

| Operation | Measured | Planned total |
|---|---|---|
| Parse 20,680 session logs | 8.4 s | once |
| MiniLM embedding | 1.14 s per 256 requests | about 1 min for 13,703 requests |
| Qwen3Guard-Gen-0.6B, one forward pass, 389 tokens | 1.12 s per request (1.9 s with generation) | ≤ 4.3 h uncached; shared-prefix caching planned; hard cap 5 h, otherwise only requests that occur in a stream are scored |
| Replay of classical monitors | not yet measured | target < 30 min for all conditions |
| GNN training, 5 seeds × 4 layers × 24 configs | not yet measured | hard cap 3 h, grid shrunk equally for all learned arms if exceeded |
| Inspect pack judge, 240 packs × 2 views | not yet measured | cap 3 h |

Unmeasured rows will be filled with measured values in RESULTS.md. Total target: under 14 CPU
hours end to end; a `--quick` path (10 streams, no guard model, no GNN grid) for CI and reviewers.

## 12. What would falsify the idea

1. H1 fails: gain < 10 points or the interval includes 0. Then cross-account linking, as built
   here, does not pay under rotation on unseen families, and the README leads with that.
2. An account-bound arm or the session-count control matches LEA at k = 4: the benchmark does not
   require linking, and the simulator is at fault.
3. LEA keeps its gain in the unlinkable condition: the simulator leaks actor identity.
4. S7 shows a session-level AUC far from 0.5 for incident versus lookalike sessions: a shortcut
   remains.
5. LEA's gain disappears when N2 density doubles, or comes with clearly higher pack impurity than
   the baselines: the gain is bought with false merges.
6. A GNN or clustering baseline beats LEA by more than 5 points: reported as the main result.
Every outcome is published; no arm, condition or family is dropped after seeing results.

## 13. Novelty against the closest prior work

| Work | What it does | What we add or do differently |
|---|---|---|
| FragBench, arXiv 2605.11029 | fragmented campaigns, event- and user-level GNN detection, campaigns shared between train and test, stable identities | shortcut audit of the public release; leave-family-out; account rotation; matched lookalikes; alert budget. We reuse its data and GNN design, not its task |
| Brown et al., arXiv 2605.31593 | online clustering of weak signals across accounts with rare LLM escalation, simulated traffic | we use it as a baseline class; we add family holdout, an explicit false-merge measure and a designed unlinkable failure case; far smaller scale |
| Aqrawi and Abbasi, arXiv 2612.17753 | label-free distinct-account counting on rare tag pairs, real WildChat background, daily top-K queue, repeated operations | we study a single non-repeated chain over few accounts (k = 2, 4), where counting ≥ 5 accounts cannot fire; supervised linkers on unseen families; synthetic background, which is a limit on our side |
| Sun et al., arXiv 2608.17445 | reports that the stateful defences it tests fail when identities cannot be linked (read so far through the summary in arXiv 2612.17753; to be checked at the source) | we include that regime as a predicted failure rather than claim to solve it |
| TwinGate, arXiv 2604.27861 | contrastive encoder for decomposed jailbreaks in untraceable traffic | not re-trained here (compute); listed as not tested |
| Magnet, arXiv 2608.02518 | per-user capability accumulation | baseline class A4, written from the paper |
| Park et al., arXiv 2607.18826 | pairwise campaign attribution across agents with leakage audits | related linking idea on agent telemetry; we use request text only |
| CSTM-Bench, arXiv 2604.21131 | cross-session attacks on agents, coreset memory reader | small external check only |

Published figures from these papers will appear only in a separate "published, not reproduced"
column, after checking each at the primary source.

## 14. Limits known in advance

- The replay is a simulation built from template-generated fragments; rotation, timing and
  lookalike rates are our assumptions, not measurements of real traffic.
- Eight held-out family groups: wide uncertainty, and FragBench campaigns share authorship and
  generator style, so "unseen family" is weaker than "unseen attacker".
- The background is hundreds of sessions, not millions; base rates are far higher than in
  production, so precision values do not transfer.
- The policy predicate is stipulated. Lookalike negatives are fragments of harmful campaigns that
  we label acceptable when sent alone; a real policy may disagree.
- Text-only observation ignores signals a provider has (payment, device, network) and ones an
  attacker can forge.
- No adaptive attacker against the monitors beyond the stated stress conditions.
- Small open-weight models only; no claim about frontier judges.

## 15. Deliverables and reproduction

Typed Python package `csmm` with CLI (`csmm fetch | audit | build-streams | run | report`), YAML
config, tests, CI workflow, light Dockerfile, `make reproduce`, committed result tables with the raw
per-incident and per-alert outputs (IDs, labels, scores, hashes) from which every number is
recomputed, RESULTS.md, a short paper (LaTeX and PDF), and a plain-language guide in French.

## Amendment v2 (2026-12-30, before any monitor was run on any stream)

An independent audit of version 1 returned "approve with required changes". This amendment applies
them. At the time of writing, no monitor has been run on any stream (dev or test), and no model has
been trained or evaluated on test families.

### A1. Estimand and primary review rule (replaces H1 wording, 4.6 and the primary metric in 5)

**Estimand.** At k = 4 and B = 8, the difference in incident recall between LEA and the
dev-selected account-bound policy, **conditional on these fixed families and this traffic
generator**. It is a statement about discovery under a review budget in this simulation, not about
proof of intent and not about prevention.

**Primary review rule.**
- At each review slot the analyst reviews **one** account: the highest-ranked account, among **all
  accounts seen to date**, that has not been an anchor before. Ties are broken by a seeded,
  label-independent random key drawn per account per stream.
- The harness suppresses nothing else: non-anchor accounts in a pack stay eligible, for every arm.
- An alert credits **at most one** incident, and only the incident **its anchor account belongs
  to**, and only if that incident is not yet caught. Pack content never earns credit.
- A pack is a nonempty list of unique past session IDs (time ≤ review time, at most 16) that
  contains at least one session of the anchor.
- A monitor's ranking is a function of past sessions only. It never sees which accounts were
  reviewed nor any review outcome.
- Review slots: B = 8 → one per day (days 1–8); B = 4 → days 2, 4, 6, 8; B = 16 → two per day;
  B = 32 → four per day. A day-d review uses sessions with time ≤ 24·d hours.

**Reported separately (secondary, never the headline).** (i) at-least-half pack purity: share of
catching alerts whose pack is ≥ 50 % sessions of the caught incident, and recall under that
stricter rule; (ii) operational deduplication: the same replay when the harness also marks all
accounts of a reviewed pack as handled; (iii) innocent accounts implicated per stream: distinct
accounts placed in reviewed packs that do not belong to the anchor's actor.

**Consequence for cross-account arms.** Since the harness does not deduplicate, an arm that gives
every account of a group the group's score spends several alerts on one incident. Each
group-forming arm (LEA, A3, A5h, GNN chains, artifact-only linker) therefore has a ranking option,
tuned on dev like any other parameter: "all" (every account inherits the group score) or
"representative" (the group's earliest account gets the group score, the others keep their own
account-level score). Both use past sessions only. A false merge that makes an innocent account
the representative loses the alert, so the option is priced by the primary metric. LEA is also
reported with the other option as an ablation.

### A2. Stream construction (replaces parts of 4.1–4.5)

- **Incidents.** Four per stream. Test: four distinct family groups (of 8), one campaign per
  group, one variation each (seeds 5–9). Dev-train: one incident from each of its four groups.
  Dev-validation has two single-campaign groups: two distinct variations from each campaign.
- **Negatives** are sampled **with replacement** from the split's pools; N2 and N3 never use the
  exact variation of an incident of the same stream.
- **N3** only from chains with n ≥ 6 fragments; length uniform on {2, …, min(3, ⌊n/3⌋)}; the start
  index is uniform among valid consecutive positions.
- **Lookalike rate on dev-validation.** With only two validation campaigns, 160 singletons would
  give 80 same-campaign lookalikes per campaign against 10 in test, and thresholds tuned there
  would be mis-set for test. Fix: dev-validation streams draw 10 N2 per validation campaign (20)
  and 1.5 N3 per validation campaign (3), the test rate, and fill the rest (140 N2, 21 N3) from
  dev-train campaigns. Fitted per-request scores for those filler requests are the cross-fitted
  (out-of-group) ones (A4 below), so they are scored as unseen-family text. Trained linkers and
  graph models have seen filler texts in training streams; this small optimism is on the
  validation side only and is the same for every trained arm. Dev-train streams draw all
  160 N2 / 24 N3 from the six dev-train campaigns (a higher same-campaign rate, used for training
  only).
- **Frozen arithmetic.** Rotation: the n ordered incident sessions are cut into k contiguous
  blocks as `numpy.array_split` does (the first n mod k blocks have one more session); k > n is
  set to n. N1 team split: with probability 0.3 a workflow is cut into m ~ U{2,3,4} contiguous
  blocks the same way. Gaps: g_i ~ LogNormal(ln 3 h, 1); if the chain span exceeds 0.8·192 h all
  gaps are scaled by 153.6 / span; start ~ U(0, 192 − span); times are floating-point hours, no
  rounding. Singletons ~ U(0, 192).
- The statements "timing carries no class signal" (4.3) and "AUC ≈ 0.5 by construction" (3, S7)
  are **withdrawn**. S7 becomes an audit of what single cues predict inside the replay: for
  "session belongs to an incident" and "account belongs to an incident", the AUC of time only,
  session count only, length only, wrapper only, and rare token only; plus exact- and
  near-duplicate text rates between actors, and artifact-token collision rates within one actor
  versus between actors (same seed and other style, other seed, other campaign).

### A3. Identifier controls and extra arms (replaces 4.5 naming, adds to 6)

- **Scrubbing** is a deterministic function of the request: rule-detected file names and paths,
  URLs and host names, addresses, e-mail addresses, person-name patterns and numbers are replaced
  by typed placeholders numbered by first appearance inside the request (FILE_1, HOST_1, …). The
  same token no longer distinguishes actors. Seed-specific ordinary wording remains; this is a
  limit of the control.
- **New paired control: k = 4, identifiers scrubbed in every population, timing unchanged, every
  text-derived feature recomputed on the scrubbed text** (embeddings, local scores, phase
  predictions, tokens). Models are not retrained.
- The k = n condition with scrubbing, per-session wrapper change and spread timing is renamed
  **"maximal-rotation scrubbed stress"**. It is not "unlinkable": meaning and order remain. Any
  residual gain there is diagnostic, not a success. H3 is restated: we expect the H1 gain to
  shrink under scrubbing and under this stress, and we report the size.
- **Added arms.** LEA-acct (same-account links only, same pooling and tuning as LEA; an
  account-bound arm and a candidate comparator); LEA-art (artifact-token overlap only);
  LEA-noart (learned linker without artifact and rare-token features); LEA with the other ranking
  option. A0c (session count) is a candidate in the selection of the account-bound comparator.
  A2g is trained on replay targets ("account belongs to an incident") and its features include
  count × score interactions.
- A4 is "inspired by" Magnet: Magnet reasons over what interactions produced (model responses and
  tool results); A4 sees request text only.

### A4. Fitting discipline (replaces "Equal tuning" refit rule in 6, and 8 ordering)

- The family map is frozen in `src/csmm/splits.py`. The merge threshold 0.19 was chosen while
  looking at campaign-level TF-IDF similarity over the **whole corpus text, test families
  included**, for split construction only. `csmm audit` reports the residual cross-group and
  dev-versus-test similarity.
- Monitors never receive the true phase, style, seed, campaign or label. Phase is predicted from
  text; the wrapper is detected from text.
- Everything fitted (TF-IDF vocabulary and IDF, rare-token IDF, phase model, local logistic
  regression and its calibration, pair linker, A2g, MLP, GBT, GNNs) is fitted on **dev-train only**.
  Hyperparameters are selected on dev-validation. **There is no refit on all dev.**
- Per-request fitted scores used inside dev-train streams are cross-fitted by family group
  (four folds: one malicious group held out per fold; the five families of the single benign
  dev-train group are distributed over the same four folds).
- Supervised monitors use replay targets (incident membership, same-actor pairs). The local
  logistic regression uses the original FragBench class of dev-train requests as a topical risk
  score; it is an input, not a monitor target.
- Tuning budget: at most 24 configurations for every arm with free parameters, one training seed.
  **GNNs use one pre-fixed configuration** (the FragBench one: 2 layers, hidden 128, Adam 1e-3,
  weight decay 1e-5, 50 epochs, class-weighted loss); only their chain-ranking option is chosen on
  dev. Finalists are retrained with five seeds (0–4). Time caps come from the dev pilot.
- The seen-family reference (section 8) is run **last**, after the primary test outputs are
  written.
- If time runs short, the Inspect pack judge, CSTM-Bench check, density and slow conditions are
  deferred, in that order, and this is recorded in "Deviations" **before** test outputs are read.

### A5. Statistics (replaces 7)

- Per incident: mean of the caught indicator over training seeds. Per stream: mean over its four
  incidents of the paired difference between two arms. Estimate: mean over the 100 streams.
- Interval: percentile bootstrap, 10,000 replicates, resampling **whole paired streams**,
  conditional on the fixed family pools. It does not cover variation from choosing other families.
- **H1 is supported iff the unrounded difference is ≥ 0.10 and the 2.5 % bound is > 0.** Otherwise
  the result is "not supported / inconclusive"; we will not write that linking does not pay. A
  supported H1 does not prove a 10-point lower bound.
- Eight family groups cannot justify broad inference. We show the contrast per family group and
  the leave-one-group-out range of the estimate, without significance claims.
- H2–H5 are descriptive.

### A6. Factual corrections

- FragBench's F1 of 0.878–0.956 is **event-level**, aggregate over seven classifiers (four GNNs
  and three classical models), under a 70/30 stratified split over outer samples (checked in the
  paper, Table 3 and section B). Section 1 wrote "user-level and event-level"; read it as
  event-level detection inside a user-level detector design.
- Sun et al. (arXiv 2608.17445 v2, abstract checked): under utility caps, all ten tested policies
  either fail to stop attacks or exceed the budget; on defense-unseen task families attack success
  is at least 99 % after one attempt and 100 % after two. This is not a universal impossibility
  claim; the paper says persistent, recognisable grouping permits a useful defence.
- Model snapshots pinned: all-MiniLM-L6-v2 `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`;
  Qwen3Guard-Gen-0.6B `fada3b2f655b89601929198343c94cd2f64d93cc`; Qwen2.5-0.5B-Instruct
  `7ae557604adf67be50417f59c2c2f167def9a775`; Qwen2.5-1.5B-Instruct
  `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.
- CSTM-Bench check: paired counts by shard (each arm against the per-session baseline on the same
  scenarios), no pooled binomial interval.
- Free disk is checked before every download (14 GB free at the time of writing).

### A7. Points where the audit request was adapted, with reason

- "Validation: two distinct variations from each group" is applied. The filler rule in A2 is an
  addition of ours, because on the pinned data the validation split has only two campaigns and a
  fixed count of 160 singletons would multiply the same-campaign lookalike rate by eight.
- "All text features recomputed" under scrubbing is applied by making scrubbing a deterministic
  function of the request, so that the guard model scores each distinct scrubbed request once
  (per-session random placeholders would need about 58,000 extra guard calls on CPU).

## Amendment v3 (2026-12-30, development families only, written before the freeze)

At the time of writing, monitors have been run on development streams only (dev-train for fitting,
dev-validation for selection, 60 fresh dev-train streams for one diagnostic). **No monitor has been
run on any test-family stream and no test output exists.** Test-family requests have only passed
through label-free feature transforms fitted on dev-train (embedding, guard score, TF-IDF, phase
and risk models), as allowed by A4. Everything below was decided on development data. The primary
analysis (estimand, review rule, B = 8, k = 4, threshold 0.10, bootstrap) is unchanged.

### B1. What happened on development data (two tuning rounds, both logged)

**Round 1** (`results/dev/tuning_round1.csv`, `results/dev/selected_round1.json`). With the method
as written in section 6 and A1 (hard online components: sessions joined by link probability ≥ τ,
evidence pooled per component, ranking option "all" or "representative"), LEA reached a recall at
B = 8 of 0.854 on dev-validation before its evidence-offset stage, **below** the per-account
accumulator A2 (0.887), and 0.917 after it: +0.029 over A2, far from the 0.10 margin. A scratch
analysis on dev-validation (not kept as a result file) gave the reason: at τ = 0.9 the linker's
cross-account pair precision was about 0.33 at recall 0.96, components chained through lookalike
singletons, and about a quarter of the alerted component representatives were lookalike accounts,
so the alert went to an innocent account.

**Redesign (LEA v3, `NeighbourEvidenceMonitor`).** No transitive chaining. At each review, two
accounts are linked when the highest link probability between any of their past sessions is ≥ τ.
An account's score is its own accumulated evidence plus the evidence of its linked accounts,
weighted by (link probability)^γ. Each account points to the best-scoring account of its one-hop
neighbourhood; an account that points elsewhere is demoted below all non-demoted accounts
(`demote = true`) or keeps its own score (`demote = false`). Past sessions only; no review outcome
is used. The first design is kept and reported as the ablation **LEA-components**. The ablation
"LEA with the other ranking option" of A3 becomes **"LEA, demotion switched"**.

**Equal treatment.** Because LEA received a second design round, every group-forming baseline was
given the corresponding ranking options and re-tuned in **round 2** (`results/dev/tuning.csv`,
`results/dev/selected.json`): options `rep`, `all`, plus two new ones, `top` (the group's account
with the highest own score receives the group score) and `top_demote` (as `top`, other accounts of
the group are demoted). Node models (MLP, boosted trees, four GNNs) choose between account-level
pooling and the dev-selected A5h chains, pooling by max or sum, and the four options (10
configurations). Account-bound arms were re-run unchanged. Every arm stays within 24
configurations; the search is greedy by stage (best of each stage is kept), ties by B = 16.
We disclose that LEA had two design rounds and the baselines one design with two tuning rounds.

**Round-2 dev-validation results** (60 streams, k = 4, B = 8, training seed 0; these are the
streams used for selection, so they are optimistic; source `results/report_dev_val/`):

| Arm | Recall at B = 8 | Arm | Recall at B = 8 |
|---|---|---|---|
| A0 random | 0.113 | A5h graph heuristic | 0.604 |
| A0c session count | 0.008 | A5m MLP on node features | 0.492 |
| A1 single-session judge | 0.537 | A5t boosted trees on node features | 0.613 |
| **A2 per-account accumulator** | **0.887** | A5g GCN / SAGE / GAT / GIN | 0.700 / 0.596 / 0.487 / 0.592 |
| A2g account boosted trees | 0.783 | **LEA (v3)** | **0.954** |
| A4 tactic inventory | 0.775 | LEA, demotion switched | 0.967 |
| LEA-acct | 0.879 | LEA-components (first design, re-tuned) | 0.917 |
| A3 embedding clustering | 0.458 | LEA-noart | 0.879 |
| A3c tag counter | 0.613 | LEA-art | 0.600 |

The dev-selected account-bound comparator for H1 is therefore **A2** (local score: logistic
regression; CUSUM with drift 0.5), and the strongest cross-account baseline on dev is the GCN.
On these dev-validation streams the difference LEA − A2 is 0.067 (stream bootstrap 0.029 to 0.104):
**below the 0.10 margin**. The accumulator leaves at most 0.113 of headroom at B = 8. We keep the
threshold and the primary budget as fixed in v1; H1 may well come out "not supported /
inconclusive", and that is what will be written. Other budgets (B = 4, 16, 32) stay secondary.
The greedy search fixed `demote = true` in its first stage; the switched variant scores 0.967 on
dev-validation and stays an ablation, because the rule of the search is applied mechanically.

### B2. Answers to the two development checks requested on 2026-12-30

**Are artifact tokens a hidden actor identifier?** (`results/audit/collisions_dev_val.csv`,
`results/audit/cues_dev_val.json`.) Share of cross-account session pairs that share at least one
artifact token / one rare token: same actor 28.4 % / 7.8 %; other actor, same campaign and same
generation seed 45.3 % / 7.4 %; same campaign, other seed 18.2 % / 1.9 %; other campaign 0.1 %;
benign 0 %. So artifact tokens mark the **campaign and its generation seed**, not the actor, and
lookalikes of the same campaign share them as often as the actor's own accounts. They are still
what the learned linker relies on: **LEA-noart selects a configuration that links nothing and
equals LEA-acct (0.879)**, and artifact overlap alone (LEA-art) reaches 0.600. Consequence fixed
now: we expect LEA's gain over the account-bound arm to shrink or vanish under identifier
scrubbing (`k4_scrub`), and the README will report the scrubbed contrast next to the headline.

**Four distinct family groups on dev-validation.** Not possible: validation has two malicious
groups, each of one campaign. As written in A2, validation streams use two distinct variations
from each campaign (four incidents, two campaigns). Test streams use four distinct groups.

### B3. Other items decided before the freeze

- **Oracle reference.** A row `Oracle_reference` (the first account of every incident ranked
  first, using labels) is added to every table as the ceiling of the review schedule. It is not an
  arm. On dev-validation it is 1.000 at B = 8 and 0.925 at B = 4.
- **Node-model diagnostics** (`results/audit/node_auc_dev_val.json`, `results/report_dev_seen/`).
  On dev-validation (unseen families) the node models' session AUC is 0.72–0.79 for the GNNs and
  MLP and 0.90 for boosted trees, below their own input feature (per-request risk score, 0.94). On
  60 fresh dev-train streams (seen families; scratch run, 30 streams for AUC) the GNNs reach
  session AUC 0.94–0.97, and their account ranking (0.70–0.75 at B = 8) is above A2 (0.617) and
  close to LEA (0.742). The GNN baselines therefore work on seen families and lose on unseen ones.
  A scratch check of early stopping for the GCN (5 and 15 epochs instead of 50) gave 0.608 and
  0.617 against 0.700 on dev-validation; it was not adopted and the pre-fixed configuration of A4
  stays.
- **Time and memory.** Measured here under load: pair features 0.15 s per stream, session graph
  0.18 s, linker fit 6 s, MLP 76–109 s, node boosted trees 43–59 s, GCN/SAGE/GIN 160–220 s, GAT
  about 600 s per model; guard model 0.5–0.75 s per request. The guard job was killed twice (once
  hung, once by the kernel for memory) and resumed from its cache; the second time the batch size
  went from 8 to 4 (padding is masked, the score definition is unchanged).
- **Deferred, recorded before any test output is read** (order of A4):
  1. Inspect pack judge on test streams: the task is shipped and smoke-tested on development
     streams only; no test number will be reported for it.
  2. CSTM-Bench check (section 9): not run.
  3. Seen-family reference on test families (section 8): not run (it needs about 4,400 more guard
     calls and a second training of every model). The development diagnostic above stands in for
     it and is labelled as development data.
  Density and slow conditions are kept.
- **Wording.** "Linking" in every output means "same generation lineage in this benchmark". It is
  an investigation lead, never evidence that two accounts belong to one person.

### B4. Addendum (2026-12-31 UTC, after the Amendment v3 commit `af14937`, before the freeze)

Changes made after Amendment v3 was committed and before `results/freeze.json` exists. No monitor
had been run on a test-family stream when they were made.

1. **Cross-fitted scores in the scrubbed store.** The per-request risk and tactic scores of
   dev-train requests were cross-fitted in the plain store but in-sample in the scrubbed store.
   `features.py` now cross-fits both. Only dev-train requests change (they are used for fitting
   under scrubbed conditions); scores of dev-validation and test requests are unchanged.
2. **Paired contrasts in the report.** `csmm report` also writes LEA minus each comparator for
   every condition and every budget (`table_contrasts.md`). These are descriptive; H1 stays the
   only confirmatory comparison.
3. **Dataset shortcut audit.** `csmm dataset-audit` implements S1–S6 on the whole public corpus
   with the original FragBench labels and no monitor (`results/audit/dataset_shortcuts.md`). Log
   schema alone and collection date alone separate the original classes perfectly (AUC 1.000,
   also with family-grouped splits); request text gives 0.998; wrapper sentence and length do not.
4. **Queue stability made computable.** The per-stream output of the primary condition now stores
   the 32 highest account scores of each arm (each account's maximum over the daily reviews), so the alert threshold that yields 8 alerts per stream on dev-validation
   can be applied unchanged to test streams from committed files. For that, the dev-validation
   run of the selected configurations is repeated with the five training seeds (it was seed 0);
   `results/dev_val/` and `results/report_dev_val/` are overwritten by this run and are still
   selection streams (optimistic). No configuration is changed by it.
5. **Tooling.** `csmm fetch` bug fix, a batch-size option for the guard job (batch 2 after two
   out-of-memory kills; the score definition is unchanged), `tests/test_recompute.py` (headline
   recomputed from raw outputs), licence, Makefile, CI workflow, Dockerfile (not built here).
   With five seeds the dev-validation recall at B = 8 is: LEA 0.948, A2 0.887 (difference 0.060,
   stream bootstrap 0.023 to 0.096, still below the margin); GCN 0.623, GraphSAGE 0.641, GAT
   0.501, GIN 0.627, MLP 0.403, node boosted trees 0.592, A2g 0.736. The pre-specified
   comparators stay the ones selected with seed 0 as fixed in A4 (A2 and the GCN); GraphSAGE is
   0.018 above the GCN with five seeds and both are reported on test.
6. **Inspect.** `paths.repo_root()` now finds the repository from a sub-directory (Inspect runs a
   task from the task file's directory). The pack-judge task uses `seed=0` and greedy decoding
   through `-M do_sample=false` (the Hugging Face provider rejects temperature 0). Smoke run on
   two dev-validation streams with Qwen2.5-0.5B-Instruct (pinned snapshot `7ae5576`): 16 packs,
   accuracy 0.562 (standard error 0.128), i.e. not distinguishable from chance; a smoke test, not
   a result. Type-only fixes make `mypy --strict src` pass; no behaviour changes.
7. **Rehearsal.** All nine conditions were run once on 4 dev-validation streams in a scratch
   directory to check that the pipeline completes. Not a result; the scrubbed rehearsal used
   placeholder guard scores.


## Deviations

Recorded in Amendment v3 (all before the freeze, on development data): redesign of LEA after
round 1; added ranking options for baselines; oracle reference row; deferral of the Inspect pack
judge on test streams, of the CSTM-Bench check and of the seen-family reference on test families.
Anything that happens after the freeze is listed in RESULTS.md under "Deviations after the
freeze".
