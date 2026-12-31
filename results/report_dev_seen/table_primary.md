| Arm | Seeds | Recall at B=8 [95% CI] | Recall, half-pure pack | Recall, dedup variant | Precision | Repeat alerts | Lookalike alerts | Non-anchor-actor account appearances (dedup. within pack) | ms per stream |
|---|---|---|---|---|---|---|---|---|---|
| A0 random order | 1 | 0.154 [0.113, 0.200] | 0.154 | 0.154 | 0.077 | 0.03 | 4.58 | 0.00 | 0.2 |
| A0c session count | 1 | 0.004 [0.000, 0.013] | 0.004 | 0.004 | 0.002 | 0.00 | 0.08 | 0.00 | 0.1 |
| A1 single-session judge (latest session) | 1 | 0.225 [0.188, 0.263] | 0.225 | 0.225 | 0.113 | 0.25 | 6.85 | 0.00 | 0.1 |
| A2 per-account accumulator | 1 | 0.617 [0.571, 0.662] | 0.617 | 0.617 | 0.308 | 1.18 | 4.35 | 0.00 | 0.6 |
| A2g boosted trees on account aggregates | 1 | 0.579 [0.542, 0.617] | 0.579 | 0.579 | 0.290 | 2.38 | 3.30 | 0.00 | 16.0 |
| A4 per-account tactic inventory | 1 | 0.504 [0.454, 0.558] | 0.504 | 0.504 | 0.252 | 1.12 | 4.87 | 0.00 | 1.8 |
| LEA-acct (same-account links only) | 1 | 0.633 [0.588, 0.683] | 0.633 | 0.633 | 0.317 | 1.22 | 4.25 | 0.00 | 2.7 |
| A3 online embedding clustering | 1 | 0.412 [0.358, 0.467] | 0.121 | 0.412 | 0.206 | 0.62 | 5.22 | 35.57 | 23.7 |
| A3c distinct-account tag counter | 1 | 0.613 [0.558, 0.667] | 0.279 | 0.613 | 0.306 | 0.60 | 4.73 | 58.93 | 17.1 |
| A5h graph heuristic (union-find chains) | 1 | 0.483 [0.433, 0.533] | 0.204 | 0.512 | 0.242 | 0.67 | 3.52 | 53.85 | 11.3 |
| A5m MLP on node features | 1 | 0.750 [0.708, 0.787] | 0.400 | 0.792 | 0.375 | 1.82 | 3.18 | 56.80 | 60.2 |
| A5t boosted trees on node features | 1 | 0.754 [0.704, 0.804] | 0.300 | 0.750 | 0.377 | 0.92 | 4.03 | 60.93 | 43.3 |
| A5g GCN | 1 | 0.721 [0.679, 0.762] | 0.721 | 0.721 | 0.360 | 3.12 | 2.00 | 0.00 | 60.1 |
| A5g GraphSAGE | 1 | 0.721 [0.683, 0.758] | 0.721 | 0.721 | 0.360 | 3.12 | 2.00 | 0.00 | 73.2 |
| A5g GAT | 1 | 0.746 [0.704, 0.787] | 0.746 | 0.746 | 0.373 | 3.35 | 1.67 | 0.00 | 178.1 |
| A5g GIN | 1 | 0.704 [0.662, 0.746] | 0.704 | 0.704 | 0.352 | 3.02 | 2.17 | 0.00 | 72.0 |
| LEA linked-evidence accumulator (ours) | 1 | 0.742 [0.692, 0.792] | 0.733 | 0.767 | 0.371 | 1.10 | 3.57 | 11.70 | 915.0 |
| LEA, demotion switched (ablation) | 1 | 0.733 [0.683, 0.783] | 0.725 | 0.754 | 0.367 | 1.45 | 3.28 | 11.83 | 17.5 |
| LEA-components, first design: hard online components (ablation) | 1 | 0.575 [0.517, 0.633] | 0.575 | 0.583 | 0.287 | 0.88 | 4.80 | 11.00 | 6.4 |
| LEA without artifact and rare-token features (ablation) | 1 | 0.633 [0.588, 0.683] | 0.633 | 0.633 | 0.317 | 1.22 | 4.25 | 0.00 | 799.9 |
| LEA-art, artifact-token overlap only (ablation) | 1 | 0.388 [0.338, 0.438] | 0.275 | 0.450 | 0.194 | 0.37 | 6.08 | 37.23 | 18.2 |
| Oracle account ranking (uses labels; ceiling) | 1 | 0.996 [0.988, 1.000] | 0.996 | 0.996 | 0.498 | 0.07 | 2.35 | 0.00 | 0.5 |
