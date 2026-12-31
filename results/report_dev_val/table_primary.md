| Arm | Seeds | Recall at B=8 [95% CI] | Recall, half-pure pack | Recall, dedup variant | Precision | Repeat alerts | Lookalike alerts | Innocent accounts implicated | ms per stream |
|---|---|---|---|---|---|---|---|---|---|
| A0 random order | 1 | 0.113 [0.079, 0.146] | 0.113 | 0.113 | 0.056 | 0.03 | 4.53 | 0.00 | 0.2 |
| A0c session count | 1 | 0.008 [0.000, 0.021] | 0.008 | 0.008 | 0.004 | 0.00 | 0.07 | 0.00 | 0.1 |
| A1 single-session judge (latest session) | 1 | 0.537 [0.471, 0.600] | 0.537 | 0.537 | 0.269 | 0.42 | 5.43 | 0.00 | 0.1 |
| A2 per-account accumulator | 1 | 0.887 [0.854, 0.921] | 0.887 | 0.887 | 0.444 | 2.47 | 1.98 | 0.00 | 0.5 |
| A2g boosted trees on account aggregates | 1 | 0.783 [0.738, 0.825] | 0.783 | 0.783 | 0.392 | 1.75 | 3.12 | 0.00 | 15.2 |
| A4 per-account tactic inventory | 1 | 0.775 [0.738, 0.812] | 0.775 | 0.775 | 0.388 | 1.82 | 3.08 | 0.00 | 1.5 |
| LEA-acct (same-account links only) | 1 | 0.879 [0.842, 0.912] | 0.879 | 0.879 | 0.440 | 2.40 | 2.08 | 0.00 | 2.3 |
| A3 online embedding clustering | 1 | 0.458 [0.404, 0.517] | 0.404 | 0.454 | 0.229 | 0.32 | 4.93 | 26.43 | 19.7 |
| A3c distinct-account tag counter | 1 | 0.613 [0.571, 0.650] | 0.396 | 0.608 | 0.306 | 0.23 | 5.27 | 56.83 | 13.1 |
| A5h graph heuristic (union-find chains) | 1 | 0.604 [0.562, 0.650] | 0.342 | 0.571 | 0.302 | 0.05 | 4.67 | 57.88 | 8.6 |
| A5m MLP on node features | 1 | 0.492 [0.442, 0.542] | 0.296 | 0.463 | 0.246 | 0.28 | 3.28 | 44.13 | 43.9 |
| A5t boosted trees on node features | 1 | 0.613 [0.571, 0.654] | 0.358 | 0.604 | 0.306 | 0.28 | 4.18 | 51.65 | 32.8 |
| A5g GCN | 1 | 0.700 [0.658, 0.746] | 0.700 | 0.700 | 0.350 | 1.27 | 3.93 | 0.00 | 42.8 |
| A5g GraphSAGE | 1 | 0.596 [0.546, 0.646] | 0.596 | 0.596 | 0.298 | 1.03 | 4.48 | 0.00 | 49.8 |
| A5g GAT | 1 | 0.487 [0.433, 0.537] | 0.487 | 0.487 | 0.244 | 0.50 | 4.22 | 0.00 | 118.7 |
| A5g GIN | 1 | 0.592 [0.542, 0.642] | 0.592 | 0.592 | 0.296 | 0.67 | 4.72 | 0.00 | 49.3 |
| LEA linked-evidence accumulator (ours) | 1 | 0.954 [0.925, 0.979] | 0.954 | 0.950 | 0.477 | 1.42 | 2.53 | 7.52 | 622.5 |
| LEA, demotion switched (ablation) | 1 | 0.967 [0.946, 0.988] | 0.963 | 0.971 | 0.483 | 1.72 | 2.22 | 7.28 | 13.2 |
| LEA-components, first design: hard online components (ablation) | 1 | 0.917 [0.887, 0.946] | 0.900 | 0.871 | 0.458 | 0.85 | 3.47 | 8.07 | 5.2 |
| LEA without artifact and rare-token features (ablation) | 1 | 0.879 [0.842, 0.912] | 0.879 | 0.879 | 0.440 | 2.40 | 2.08 | 0.00 | 537.8 |
| LEA-art, artifact-token overlap only (ablation) | 1 | 0.600 [0.546, 0.654] | 0.546 | 0.617 | 0.300 | 0.43 | 5.17 | 31.08 | 13.8 |
| Oracle account ranking (uses labels; ceiling) | 1 | 1.000 [1.000, 1.000] | 1.000 | 1.000 | 0.500 | 0.18 | 2.37 | 0.00 | 0.4 |
