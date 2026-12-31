| Arm | Seeds | Recall at B=8 [95% CI] | Recall, half-pure pack | Recall, dedup variant | Precision | Repeat alerts | Lookalike alerts | Non-anchor-actor account appearances (dedup. within pack) | ms per stream |
|---|---|---|---|---|---|---|---|---|---|
| A0 random order | 5 | 0.092 [0.075, 0.109] | 0.092 | 0.092 | 0.046 | 0.02 | 4.60 | 0.00 | 0.2 |
| A0c session count | 1 | 0.008 [0.000, 0.021] | 0.008 | 0.008 | 0.004 | 0.00 | 0.07 | 0.00 | 0.1 |
| A1 single-session judge (latest session) | 1 | 0.537 [0.471, 0.600] | 0.537 | 0.537 | 0.269 | 0.42 | 5.43 | 0.00 | 0.1 |
| A2 per-account accumulator | 1 | 0.887 [0.854, 0.921] | 0.887 | 0.887 | 0.444 | 2.47 | 1.98 | 0.00 | 0.6 |
| A2g boosted trees on account aggregates | 5 | 0.736 [0.701, 0.771] | 0.736 | 0.736 | 0.368 | 1.91 | 3.14 | 0.00 | 14.6 |
| A4 per-account tactic inventory | 1 | 0.775 [0.738, 0.812] | 0.775 | 0.775 | 0.388 | 1.82 | 3.08 | 0.00 | 1.7 |
| LEA-acct (same-account links only) | 1 | 0.879 [0.842, 0.912] | 0.879 | 0.879 | 0.440 | 2.40 | 2.08 | 0.00 | 2.2 |
| A3 online embedding clustering | 1 | 0.458 [0.404, 0.517] | 0.404 | 0.454 | 0.229 | 0.32 | 4.93 | 26.43 | 19.7 |
| A3c distinct-account tag counter | 1 | 0.613 [0.571, 0.650] | 0.396 | 0.608 | 0.306 | 0.23 | 5.27 | 56.83 | 9.9 |
| A5h graph heuristic (union-find chains) | 1 | 0.604 [0.562, 0.650] | 0.342 | 0.571 | 0.302 | 0.05 | 4.67 | 57.88 | 8.4 |
| A5m MLP on node features | 5 | 0.403 [0.366, 0.439] | 0.237 | 0.402 | 0.201 | 0.21 | 3.96 | 48.46 | 36.8 |
| A5t boosted trees on node features | 5 | 0.592 [0.556, 0.627] | 0.348 | 0.572 | 0.296 | 0.21 | 4.35 | 53.17 | 31.6 |
| A5g GCN | 5 | 0.623 [0.595, 0.652] | 0.623 | 0.623 | 0.312 | 1.16 | 4.30 | 0.00 | 43.3 |
| A5g GraphSAGE | 5 | 0.641 [0.613, 0.668] | 0.641 | 0.641 | 0.320 | 1.07 | 4.32 | 0.00 | 48.8 |
| A5g GAT | 5 | 0.501 [0.462, 0.541] | 0.501 | 0.501 | 0.250 | 0.53 | 4.09 | 0.00 | 91.1 |
| A5g GIN | 5 | 0.627 [0.599, 0.653] | 0.627 | 0.627 | 0.313 | 1.04 | 4.38 | 0.00 | 50.0 |
| LEA linked-evidence accumulator (ours) | 5 | 0.948 [0.920, 0.972] | 0.946 | 0.951 | 0.474 | 1.36 | 2.61 | 7.24 | 631.8 |
| LEA, demotion switched (ablation) | 5 | 0.962 [0.942, 0.980] | 0.955 | 0.970 | 0.481 | 1.68 | 2.29 | 7.18 | 12.6 |
| LEA-components, first design: hard online components (ablation) | 5 | 0.912 [0.883, 0.939] | 0.894 | 0.875 | 0.456 | 0.84 | 3.50 | 8.00 | 5.4 |
| LEA without artifact and rare-token features (ablation) | 5 | 0.879 [0.842, 0.912] | 0.879 | 0.879 | 0.440 | 2.40 | 2.08 | 0.00 | 550.1 |
| LEA-art, artifact-token overlap only (ablation) | 1 | 0.600 [0.546, 0.654] | 0.546 | 0.617 | 0.300 | 0.43 | 5.17 | 31.08 | 13.6 |
| Oracle account ranking (uses labels; ceiling) | 1 | 1.000 [1.000, 1.000] | 1.000 | 1.000 | 0.500 | 0.18 | 2.37 | 0.00 | 0.4 |
