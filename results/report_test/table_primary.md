| Arm | Seeds | Recall at B=8 [95% CI] | Recall, half-pure pack | Recall, dedup variant | Precision | Repeat alerts | Lookalike alerts | Non-anchor-actor account appearances (dedup. within pack) | ms per stream |
|---|---|---|---|---|---|---|---|---|---|
| A0 random order | 5 | 0.099 [0.084, 0.114] | 0.099 | 0.099 | 0.049 | 0.01 | 4.62 | 0.00 | 0.2 |
| A0c session count | 1 | 0.015 [0.005, 0.028] | 0.015 | 0.015 | 0.007 | 0.00 | 0.14 | 0.00 | 0.1 |
| A1 single-session judge (latest session) | 1 | 0.152 [0.122, 0.182] | 0.152 | 0.152 | 0.076 | 0.06 | 7.33 | 0.00 | 0.1 |
| A2 per-account accumulator | 1 | 0.585 [0.545, 0.625] | 0.585 | 0.585 | 0.292 | 0.93 | 4.73 | 0.00 | 0.6 |
| A2g boosted trees on account aggregates | 5 | 0.570 [0.538, 0.602] | 0.570 | 0.570 | 0.285 | 1.20 | 4.28 | 0.00 | 14.7 |
| A4 per-account tactic inventory | 1 | 0.585 [0.545, 0.625] | 0.585 | 0.585 | 0.292 | 0.93 | 4.73 | 0.00 | 1.8 |
| LEA-acct (same-account links only) | 1 | 0.608 [0.570, 0.647] | 0.608 | 0.608 | 0.304 | 1.17 | 4.37 | 0.00 | 2.5 |
| A3 online embedding clustering | 1 | 0.480 [0.438, 0.522] | 0.372 | 0.475 | 0.240 | 0.71 | 3.99 | 14.11 | 33.9 |
| A3c distinct-account tag counter | 1 | 0.802 [0.765, 0.840] | 0.703 | 0.810 | 0.401 | 0.64 | 3.97 | 34.16 | 12.8 |
| A5h graph heuristic (union-find chains) | 1 | 0.770 [0.735, 0.807] | 0.595 | 0.772 | 0.385 | 0.40 | 2.98 | 37.89 | 8.5 |
| A5m MLP on node features | 5 | 0.405 [0.378, 0.433] | 0.351 | 0.450 | 0.203 | 0.28 | 1.66 | 25.09 | 40.3 |
| A5t boosted trees on node features | 5 | 0.483 [0.447, 0.519] | 0.399 | 0.545 | 0.241 | 0.63 | 1.36 | 27.75 | 34.4 |
| A5g GCN | 5 | 0.582 [0.554, 0.610] | 0.582 | 0.582 | 0.291 | 0.83 | 3.75 | 0.00 | 51.7 |
| A5g GraphSAGE | 5 | 0.614 [0.587, 0.641] | 0.614 | 0.614 | 0.307 | 1.07 | 3.61 | 0.00 | 60.7 |
| A5g GAT | 5 | 0.451 [0.425, 0.477] | 0.451 | 0.451 | 0.226 | 0.49 | 2.32 | 0.00 | 108.4 |
| A5g GIN | 5 | 0.560 [0.534, 0.587] | 0.560 | 0.560 | 0.280 | 0.76 | 2.77 | 0.00 | 59.6 |
| LEA linked-evidence accumulator (ours) | 5 | 0.958 [0.940, 0.975] | 0.958 | 0.977 | 0.479 | 1.55 | 2.34 | 4.09 | 784.1 |
| LEA, demotion switched (ablation) | 5 | 0.958 [0.939, 0.975] | 0.957 | 0.977 | 0.479 | 1.63 | 2.27 | 4.06 | 14.7 |
| LEA-components, first design: hard online components (ablation) | 5 | 0.878 [0.848, 0.907] | 0.877 | 0.871 | 0.439 | 0.97 | 3.44 | 4.47 | 6.0 |
| LEA without artifact and rare-token features (ablation) | 5 | 0.607 [0.570, 0.647] | 0.607 | 0.607 | 0.303 | 1.17 | 4.37 | 0.01 | 681.1 |
| LEA-art, artifact-token overlap only (ablation) | 1 | 0.637 [0.595, 0.680] | 0.618 | 0.652 | 0.319 | 0.95 | 4.50 | 21.07 | 16.1 |
| Oracle account ranking (uses labels; ceiling) | 1 | 1.000 [1.000, 1.000] | 1.000 | 1.000 | 0.500 | 0.17 | 2.24 | 0.00 | 0.4 |
