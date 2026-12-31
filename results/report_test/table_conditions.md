| Arm | k1 | k2 | k4 | kn | k4_scrub | kn_scrub_stress | k4_density_half | k4_density_double | k4_slow |
|---|---|---|---|---|---|---|---|---|---|
| A0 random order | 0.030 | 0.046 | 0.099 | 0.203 | 0.099 | 0.209 | 0.134 | 0.065 | 0.102 |
| A0c session count | 0.400 | 0.055 | 0.015 | 0.000 | 0.015 | 0.000 | 0.018 | 0.020 | 0.020 |
| A1 single-session judge (latest session) | 0.052 | 0.098 | 0.152 | 0.250 | 0.185 | 0.357 | 0.240 | 0.062 | 0.190 |
| A2 per-account accumulator | 1.000 | 0.938 | 0.585 | 0.003 | 0.637 | 0.005 | 0.585 | 0.583 | 0.630 |
| A2g boosted trees on account aggregates | 1.000 | 0.958 | 0.570 | 0.017 | 0.061 | 0.012 | 0.570 | 0.569 | 0.625 |
| A4 per-account tactic inventory | 0.963 | 0.823 | 0.585 | 0.003 | 0.620 | 0.013 | 0.588 | 0.585 | 0.600 |
| LEA-acct (same-account links only) | 1.000 | 0.930 | 0.608 | 0.003 | 0.105 | 0.000 | 0.608 | 0.608 | 0.655 |
| A3 online embedding clustering | 1.000 | 0.877 | 0.480 | 0.083 | 0.233 | 0.040 | 0.445 | 0.440 | 0.492 |
| A3c distinct-account tag counter | 0.955 | 0.868 | 0.802 | 0.290 | 0.077 | 0.000 | 0.875 | 0.667 | 0.802 |
| A5h graph heuristic (union-find chains) | 0.922 | 0.855 | 0.770 | 0.195 | 0.482 | 0.035 | 0.735 | 0.728 | 0.735 |
| A5m MLP on node features | 0.975 | 0.858 | 0.405 | 0.090 | 0.142 | 0.043 | 0.409 | 0.413 | 0.433 |
| A5t boosted trees on node features | 0.999 | 0.946 | 0.483 | 0.068 | 0.104 | 0.006 | 0.446 | 0.528 | 0.453 |
| A5g GCN | 0.986 | 0.882 | 0.582 | 0.328 | 0.267 | 0.289 | 0.608 | 0.569 | 0.604 |
| A5g GraphSAGE | 0.998 | 0.903 | 0.614 | 0.201 | 0.116 | 0.094 | 0.615 | 0.606 | 0.663 |
| A5g GAT | 0.936 | 0.743 | 0.451 | 0.175 | 0.105 | 0.052 | 0.456 | 0.434 | 0.477 |
| A5g GIN | 0.968 | 0.785 | 0.560 | 0.184 | 0.183 | 0.101 | 0.560 | 0.537 | 0.603 |
| LEA linked-evidence accumulator (ours) | 0.995 | 0.971 | 0.958 | 0.679 | 0.307 | 0.005 | 0.968 | 0.940 | 0.918 |
| LEA, demotion switched (ablation) | 0.998 | 0.965 | 0.958 | 0.679 | 0.307 | 0.005 | 0.967 | 0.940 | 0.917 |
| LEA-components, first design: hard online components (ablation) | 0.973 | 0.902 | 0.878 | 0.703 | 0.500 | 0.013 | 0.922 | 0.793 | 0.930 |
| LEA without artifact and rare-token features (ablation) | 1.000 | 0.930 | 0.607 | 0.003 | 0.104 | 0.000 | 0.607 | 0.607 | 0.655 |
| LEA-art, artifact-token overlap only (ablation) | 0.848 | 0.757 | 0.637 | 0.273 | 0.212 | 0.000 | 0.755 | 0.497 | 0.703 |
| Oracle account ranking (uses labels; ceiling) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
