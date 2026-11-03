# Paper experiments part 3: audit

Generated 2026-10-31 22:40:57. Rules: see the module docstring of src/paper_extra.py.

## McNemar (exact, paired rows, per seed; Holm over the 5 seeds)

| Task | Split | Comparison | Seeds where IDS-MTran has more wins | Seeds significant (Holm p<0.05) |
|---|---|---|---|---|
| 1 | internal_test | IDS-MTran vs cnn | 1/5 | 0/5 |
| 1 | internal_test | IDS-MTran vs mlp | 2/5 | 0/5 |
| 1 | internal_test | IDS-MTran vs xgb | 0/5 | 5/5 |
| 1 | kddtest | IDS-MTran vs cnn | 2/5 | 5/5 |
| 1 | kddtest | IDS-MTran vs mlp | 3/5 | 5/5 |
| 1 | kddtest | IDS-MTran vs xgb | 3/5 | 4/5 |
| 2 | internal_test | IDS-MTran vs cnn | 0/5 | 3/5 |
| 2 | internal_test | IDS-MTran vs mlp | 2/5 | 0/5 |
| 2 | internal_test | IDS-MTran vs xgb | 0/5 | 5/5 |
| 2 | kddtest | IDS-MTran vs cnn | 2/5 | 4/5 |
| 2 | kddtest | IDS-MTran vs mlp | 5/5 | 5/5 |
| 2 | kddtest | IDS-MTran vs xgb | 2/5 | 4/5 |

Re-scoring consistency (stored one-time macro-F1 vs re-computed from frozen checkpoint): task1 s42 full 0.998316=0.998316, task1 s42 xgb 0.99984=0.999840, task1 s43 full 0.998396=0.998396, task1 s43 xgb 0.99984=0.999840, task1 s44 full 0.997995=0.997995, task1 s44 xgb 0.99984=0.999840, task1 s45 full 0.997433=0.997433, task1 s45 xgb 0.99984=0.999840, task1 s46 full 0.997995=0.997995, task1 s46 xgb 0.99984=0.999840, task2 s42 full 0.980567=0.980567, task2 s42 xgb 0.998606=0.998606, task2 s43 full 0.966445=0.966445, task2 s43 xgb 0.998606=0.998606, task2 s44 full 0.979311=0.979311, task2 s44 xgb 0.998606=0.998606, task2 s45 full 0.972385=0.972385, task2 s45 xgb 0.998606=0.998606, task2 s46 full 0.978565=0.978565, task2 s46 xgb 0.998606=0.998606

## Efficiency

Hardware: {'gpu': 'NVIDIA GeForce RTX 3050 Laptop GPU', 'cpu_threads': 10, 'platform': 'Windows-10-10.0.26300-SP0', 'torch': '2.3.0+cu121'}. GPU: BF16 autocast, batch 1024 (as in evaluation). CPU: FP32, batch 1024. Latency: one flow per call, median of 300 calls after 30 warm-up calls. Laptop GPU; absolute numbers are indicative, ratios matter.

See efficiency.csv.

## KDDTest+ breakdown

3,750 of 12,833 attack rows are attack types absent from KDDTrain+ (17 types: {'apache2': 737, 'httptunnel': 133, 'mailbomb': 293, 'mscan': 996, 'named': 17, 'processtable': 685, 'ps': 15, 'saint': 319, 'sendmail': 14, 'snmpgetattack': 178, 'snmpguess': 331, 'sqlattack': 2, 'udpstorm': 2, 'worm': 2, 'xlock': 9, 'xsnoop': 4, 'xterm': 13}). Unseen rows per class: {'DoS/DDoS': 1719, 'Recon': 1315, 'Exploits': 716}.
Detection = predicted as any attack. See kddtest_breakdown.csv.

## Cross-dataset transfer (Task 1, 12 shared features)

| Direction | Algo | In-domain macro-F1 | Cross-domain macro-F1 |
|---|---|---|---|
| nsl->unsw | xgb | 0.985 ± 0.0 | 0.5046 ± 0.0436 |
| nsl->unsw | rf | 0.9849 ± 0.0 | 0.4729 ± 0.0111 |
| unsw->nsl | xgb | 0.9816 ± 0.0002 | 0.3329 ± 0.0107 |
| unsw->nsl | rf | 0.9821 ± 0.0001 | 0.3808 ± 0.0534 |

## Class-balanced XGBoost, Task 2 (paired with natural-prevalence XGBoost, same seed)

| Model | Balanced | Natural | Paired diff (95% CI) |
|---|---|---|---|
| M2 | 0.6631 | 0.6779 | -0.0147 ± 0.0015 |
| M3 | 0.7059 | 0.7380 | -0.0321 ± 0.0010 |

Per-class F1 in balanced.csv.
