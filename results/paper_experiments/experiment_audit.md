# IDS-MTran paper experiments: audit record

Generated 2026-10-29 00:57:48 by `src/paper_experiments.py`. Outputs live only in `runs/paper_experiments/`;
existing baselines, model runs and reports are read, never modified.

## Environment and data versions
- Python 3.10.11, Windows-10-10.0.26300-SP0; libraries {"numpy": "1.26.4", "sklearn": "1.4.2", "xgboost": "3.2.0"}
- Gate 2D r2 partitions (SHA-256 checked against the manifest on every load):
  - `M1_train`: 100,758 rows, 144 cells, data `f16a9104805f…`, labels `593c312fe4b5…`
  - `M1_val`: 12,641 rows, 144 cells, data `9f059c0ae4c4…`, labels `71eb8e36c127…`
  - `M2_train`: 2,031,909 rows, 225 cells, data `8b0b71bb72af…`, labels `2b8fe83fc571…`
  - `M2_val`: 253,105 rows, 225 cells, data `2f9a84d258d1…`, labels `6b18b7a613bf…`
  - `M3_train`: 2,132,667 rows, 12 cells, data `667c815b070b…`, labels `b733fa199c3f…`
  - `M3_val`: 265,746 rows, 12 cells, data `2acf0130dc7a…`, labels `287a3bb80103…`
- Sealed tests: checked by SHA-256 only in preflight; read only by Stages 3 and 5, once per new configuration.
- KDDTest+: `D:\AI_projects\cyber\IDS\cross_dataset\data\raw\NSL-KDD\KDDTest+.txt`, SHA-256 `fa46b0935342616aa83b7c2578db355b6a7aaabbc492248172c7a1e8b7ab8f84`, 22544 rows,
  encoded with the web console's Gate 2D port (tensor parity on validation: PASS).
- Preflight: PASS

## Protocols
1. **Leakage study**: train+val rows pooled (sealed test excluded); 3 re-splits (seeds [101, 102, 103]) into 80/10/10 development
   train / val / dev-test, either by row (random) or by identical model input (duplicate-safe: every exact-duplicate input stays
   in one part). XGBoost with the fixed baseline settings, early stopping on the development val part. Overlap = share of
   dev-test rows whose exact input also appears in development train. The Gate 2D conflict-group exclusion already applies to
   the pool.
2. **Conflict analysis** (diagnostic, validation only): an input is conflicting if it carries more than one 6-class label
   across train+val. Frozen seed-42 XGBoost and IDS-MTran Task 2 are scored on all / clean / conflicting validation rows; a
   diagnostic XGBoost is retrained without conflicting groups. M2 (native 47 fields) vs M3 (12 harmonised features) is
   compared row for row on UNSW validation rows. Headline results remain the full-data ones.
3. **Tree seeds**: XGBoost and random forest, seeds [42, 43, 44, 45, 46] (42 = existing `runs/baselines`), fixed hyperparameters,
   natural prevalence, every seed evaluated once on the sealed test and all reported (mean ± sample std).
4. **KDDTest+**: frozen M1 models (IDS-MTran seeds 42-46, XGBoost and random forest seeds 42-46, logistic regression seed 42),
   both tasks, on the official file unchanged; duplicate relationships with KDDTrain+ reported, plus a separate unseen-input subset.
5. **Matched sampler**: M3 Task 1 trees trained with sample weights that give each (source × label) stratum 25% of the total
   weight, the expectation of the equal25 sampler used by IDS-MTran B1/B2. The converse (IDS-MTran with natural sampling) is a
   GPU run left as a declared follow-up.

## Units finished
- leakage units: 36
- conflict analyses: 2
- tree seed runs: 48
- KDDTest+ evaluations: 32
- matched-sampler runs: 10

## Stage timing (from the log)
- 2026-10-28 23:35:35  PREFLIGHT: input checks (no training)
- 2026-10-28 23:35:45  PREFLIGHT PASS  -> C:\IDS_task1_binary\ids_v2_framework\runs\paper_experiments\preflight.json
- 2026-10-28 23:37:01  PREFLIGHT: input checks (no training)
- 2026-10-28 23:37:11  PREFLIGHT PASS  -> C:\IDS_task1_binary\ids_v2_framework\runs\paper_experiments\preflight.json
- 2026-10-28 23:37:11  STAGE 1: random vs duplicate-safe split (train+val rows only; sealed test not read)
- 2026-10-29 00:10:43  STAGE 2: identical-input conflict analysis (validation rows only; diagnostic)
- 2026-10-29 00:16:31  STAGE 3: XGBoost + random forest, seeds 43-46 (seed 42 reused from runs/baselines)
- 2026-10-29 00:53:38  STAGE 4: frozen M1 models on the official KDDTest+
- 2026-10-29 00:54:10  STAGE 5: M3 binary trees with the equal25 stratum balance (sample weights)
- 2026-10-29 00:57:46  REPORT: tables from finished units

## Limitations
- Tree hyperparameters are fixed defaults, not tuned; IDS-MTran's recipe was tuned on M2 validation.
- Equal25 sample weighting matches the sampler's class balance in expectation, not its batch-level sampling.
- The leakage study uses re-splits of train+val, so its absolute numbers are not the sealed-test numbers.
- KDDTest+ contains attack types absent from KDDTrain+; they are mapped to the V2 families as specified.
