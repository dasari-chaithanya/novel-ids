# Gate 2D Materialization Report - Task 1 (binary IDS)

- Date (UTC): 2026-10-19T16:55:10Z
- Gate 2D spec: `gate2d_specification.md` sha256 `a47ab436fd39d80c49040a9b17f1a194110512143410e51510e066fb452b99de`
- Parent Phase 1 spec sha256 `f58e96b2c5a5973a71d97f1645963d3b4320b60d4bbb5f6f5d2f0022349093be` (unchanged; the B1/B2/F.3-clause revisions live in this Gate 2D spec only)
- Parent Gate 2B materializer sha256 `32e6521ddc14787ef64a1a3ab83b65a896630aa741357bbe6103694ca0f81705` (immutable; not executed, not modified)
- Stage: materialize complete; all materialize-time gates passed.
- Verification: this materializer contains no verification stage; independent verification is performed by the separately authored gate2d_verify.py (must not import or invoke this script). Training is NOT authorized by this report.

## 1. Inputs (read-only, hash-verified)
- nsl file_id=1 `D:\AI_projects\cyber\IDS\cross_dataset\data\raw\NSL-KDD\KDDTrain+.txt` sha256 `1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95` (19109424 bytes)
- unsw file_id=1 `D:\AI_projects\cyber\IDS\cross_dataset\data\raw\UNSW-NB15\UNSW-NB15_1.csv` sha256 `7d851bbeabd27894ce39c8e78835c73341fc946652fb7743b9eff193b55eb511` (168979718 bytes)
- unsw file_id=2 `D:\AI_projects\cyber\IDS\cross_dataset\data\raw\UNSW-NB15\UNSW-NB15_2.csv` sha256 `6130ad02873cc6069ae695cf2844f2e8c2e9a9a1b7532dd82ab8f202757cacf8` (165221021 bytes)
- unsw file_id=3 `D:\AI_projects\cyber\IDS\cross_dataset\data\raw\UNSW-NB15\UNSW-NB15_3.csv` sha256 `ae990a96c3dfcd425ce2801aadb1727a34d5e0ae6d8215dbcdae60dedfaef640` (154588103 bytes)
- unsw file_id=4 `D:\AI_projects\cyber\IDS\cross_dataset\data\raw\UNSW-NB15\UNSW-NB15_4.csv` sha256 `cdf563692d51d405541dd659ddcdad9fa01f001f05fe9fc4b67f00ca12fbc96a` (97588754 bytes)

Approved read-only reference sources (re-verified at run time):
- `phase1_design_spec.md` sha256 `f58e96b2c5a5973a71d97f1645963d3b4320b60d4bbb5f6f5d2f0022349093be`
- `gate2b_materialize.py` sha256 `32e6521ddc14787ef64a1a3ab83b65a896630aa741357bbe6103694ca0f81705`
- `V2_SPECIFICATION.md` sha256 `6c7281782223965e4b92f7340a96ad7dee0d8a5e542684a6fc606ba09a5d00d4`
- `V2_SOURCE_LABEL_MAPPING.md` sha256 `3419562d6c369944be31a12b7b9d4f0d934ca387f374f036c5c0d164d9ed4228`
- `phase0_label_mapping.csv` sha256 `b8e1902425a1e733e0e04798cdd88310f0a12d7755572578e6c5fcbb271756b8`
- `phase0_schema_feasibility.md` sha256 `3bf3f658e7216be41f2052475075588231040e5d957cc5fc6179796e6434b3ca`
- `phase0_report.md` sha256 `6a4b6335d0e65ffa71050e61b86c39a0c4516b4662dbbfa3c8d53c0ea450100e`
- `STEP3_SPLIT_PREPROCESSING_REPORT.md` sha256 `114600e82e8da8bd759c7b309841ba8d7d41ebb233390d62264888db98f87734`
- `cross_dataset_pipeline.py` sha256 `c505439d484ee5377537694cf562db7ccc80c68dc8bfdaf5f51ca02864762c7d`
- `step3_preprocessing_config.json` sha256 `033362fe7eb70c160dbdde41a063eb13ee54d468202de06ca89ffb6eb308f3ce`

## 2. Stage accounting (single canonical pipeline)
- Raw pool rows: 2666020 (NSL 125973 + UNSW 2540047)
- Boundary dedup dropped 3 lines (first line of p2/p3/p4; byte-verified against previous shard last line):
  - pair [1, 2] -> dropped `unsw_2_0000001` (259 bytes)
  - pair [2, 3] -> dropped `unsw_3_0000001` (256 bytes)
  - pair [3, 4] -> dropped `unsw_4_0000001` (257 bytes)
- Binary-conflict exclusions (Policy A, owner-approved): NSL 7 groups / 14 rows; UNSW 95 groups / 287 rows; total 102 groups / 301 rows
- Effective rows: NSL 125959 + UNSW 2539757 = 2665716
- Materialize-time recount matches all Phase 5 reconciliation constants (G5 gate PASS).

## 3. Partitions (Gate 2D B2; PARTITION_SEED=42)
- Signature sha256: `2c881fad2f62c286a1d0d9760454fca7aded9707191d14c0a194e0ecde1310d0`
- Algorithm (B2; supersedes the F.3 deficit-allocation and small-group train-forcing clauses; owner-confirmed full-digest reading, spec v1.1): d = BLAKE2b-128(ASCII('42') || group_key16); r = int.from_bytes(d, 'big') % 100; r<80 -> train, 80<=r<90 -> val, r>=90 -> test. Whole groups; no minimum-size rule; excluded groups remain excluded; val and test must be non-empty with both classes.

### m1
- rows: train=100758 val=12641 test=12560 excluded=14
- train: groups=100752 rows=100758 (79.9927% of effective rows); label0=53789 label1=46969
- val: groups=12640 rows=12641 (10.0358% of effective rows); label0=6737 label1=5904
- test: groups=12558 rows=12560 (9.9715% of effective rows); label0=6810 label1=5750
- excluded: groups=7 rows=14 (label0_rows=7, label1_rows=7)

### m2
- rows: train=2031909 val=253105 test=254743 excluded=287
- train: groups=1637644 rows=2031909 (80.0041% of effective rows); label0=1773462 label1=258447
- val: groups=204735 rows=253105 (9.9657% of effective rows); label0=222041 label1=31064
- test: groups=204183 rows=254743 (10.0302% of effective rows); label0=223087 label1=31656
- excluded: groups=95 rows=287 (label0_rows=171, label1_rows=116)

### m3
- rows: train=2132667 val=265746 test=267303 excluded=301
- train: groups=1738396 rows=2132667 (80.0035% of effective rows); label0=1827251 label1=305416
- val: groups=217375 rows=265746 (9.9690% of effective rows); label0=228778 label1=36968
- test: groups=216741 rows=267303 (10.0274% of effective rows); label0=229897 label1=37406
- excluded: groups=102 rows=301 (label0_rows=178, label1_rows=123)

## 4. Labels per partition
- m1/train: normal=53789 malicious=46969
- m1/val: normal=6737 malicious=5904
- m1/test: normal=6810 malicious=5750
- m2/train: normal=1773462 malicious=258447
- m2/val: normal=222041 malicious=31064
- m2/test: normal=223087 malicious=31656
- m3/train: normal=1827251 malicious=305416
- m3/val: normal=228778 malicious=36968
- m3/test: normal=229897 malicious=37406

## 5. Fitted preprocessing (train-partition only; frozen)

### m1 (params sha256 `0b098f7c13f43566438a24632064d4af8a326f140b52a82a217af9ffc31f5b01`)
- encoding width 122 of 144 cells; pad 22 zero cells
- offsets: {"flag": 73, "numeric": 84, "proto": 0, "service": 3}
- vocabulary sizes: {"flag": 11, "protocol_type": 3, "service": 70}
- unseen occurrences (block_partition): {"flag_test": 0, "flag_train": 0, "flag_val": 0, "proto_test": 0, "proto_train": 0, "proto_val": 0, "service_test": 0, "service_train": 0, "service_val": 0}
- degenerate numeric features (constant 0.0): [3, 5, 11, 14, 16, 17]
- numeric order: log1p (if nonnegative in train) -> clip 0.1/99.9 percentiles -> min-max [0,1] (spec C.4/D.4).

### m2 (params sha256 `89d5df8eadb72d36eb00f954488c44df96f55ed681c480996e76d07cf3b2e6e9`)
- encoding width 207 of 225 cells; pad 18 zero cells
- offsets: {"indicators": 204, "numeric": 164, "proto": 0, "service": 151, "state": 135}
- vocabulary sizes: {"proto": 135, "service": 13, "state": 16}
- unseen occurrences (block_partition): {"proto_test": 0, "proto_train": 0, "proto_val": 0, "service_test": 0, "service_train": 0, "service_val": 0, "state_test": 0, "state_train": 0, "state_val": 0}
- degenerate numeric features (constant 0.0): none
- numeric order: log1p (if nonnegative in train) -> clip 0.1/99.9 percentiles -> min-max [0,1] (spec C.4/D.4).

### m3 (params sha256 `410ef064def7fb181c68aebcd814f6254cca51d10c1bd15ba1ad4bbb6233ebc1`)
- service vocabulary size 79 (full retention; B1 supersedes the Gate 2B cap 64)
- service policy: codes 0=unknown, 1=missing('<missing>'), 2..K+1 known values sorted ascending; feature x = code/(K+1) with K+1 = 80
- service routing (known/missing/unknown): {"nsl": {"test": {"known": 12560, "missing": 0, "unknown": 0}, "total": {"known": 125959, "missing": 0, "unknown": 0}, "train": {"known": 100758, "missing": 0, "unknown": 0}, "val": {"known": 12641, "missing": 0, "unknown": 0}}, "unsw": {"test": {"known": 254743, "missing": 0, "unknown": 0}, "total": {"known": 2539757, "missing": 0, "unknown": 0}, "train": {"known": 2031909, "missing": 0, "unknown": 0}, "val": {"known": 253105, "missing": 0, "unknown": 0}}}
- log1p columns (feature index): [0, 1, 2, 4, 5, 6, 9, 10]
- columns: flow_duration, src_bytes, dst_bytes, protocol, src_byte_rate, dst_byte_rate, total_bytes, src_byte_ratio, dst_byte_ratio, src_packets, dst_packets, service
- stored per spec E.3: X (N,12) float32 + M (N,12) uint8 + y + row_id + ds; grid tensorization (9x9, two-channel for B2) is a training-time step.
- order: service column affine code/(K+1); other columns clip -> log1p -> min-max; X=0 where M=0 -> float32 (approved Config C with the B1 service exception).

## 6. Warnings and recorded decisions
- B2-HOLDOUT: nsl val groups=12640 rows=12641 (groups<30: 12640 / 12641 rows); test groups=12558 rows=12560 (groups<30: 12558 / 12560 rows); small groups are no longer forced to train (F.3 clause superseded).
- B2-HOLDOUT: unsw val groups=204735 rows=253105 (groups<30: 204721 / 252487 rows); test groups=204183 rows=254743 (groups<30: 204162 / 253779 rows); small groups are no longer forced to train (F.3 clause superseded).
- B2-POLICY: group-disjoint hash-modulo (owner-confirmed full-digest reading, spec v1.1); r=int.from_bytes(BLAKE2b-128(ASCII('42')||key16),'big')%100; r<80 train, 80<=r<90 val, r>=90 test; whole groups; no minimum-size rule; measured shares recorded in stage_counts.
- SMALL-GROUPS (informational): 2172435 groups / 2658059 eligible rows have <30 rows; no forcing; composition measured.
- DEGENERATE: m1 numeric index 3 (raw col 6) has zero train range; mapped to constant 0.0 and flagged.
- DEGENERATE: m1 numeric index 5 (raw col 8) has zero train range; mapped to constant 0.0 and flagged.
- DEGENERATE: m1 numeric index 11 (raw col 14) has zero train range; mapped to constant 0.0 and flagged.
- DEGENERATE: m1 numeric index 14 (raw col 17) has zero train range; mapped to constant 0.0 and flagged.
- DEGENERATE: m1 numeric index 16 (raw col 19) has zero train range; mapped to constant 0.0 and flagged.
- DEGENERATE: m1 numeric index 17 (raw col 20) has zero train range; mapped to constant 0.0 and flagged.
- B1-M3-SERVICE: full-retention vocabulary K=79 (cap removed); codes 0=unknown, 1=missing('<missing>'), 2..K+1 known; feature = code/(K+1); routing counts recorded (no silent fallback).
- DOC-VARIANCE (non-blocking): STEP3 report / pipeline source use V1-style label taxonomy placements; approved V2_SOURCE_LABEL_MAPPING.md governs; binary target insensitive.
- ORDER-VARIANCE (recorded): M1/M2 numeric order log1p->clip->minmax (spec C.4/D.4); M3 order clip->log1p->minmax (approved Config C); each implemented as specified for its model.
- M2 DECISION (recorded): clip percentiles and min-max statistics computed on median-imputed training columns (frozen train-fit).
- SEALED: internal test partitions created once; no stage loads their contents; verify checks sha256 and npy headers only.

## 7. Safeguards
- Protected web-app directory: not entered, enumerated, or read.
- External test file (KDD family test split): never accessed.
- Sealed V2 artifacts and checkpoints: not accessed; no .pt/.pth/.joblib loaded; no training or GPU use in this stage.
- Internal test partitions: created once; no stage loads their contents; the independent verifier checks file sha256 and npy headers only.
- Raw inputs: read-only; hash-verified before use.
- Parent artifacts (Phase 1 spec, Gate 2B materializer and outputs): read-only; hashes re-verified.

## 8. Next step
- Run the independent verifier gate2d_verify.py (separately authored; no import of this materializer). No training, evaluation, checkpointing, or threshold tuning is authorized at any point in Gate 2D.
