# Gate 2D Specification - Task 1 Binary Materialization (Revised)

- Spec version: `gate2d-v1.1`
- Authored (UTC): v1.0 `2026-10-19T16:43:22Z`; v1.1 revised `2026-10-19T16:51:29Z`
- Workspace (run r2): `C:\IDS_task1_binary\phase2_gate2d_materialized_r2\`
- Revision (v1.1): B2 formula corrected to the owner-confirmed full-digest
  reading (section 4.2); v1.0 run outputs remain archived unmodified in
  `C:\IDS_task1_binary\phase2_gate2d_materialized\` as superseded evidence
  (section 10).
- Authority: Gate 2D directive (owner-approved B1/B2/B3 decisions), 2026-10-19.
- Scope: specification, materialization, and independent verification only.
  Training, evaluation, checkpointing, and threshold tuning are NOT authorized.
- This specification supersedes only the explicitly listed Gate 2B policy
  decisions (section 5). All other frozen Phase 1 requirements remain in force.

## 1. Parent artifacts (pinned; immutable; re-verified fail-closed at run time)

| Parent | Path | SHA-256 |
|---|---|---|
| Phase 1 design spec (frozen; not modified) | `C:\IDS_task1_binary\phase1_design_20261019\phase1_design_spec.md` | `f58e96b2c5a5973a71d97f1645963d3b4320b60d4bbb5f6f5d2f0022349093be` |
| Gate 2B materializer (frozen; not executed by Gate 2D) | `C:\IDS_task1_binary\phase2_materialization_20261019\gate2b_materialize.py` | `32e6521ddc14787ef64a1a3ab83b65a896630aa741357bbe6103694ca0f81705` |
| Gate 2B evidence directory (immutable) | `C:\IDS_task1_binary\phase2_materialization_20261019\` | recorded by its own `sha256.txt` (15 entries) |

Approved read-only sources (same list as Gate 2B; re-verified at run time):
`V2_SPECIFICATION.md` `6c7281782223965e4b92f7340a96ad7dee0d8a5e542684a6fc606ba09a5d00d4`;
`V2_SOURCE_LABEL_MAPPING.md` `3419562d6c369944be31a12b7b9d4f0d934ca387f374f036c5c0d164d9ed4228`;
`phase0_label_mapping.csv` `b8e1902425a1e733e0e04798cdd88310f0a12d7755572578e6c5fcbb271756b8`;
`phase0_schema_feasibility.md` `3bf3f658e7216be41f2052475075588231040e5d957cc5fc6179796e6434b3ca`;
`phase0_report.md` `6a4b6335d0e65ffa71050e61b86c39a0c4516b4662dbbfa3c8d53c0ea450100e`;
`STEP3_SPLIT_PREPROCESSING_REPORT.md` `114600e82e8da8bd759c7b309841ba8d7d41ebb233390d62264888db98f87734`;
`cross_dataset_pipeline.py` `c505439d484ee5377537694cf562db7ccc80c68dc8bfdaf5f51ca02864762c7d`;
`step3_preprocessing_config.json` `033362fe7eb70c160dbdde41a063eb13ee54d468202de06ca89ffb6eb308f3ce`.

Raw inputs (read-only; pinned in the materializer and re-hashed):
`KDDTrain+.txt` `1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95` (19,109,424 B);
`UNSW-NB15_1.csv` `7d851bbeabd27894ce39c8e78835c73341fc946652fb7743b9eff193b55eb511` (168,979,718 B);
`UNSW-NB15_2.csv` `6130ad02873cc6069ae695cf2844f2e8c2e9a9a1b7532dd82ab8f202757cacf8` (165,221,021 B);
`UNSW-NB15_3.csv` `ae990a96c3dfcd425ce2801aadb1727a34d5e0ae6d8215dbcdae60dedfaef640` (154,588,103 B);
`UNSW-NB15_4.csv` `cdf563692d51d405541dd659ddcdad9fa01f001f05fe9fc4b67f00ca12fbc96a` (97,588,754 B).

## 2. Gate 2C findings that motivate this revision

Gate 2C (read-only audit of the frozen Gate 2B outputs) verified: NSL 125,973
rows / 125,957 groups / 7 binary-conflict groups (14 rows) / 125,950 eligible
groups (125,959 rows); UNSW 2,540,044 post-boundary rows / 2,046,657 groups /
95 conflict groups (287 rows) / 2,539,757 effective rows; 102 excluded groups
(301 rows); registry cross-check zero mismatches (2,172,614 groups).

- **B1 blocker (M3 vocabulary, unauthorized cap and silent fallback).** The
  Gate 2B implementation applied `M3_SERVICE_VOCAB_CAP = 64` (origin:
  `cross_dataset_pipeline.py` `uniq[:64]`), which is not authorized by the
  frozen spec. Pooled train had 79 distinct service values (70 NSL + 13 UNSW,
  4 overlap); 15 values were dropped (ssh, ssl, sunrpc, supdup, systat, telnet,
  tftp_u, tim_i, time, urh_i, urp_i, uucp, uucp_path, vmnet, whois) and 55,422
  train rows were silently routed to code 0 with no unseen counter (NSL 8,120;
  UNSW 47,302 = ssh 47,160 + ssl 142). Val/test fallback rows: 0.
- **B2 blocker (F.3 ambiguity).** The F.3 text ("deficit allocation" plus a
  small-group train-forcing sentence) is ambiguous. Under the literal
  small-group reading, M1 val/test were empty (all NSL groups < 30 rows; 19-row
  group at most); M2/M3 holdouts existed only because UNSW contains 179 groups
  with >= 30 rows. An alternate reading produced 0 val/test rows for M2/M3.
  The ambiguity must not recur.
- **B3 discrepancy (audit brief vs spec).** The audit brief referred to a
  "10x10" M2 tensor; the authoritative frozen spec defines a 15x15 grid
  (225 cells). The spec governs; Gate 2D enforces `(N,1,15,15)`.

## 3. Data-pipeline invariants preserved from Gate 2B

- Frozen key serialization (Phase 1 §F.1): BLAKE2b-128 over
  `ASCII(tag) || u32-LE(n_fields) || (u32-LE(len) || UTF-8 token)*`.
  NSL key fields = tokens 0..40; UNSW key fields = tokens 4..46 (dataset-tagged).
- Row identifiers: `nsl_1_{NNNNNNN}`, `unsw_{file_id}_{NNNNNNN}` (1-based line
  number within the file; 7-digit zero padding).
- UNSW boundary dedup: first line of shards 2/3/4 is byte-identical to the last
  line of the previous shard; it is dropped before accounting (3 lines total;
  dropped row ids `unsw_{2,3,4}_0000001`; labels all benign).
- Policy A binary-label conflict exclusion: a group containing both y=0 and y=1
  rows is excluded entirely (NSL 7 groups/14 rows; UNSW 95 groups/287 rows).
  Category conflicts within one binary class are retained; no majority vote.
- Duplicate rows within groups are retained (grouping is for accounting and
  splitting only); no row-level dedup beyond the shard-boundary rule.
- Train-only fitting for all vocabularies and normalizers (no val/test leakage).
- Group registry and excluded-groups CSV schemas and semantics (the
  `small_group` column is descriptive only: `1` iff non-excluded and < 30 rows;
  it no longer influences assignment).
- Sealed internal test partitions: written once, never content-loaded by the
  materializer; verification restricted to SHA-256 + npy header inspection.
- Protected assets never accessed: `ids-mtran-web` tree, `KDDTest+.txt`, sealed
  V2 test artifacts, any `.pt`/`.pth`/`.joblib` file.

## 4. Decisions implemented (owner-approved)

### 4.1 B1 - deterministic M3 service vocabulary policy (supersedes cap)

- Fit scope: M3 train rows only (NSL train + UNSW train), exact stripped tokens.
- Vocabulary: **full retention, no cap**. `vals = sorted(set(stripped observed
  service tokens in train rows))`, ascending Unicode code-point order.
- Codes (uint16 storage in the raw service column; cast to float64 for X):
  - `0` = UNKNOWN: token not in the fitted vocabulary and not the missing sentinel.
  - `1` = MISSING: token equal to `<missing>` after strip.
  - `2 .. K+1` = known values in sorted order (`K = len(vals)`).
- No rare bucket is used (a scalar column imposes no width constraint).
- Service feature (column index 11) transform: fixed affine `x' = code / (K+1)`.
  This supersedes the `clip -> log1p -> min-max` chain for the service column
  only; all other M3 columns keep the approved Config C chain. Padding is
  structural, not a vocabulary category.
- Routing counts (known / missing / unknown, per source and partition) are
  computed and recorded in `stage_counts.json` and `manifest.json`. The 55,422
  Gate 2B fallback-row figure is recomputed, not assumed.
- If full retention ever conflicts with width/encoding, the run must stop and a
  versioned encoding must be proposed for owner approval (not triggered here).

### 4.2 B2 - group-disjoint hash partition (supersedes F.3 imbalance logic)

For each eligible group (conflict groups remain excluded), with `key16` the
16-byte frozen group key and `d = BLAKE2b-128(data = ASCII("42") || key16)`:

```
u = unsigned_big_endian_integer(d)   # full 16-byte (128-bit) digest
r = u mod 100
partition = train if r < 80; val if 80 <= r < 90; test if r >= 90
```

Owner decision (2026-10-19, Gate 2D): the full-digest reading governs; it
reproduces the approved C2 expected table of section 7 exactly. A v1.0 draft
that read only the first 8 digest bytes was investigated during Gate 2D and
set aside by the owner after its counts failed to match the approved table.

- Whole groups only; single pass; no minimum-size rule; no quota targets; no
  dependence on label, size, order, or previously assigned counts.
- M1 partitions NSL groups; M2 partitions UNSW groups; M3 partitions the pooled
  dataset-tagged groups (identical feature vectors across sources are separate
  groups and are never merged).
- Excluded groups stay excluded; boundary drops stay dropped.
- F.3 is clarified as follows so ambiguity cannot recur: **partition membership
  is a pure function of `(ASCII("42"), group_key16)`; the phrases "deficit
  allocation" and any group-size-based train forcing are void for Gate 2D.**
  Hash-modulo does not guarantee 80/10/10 row shares or class balance; the
  actual values are measured and reported. Val/test must be non-empty with both
  classes present; if not, the run fails closed and requests owner direction.
- No test-partition performance may inform policy choice.

### 4.3 B3 - stored tensor contracts

- M1 stored: `X (N,1,12,12) float32` (144 cells; active width <= 122 from
  train-fit vocabularies + 38 numeric; remainder zero pad), `y int64`,
  `row_id S15`, `ds S4`.
- M2 stored: `X (N,1,15,15) float32` (225 cells; active 207 + 18 zero pad;
  content order proto 135 -> state 16 -> service 13 -> numeric 40 ->
  indicators 3, row-major into the 15x15 grid); no truncation of UNSW features.
- M3 stored per frozen spec §E.3: `X (N,12) float32`, `M (N,12) uint8`, `y
  int64`, `row_id S15`, `ds S4`. The 9x9 / two-channel model-input assembly
  (spec §E.4 B2) remains a training-time step and is not stored here.
- Masks: NSL mask `[1,1,1,1,1,1,1,1,1,0,0,1]`; UNSW mask all ones. Cells with
  `M=0` must have `X=0`.

## 5. Preserved vs superseded

Preserved: sections 1, 3, and 4.3 above; all Phase 1 label taxonomy, key
serialization, feature definitions/order, conflict policy, row-id scheme,
registry/excluded schemas, stage accounting, sealed-test policy, and all
fail-closed hash checks.

Superseded (Gate 2B only):
1. F.3 percent-80/10/10 largest-remainder targets, greedy deficit allocation,
   and the < 30-row train-forcing rule -> replaced by B2 hash-modulo. (The
   Gate 2B implementation and its outputs remain immutable evidence.)
2. M3 service cap 64, codes `1..64` with unknown `0`, and the quantile-based
   service transform -> replaced by B1 full retention, codes `0/1/2..K+1`, and
   the fixed affine service transform.
3. The combined materialize+verify script flow -> verification is now a
   separate, independently authored artifact (`gate2d_verify.py`) that must not
   import or invoke the materializer.

## 6. Output contract

Materializer-created files (15): `m1_train.npz`, `m1_val.npz`, `m1_test.npz`,
`m2_train.npz`, `m2_val.npz`, `m2_test.npz`, `m3_train.npz`, `m3_val.npz`,
`m3_test.npz`, `group_registry.csv`, `excluded_groups.csv`,
`stage_counts.json`, `materialization_report.md`, `manifest.json`,
`sha256.txt`. Authored inputs in the same directory: `gate2d_specification.md`,
`gate2d_materialize.py` (17 files at materialization completion; the verifier
adds `gate2d_verify.py` as an 18th file and reports its hash separately).

- `manifest.outputs` records 15 outputs: spec, script, 9 npz, registry,
  excluded, stage_counts, report (excludes `manifest.json` and `sha256.txt`).
- `sha256.txt` has 16 entries: the 15 above plus `manifest.json`, sorted by
  file name; `sha256.txt` itself is excluded.
- Deterministic serialization: NPZ written with fixed ZIP metadata
  (1980-01-01 00:00:00), stored (uncompressed) entries, sorted member order;
  JSON with `sort_keys=True`, ASCII, trailing newline; `sha256.txt` sorted.
- No overwrite; any partial failure preserves outputs and requires a new
  approved run directory.

## 7. Expected partition outcome (from the approved Gate 2C C2 simulation)

Owner-confirmed exact expectations (v1.1): the full-digest formula reproduces
every value below exactly; any mismatch in run r2 must be treated as a blocker
(no silent acceptance).

| Model | Partition | Rows | Groups | y=0 rows | y=1 rows |
|---|---|---|---|---|---|
| M1 | train | 100,758 | 100,752 | 53,789 | 46,969 |
| M1 | val | 12,641 | 12,640 | 6,737 | 5,904 |
| M1 | test | 12,560 | 12,558 | 6,810 | 5,750 |
| M1 | excluded | 14 | 7 | (mixed) | (mixed) |
| M2 | train | 2,031,909 | 1,637,644 | 1,773,462 | 258,447 |
| M2 | val | 253,105 | 204,735 | 222,041 | 31,064 |
| M2 | test | 254,743 | 204,183 | 223,087 | 31,656 |
| M2 | excluded | 287 | 95 | (mixed) | (mixed) |
| M3 | train | 2,132,667 | 1,738,396 | 1,827,251 | 305,416 |
| M3 | val | 265,746 | 217,375 | 228,778 | 36,968 |
| M3 | test | 267,303 | 216,741 | 229,897 | 37,406 |
| M3 | excluded | 301 | 102 | (mixed) | (mixed) |

Row shares: M1 79.99/10.04/9.97 %; M2 80.00/9.97/10.03 %; M3 80.00/9.97/10.03 %.

## 8. Acceptance criteria

Materialization (fail-closed):
1. T08 key contract passes; raw inputs and all approved/parent sources match
   pinned SHA-256 values; no protected path or external test file is accessed.
2. Reconciliation matches: 125,973 NSL raw rows; 2,540,047 UNSW raw rows;
   boundary drops 3 (byte-identical); conflicts 102 groups / 301 rows;
   effective 125,959 NSL + 2,539,757 UNSW = 2,665,716 rows.
3. Every eligible group is assigned exactly once; excluded = 7/14 (NSL) and
   95/287 (UNSW); no boundary or excluded row appears in any npz.
4. Val/test non-empty and both classes present for M1, M2, and M3.
5. No unexplained row loss: per model, train+val+test rows = effective rows for
   that model's dataset scope.
6. M3 vocabulary policy: full retention (`K` = distinct train service values);
   codes 0/1/2..K+1; affine denominator `K+1`; routing counts reconcile
   exactly (known+missing+unknown = rows) per source/partition; fallback count
   recomputed and reported (expected to be 0 unknown for train tokens, nonzero
   unknown allowed only for tokens absent from train).
7. Tensor checks: dtypes/shapes per section 4.3; row-id uniqueness; y in
   {0,1}; ds in {nsl,unsw}; one-hot blocks sum to 1 where known (0 allowed for
   unseen); pad cells zero; M=0 implies X=0; all active values finite in [0,1].
8. Determinism: a second independent in-run assignment pass produces identical
   memberships; serialization is deterministic; hash records are consistent.
9. Inventory exact (15 files); no pre-existing output overwritten.

Independent verification (separate artifact): recompute raw parsing, group
keys, conflicts, and hash assignments from raw inputs without importing the
materializer; zero registry mismatches; row-level rescan matches registry and
npz partitions; exact inventory; all SHA-256 values reconcile; value/shape
checks on non-sealed arrays; M3 routing recomputation; sealed files restricted
to hash + header checks; deviations reported with labels.

## 9. Limitations

- Hash-modulo is not stratified; shares and class balances are approximate and
  are measured, not guaranteed.
- Vocabularies are refit on the new train partition; M1/M2 widths and
  vocabulary sizes may differ from Gate 2B; M3 `K` is recomputed (may differ
  from 79).
- Cross-host determinism is not established (single-host evidence only).
- Sealed internal test npz files are not content-inspected by policy.
- The verifier does not array-load `m2_train.X` (2.3 GB); its header, metadata,
  and ID/label arrays are checked and the limitation is stated.
- No training, evaluation, checkpointing, or threshold tuning is performed or
  authorized by this specification or its outputs.

## 10. Revision history

- v1.0 (`2026-10-19T16:43:22Z`): initial Gate 2D specification; B2 formula
  stated as first-8-digest-bytes modulo (drafting error, discovered during
  Gate 2D run r1; all materialize-time gates passed but counts deviated from
  the approved C2 table; outputs preserved unmodified).
- v1.1 (`2026-10-19T16:51:29Z`): owner decision of 2026-10-19: B2 formula is
  the full 16-byte digest as unsigned big-endian integer modulo 100; section 7
  expected table confirmed to match exactly. Run r2 (this workspace) is the
  authoritative Gate 2D materialization; run r1 remains as superseded evidence.
