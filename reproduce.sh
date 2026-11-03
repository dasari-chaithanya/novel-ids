#!/usr/bin/env bash
# Reproduces every result of the paper, stage by stage. Set the paths in PATHS.md first and put the raw data in
# data/raw (data/dataset_download_instructions.md). Each stage is resumable: re-running skips finished work, and no
# stage evaluates a sealed test twice. Times are for one RTX 3050 Laptop GPU (4 GB); [GPU] marks stages that need CUDA.
set -euo pipefail
PY=${PY:-python}
cd "$(dirname "$0")"

echo "== 0. verify raw data hashes (see data/dataset_download_instructions.md)"

echo "== 1. Gate 2D partitions (CPU, ~1 h)"
$PY gate2d/gate2d_materialize.py
$PY gate2d/gate2d_verify.py

echo "== 2. IDS-MTran, seed 42 [GPU] (M1 ~10 min/task; M2 and M3 ~5-8 h each)"
R=clip_cosine_lr5e4                      # run names used in the paper; defaults = the v2 recipe of Sec. 4
$PY src/ids_v2_train.py --model M1 --run-name $R
$PY src/ids_v2_train.py --model M2 --run-name $R
$PY src/ids_v2_train_m3.py --run-name b1_equal25_$R --mask-mode ones --sampler equal25
$PY src/ids_v2_train_m3.py --run-name b2_equal25_$R --mask-mode mask --sampler equal25
$PY src/ids_v2_train_mc.py --model M1 --run-name $R
$PY src/ids_v2_train_mc.py --model M2 --run-name $R
$PY src/ids_v2_train_mc.py --model M3 --run-name b1_natural_$R --mask-mode ones

echo "== 3. extra IDS-MTran seeds on M1 [GPU] (~1.5 h)"
for t in task1 task2; do for s in 43 44 45 46; do
  $PY src/run_seed.py $t --seed $s --model M1 --run-name clip_cosine_lr5e4_seed$s
done; done

echo "== 4. one-time sealed-test evaluation of each IDS-MTran run [GPU]"
$PY src/ids_v2_sealed_test.py --model M1 --run-name $R
$PY src/ids_v2_sealed_test.py --model M2 --run-name $R
$PY src/ids_v2_sealed_test_m3.py --run-name b1_equal25_$R
$PY src/ids_v2_sealed_test_m3.py --run-name b2_equal25_$R
$PY src/ids_v2_sealed_test_mc.py --model M1 --run-name $R
$PY src/ids_v2_sealed_test_mc.py --model M2 --run-name $R
$PY src/ids_v2_sealed_test_mc.py --model M3 --run-name b1_natural_$R
for t in 1 2; do for s in 43 44 45 46; do                 # the extra M1 seeds
  if [ $t = 1 ]; then $PY src/ids_v2_sealed_test.py --model M1 --run-name ${R}_seed$s
  else $PY src/ids_v2_sealed_test_mc.py --model M1 --run-name ${R}_seed$s; fi
done; done

echo "== 5. classical baselines, seed 42 (CPU + XGBoost on GPU, ~1 h)"
for t in 1 2; do for m in M1 M2 M3; do for a in lr rf xgb; do
  $PY src/baselines.py --task $t --model $m --algo $a
done; done; done

echo "== 6. paper experiments: leakage, conflicts, tree seeds, KDDTest+, matched sampler (~3 h)"
$PY src/paper_experiments.py all

echo "== 7. deep baselines and ablations, 5 seeds [GPU] (~3 h)"
$PY src/deep_experiments.py preflight
$PY src/deep_experiments.py train
$PY src/deep_experiments.py evaluate
$PY src/deep_experiments.py report

echo "== 8. McNemar, efficiency, KDDTest+ breakdown, transfer, class-balanced weights [GPU for efficiency] (~1 h)"
$PY src/paper_extra.py all

echo "== 9. test-set bootstrap and M3 overlap analysis (~3 min), encoded-input overlap audit"
$PY src/paper_extra2.py all
$PY src/split_overlap_audit.py

echo "== 10. tables, figures and scorecard"
$PY src/make_paper_assets.py
$PY src/make_scorecard_data.py
echo "done: compare paper/tables/*.csv with the released ones"
