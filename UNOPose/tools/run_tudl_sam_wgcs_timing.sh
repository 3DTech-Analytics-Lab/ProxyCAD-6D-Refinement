#!/usr/bin/env bash
set -euo pipefail

ROOT=/private
RUN=$ROOT/UNOPose/output/tudl_sam_mask_small60_rerun_20261125
OUT=$ROOT/UNOPose/output/tudl_sam_mask_small60_rerun_20261125/timing_complete_wgcs
test ! -e "$OUT" || { echo "Refusing to overwrite $OUT" >&2; exit 2; }

env \
  PATH=$ROOT/conda_envs/foundationpose/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  CUDA_VISIBLE_DEVICES=0 \
  PYTHONPATH=$ROOT/nvdiffrast_sm120:$ROOT/FoundationPose \
  $ROOT/conda_envs/foundationpose/bin/python \
  $ROOT/UNOPose/tools/time_tudl_sam_wgcs.py \
  --dataset-root $ROOT/UNOPose/datasets/BOP_DATASETS/tudl \
  --candidates-csv $RUN/candidates/all_candidates_tudl-test.csv \
  --targets-json $RUN/targets.json \
  --cad-root $ROOT/point2cad/proxy_mesh_baselines/tudl_train_ref16_direct_observed \
  --sam-masks-json $RUN/sam_top1_masks.json \
  --out-dir "$OUT"
