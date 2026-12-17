#!/usr/bin/env bash
set -euo pipefail
ROOT=/private
OUT=$ROOT/UNOPose/output/ycbv50_59_docx_sam_masks_full_20261202
mkdir -p "$OUT/logs"
export PATH=$ROOT/conda_envs/foundationpose/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=$ROOT/nvdiffrast_sm120:$ROOT/FoundationPose:$ROOT/FoundationPose/third_party/cnos
for scene in 50 51 52 53 54 55 56 57 58 59; do
  if [[ -f "$OUT/scene$scene/metadata.json" ]]; then continue; fi
  "$ROOT/conda_envs/foundationpose/bin/python" -u "$ROOT/UNOPose/tools/run_ycbv_sam_mask_generator_compat2.py" --scene "$scene" --out-root "$OUT" 2>&1 | tee -a "$OUT/logs/scene${scene}.log"
done
