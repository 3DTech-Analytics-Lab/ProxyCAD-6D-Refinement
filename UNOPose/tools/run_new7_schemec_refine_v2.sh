#!/usr/bin/env bash
set -euo pipefail

ROOT=/private/UNOPose
FP=/private/FoundationPose
PY=/private/conda_envs/foundationpose/bin/python
OUT_LOG="$ROOT/output/new7_schemec_refine"
STATUS="$OUT_LOG/STATUS.tsv"
mkdir -p "$OUT_LOG"
touch "$STATUS"

export PATH=/private/conda_envs/foundationpose/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export BOP_PATH="$ROOT/datasets/BOP_DATASETS"
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/private/osmesa_runtime/root/usr/lib/x86_64-linux-gnu
export PYTHONPATH=/private/bop_renderer/build_pybind303_cpp14:/private/UNOPose/third_party/bop_toolkit:/private/UNOPose

run_scene() {
  local scene="$1" cand_dir targets
  if [[ "$scene" == "50" ]]; then
    cand_dir="$ROOT/output/scene50_unopose_full_fake_proxy_bpa_rerun/candidates_fp_refiner_full"
    targets="$ROOT/output/scene50_unopose_full_fake_proxy_bpa_rerun/scene50_unopose_available_targets_from_current_baseline.json"
  elif (( scene <= 54 )); then
    cand_dir="$ROOT/output/scene51_54_unopose_full_fake_proxy_bpa_rerun/scene${scene}/candidates_fp_refiner_full"
    case "$scene" in
      51) targets="$ROOT/datasets/BOP_DATASETS/ycbv/test_targets_bop19_scene51_allframes_objs1_3_4_12_17.json" ;;
      52) targets="$ROOT/datasets/BOP_DATASETS/ycbv/test_targets_bop19_scene52_allframes_objs5_6_11.json" ;;
      53) targets="$ROOT/datasets/BOP_DATASETS/ycbv/test_targets_bop19_scene53_allframes_objs4_9_13.json" ;;
      54) targets="$ROOT/datasets/BOP_DATASETS/ycbv/test_targets_bop19_scene54_allframes_objs2_3_12_15_19.json" ;;
    esac
  else
    cand_dir="$ROOT/output/scene55_59_unopose_full_fake_proxy_bpa_rerun/scene${scene}/candidates_fp_refiner_full"
    case "$scene" in
      55) targets="$ROOT/datasets/BOP_DATASETS/ycbv/test_targets_bop19_scene55_allframes_objs1_3_4_12_14_16.json" ;;
      56) targets="$ROOT/datasets/BOP_DATASETS/ycbv/test_targets_bop19_scene56_allframes_objs1_10_11_15.json" ;;
      57) targets="$ROOT/datasets/BOP_DATASETS/ycbv/test_targets_bop19_scene57_allframes_objs4_12_18_20_21.json" ;;
      58) targets="$ROOT/datasets/BOP_DATASETS/ycbv/test_targets_bop19_scene58_allframes_objs3_7_8_11.json" ;;
      59) targets="$ROOT/datasets/BOP_DATASETS/ycbv/test_targets_bop19_scene59_allframes_objs2_4_6_9_15_18.json" ;;
    esac
  fi

  local policy_dir="$cand_dir/schemeC_new7"
  local csv="$policy_dir/wtransCnew7_ycbv-test.csv"
  local eval_dir="$policy_dir/eval_bop19_cpp"
  local score="$eval_dir/wtransCnew7_ycbv-test/scores_bop19.json"
  printf '%s\tscene%s\tstart\n' "$(date -Is)" "$scene" | tee -a "$STATUS"

  if [[ ! -f "$csv" ]]; then
    "$PY" "$FP/tools/export_weighted_geometry_policy_csv.py" \
      --candidates_csv "$cand_dir/all_candidates_ycbv-test.csv" \
      --metrics_csv "$cand_dir/candidate_geometry_metrics.csv" \
      --targets_json "$targets" \
      --out_dir "$policy_dir" \
      --policies wtransC \
      --dataset_suffix ycbv-test
    mv "$policy_dir/wtransC_ycbv-test.csv" "$csv"
    mv "$policy_dir/wtransC_ycbv-test_selection.csv" \
      "$policy_dir/wtransCnew7_ycbv-test_selection.csv"
  else
    printf '%s\tscene%s\tselector_skip\n' "$(date -Is)" "$scene" | tee -a "$STATUS"
  fi

  if [[ ! -f "$score" ]]; then
    "$PY" "$ROOT/third_party/bop_toolkit/scripts/eval_bop19_pose.py" \
      --renderer_type=cpp \
      --result_filenames="$(basename "$csv")" \
      --results_path="$policy_dir" \
      --eval_path="$eval_dir" \
      --targets_filename="$targets" \
      --num_workers=1
  else
    printf '%s\tscene%s\teval_skip\n' "$(date -Is)" "$scene" | tee -a "$STATUS"
  fi
  printf '%s\tscene%s\tdone\n' "$(date -Is)" "$scene" | tee -a "$STATUS"
}

echo "started $(date -Is)" | tee -a "$STATUS"
for scene in 50 51 52 53 54 55 56 57 58 59; do
  run_scene "$scene"
done
echo "finished $(date -Is)" | tee -a "$STATUS"
