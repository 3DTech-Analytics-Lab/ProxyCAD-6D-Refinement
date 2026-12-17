#!/usr/bin/env bash
set -euo pipefail

ROOT_OUT=/private/UNOPose/output/scene51_54_unopose_full_fake_proxy_bpa_rerun
BASELINE_ROOT=/private/UNOPose/output/scene51_54_unopose_full_gtmask_baseline/inference_model_final/ycbv
FP_YCBV=/private/FoundationPose/datasets/ycbv
UNOP_YCBV=/private/UNOPose/datasets/BOP_DATASETS/ycbv
REF_VIEWS=/private/FoundationPose/datasets/ycbv/bowen_addon/ref_views_16
POINT2CAD_PY=/private/conda_envs/foundationpose/bin/python
FP_PY=/private/conda_envs/foundationpose/bin/python
EVAL_PY=/private/conda_envs/foundationpose/bin/python
MODELS_INFO=/private/UNOPose/datasets/BOP_DATASETS/ycbv/test/models_eval/models_info.json
EVAL_PYTHONPATH=/private/conda_pkgs/termcolor-3.3.0-pyhd8ed1ab_0/site-packages:/private/conda_pkgs/pytz-2026.3.post1-pyhcf101f3_0/site-packages:/private/conda_pkgs/pypng-0.20220715.0-pyhd8ed1ab_1/site-packages:/private/conda_pkgs/imageio-2.37.0-pyhfb79c49_0/site-packages:/private/conda_pkgs/tqdm-4.69.1-pyh8f84b5b_0/site-packages:/private/bop_renderer/build_pybind303_cpp14:/private/UNOPose/third_party/bop_toolkit:/private/UNOPose

scene_objects() {
  case "$1" in
    51) echo "1,3,4,12,17" ;;
    52) echo "5,6,11" ;;
    53) echo "4,9,13" ;;
    54) echo "2,3,12,15,19" ;;
    *) echo "unknown scene $1" >&2; return 1 ;;
  esac
}

scene_targets() {
  case "$1" in
    51) echo "$UNOP_YCBV/test_targets_bop19_scene51_allframes_objs1_3_4_12_17.json" ;;
    52) echo "$UNOP_YCBV/test_targets_bop19_scene52_allframes_objs5_6_11.json" ;;
    53) echo "$UNOP_YCBV/test_targets_bop19_scene53_allframes_objs4_9_13.json" ;;
    54) echo "$UNOP_YCBV/test_targets_bop19_scene54_allframes_objs2_3_12_15_19.json" ;;
    *) echo "unknown scene $1" >&2; return 1 ;;
  esac
}

target_basename() {
  basename "$(scene_targets "$1")"
}

baseline_csv() {
  echo "$BASELINE_ROOT/resultg1baseline_scene$1_full_gtmask_ycbv-test.csv"
}

write_headered_bop_csv() {
  local src=$1
  local dst=$2
  mkdir -p "$(dirname "$dst")"
  local first
  first=$(head -n 1 "$src")
  if [[ "$first" == scene_id,* ]]; then
    cp "$src" "$dst"
  else
    printf 'scene_id,im_id,obj_id,score,R,t,time\n' > "$dst"
    cat "$src" >> "$dst"
  fi
}

run_eval() {
  local results_path=$1
  local eval_path=$2
  local result_filenames=$3
  local targets_filename=$4
  mkdir -p "$eval_path"
  env \
    PATH=/private/conda_envs/foundationpose/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    BOP_PATH=/private/UNOPose/datasets/BOP_DATASETS \
    LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/private/osmesa_runtime/root/usr/lib/x86_64-linux-gnu \
    PYTHONPATH="$EVAL_PYTHONPATH" \
    "$EVAL_PY" \
    /private/UNOPose/third_party/bop_toolkit/scripts/eval_bop19_pose.py \
    --renderer_type=cpp \
    --results_path="$results_path" \
    --eval_path="$eval_path" \
    --result_filenames="$result_filenames" \
    --targets_filename="$targets_filename"
}

run_allcandidate_error_eval() {
  local results_path=$1
  local eval_path=$2
  local targets_filename=$3
  mkdir -p "$eval_path"
  for error_type in mssd mspd vsd; do
    local extra_args=()
    if [[ "$error_type" == "vsd" ]]; then
      extra_args+=(
        --vsd_deltas=ycbv:15
        --vsd_taus=0.05,0.1,0.15000000000000002,0.2,0.25,0.3,0.35000000000000003,0.4,0.45,0.5
        --vsd_normalized_by_diameter=True
      )
    fi
    env \
      PATH=/private/conda_envs/foundationpose/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
      BOP_PATH=/private/UNOPose/datasets/BOP_DATASETS \
      LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/private/osmesa_runtime/root/usr/lib/x86_64-linux-gnu \
      PYTHONPATH="$EVAL_PYTHONPATH" \
      "$EVAL_PY" \
      /private/UNOPose/third_party/bop_toolkit/scripts/eval_calc_errors.py \
      --n_top=0 \
      --error_type="$error_type" \
      --result_filenames=allcandidates_ycbv-test.csv \
      --renderer_type=cpp \
      --results_path="$results_path" \
      --eval_path="$eval_path" \
      --targets_filename="$targets_filename" \
      --max_sym_disc_step=0.01 \
      --skip_missing=1 \
      "${extra_args[@]}"
  done
}

build_proxy_meshes_if_needed() {
  local scene=$1
  local objects=$2
  local gen_root=/private/point2cad/generalization/scene${scene}_base_eps014
  local mesh_root=/private/point2cad/proxy_mesh_baselines/scene${scene}_direct_observed
  local missing=0
  IFS=',' read -r -a obj_array <<< "$objects"
  for obj in "${obj_array[@]}"; do
    local obj_name
    obj_name=$(printf "ob_%07d" "$obj")
    if [[ ! -f "$mesh_root/$obj_name/ball_pivoting_object_frame.ply" ]]; then
      missing=1
    fi
  done
  if [[ "$missing" == 0 ]]; then
    echo "[scene$scene] proxy meshes already exist: $mesh_root"
    return
  fi
  echo "[scene$scene] building fused ref-view point clouds in $gen_root"
  for obj in "${obj_array[@]}"; do
    local obj_name
    obj_name=$(printf "ob_%07d" "$obj")
    local fused="$gen_root/$obj_name/${obj_name}_fused.ply"
    if [[ -f "$fused" ]]; then
      echo "[scene$scene] fused point cloud exists: $fused"
      continue
    fi
    "$POINT2CAD_PY" /private/point2cad/tools/ref_views_rgbd_to_ply.py \
      --object_dir "$REF_VIEWS/$obj_name" \
      --path_out "$fused" \
      --depth_dir depth_enhanced \
      --mask_dir mask \
      --depth_scale 1000 \
      --depth_min 0.0 \
      --depth_max 10.0 \
      --depth_median_size 0 \
      --mask_threshold 0 \
      --mask_erode 0 \
      --stride 2 \
      --voxel_size 0.003 \
      --remove_outliers 1 \
      --keep_largest_cluster 1 \
      --dbscan_eps 0.014 \
      --dbscan_min_points 20 \
      --max_points 20000
  done
  echo "[scene$scene] building direct-observed BPA meshes in $mesh_root"
  "$POINT2CAD_PY" /private/point2cad/tools/build_proxy_mesh_baseline.py \
    --input_root "$gen_root" \
    --out_root "$mesh_root" \
    --object_ids "$objects" \
    --methods ball_pivoting \
    --normal_radius 0.012 \
    --normal_max_nn 40 \
    --bpa_radii 0.004,0.008,0.012,0.018 \
    --smooth_iterations 1
}

run_scene() {
  local scene=$1
  local objects
  objects=$(scene_objects "$scene")
  local targets
  targets=$(scene_targets "$scene")
  local targets_file
  targets_file=$(target_basename "$scene")
  local scene_out="$ROOT_OUT/scene$scene"
  local candidates_dir="$scene_out/candidates_fp_refiner_full"
  local mesh_root=/private/point2cad/proxy_mesh_baselines/scene${scene}_direct_observed
  local init_csv="$scene_out/scene${scene}_unopose_full_current_baseline_headered_init_ycbv-test.csv"
  local baseline_eval_dir="$scene_out/bop19_scene${scene}_only_eval"
  local selected_eval_cpp="$scene_out/bop19_scene${scene}_only_eval_cpp"
  local upper_dir="$scene_out/fakeupper_full_bop19_oracle"
  local upper_eval_cpp="$scene_out/fakeupper_full_bop19_oracle_eval_cpp"
  local allcand_eval="$candidates_dir/eval_bop19_allcandidates_cpp"
  local scene_padded
  scene_padded=$(printf "%06d" "$scene")

  mkdir -p "$scene_out" "$baseline_eval_dir"
  write_headered_bop_csv "$(baseline_csv "$scene")" "$init_csv"
  cp "$init_csv" "$baseline_eval_dir/baseline${scene}full_ycbv-test.csv"

  build_proxy_meshes_if_needed "$scene" "$objects"

  if [[ ! -f "$candidates_dir/all_candidates_ycbv-test.csv" ]]; then
    echo "[scene$scene] running FoundationPose proxy-BPA candidate refinement"
    "$FP_PY" /private/FoundationPose/tools/refine_ycbv_candidates_with_cad.py \
      --ycbv_dir "$FP_YCBV" \
      --init_csv "$init_csv" \
      --targets_json "$targets" \
      --cad_root "$mesh_root" \
      --cad_mesh_rel ball_pivoting_object_frame.ply \
      --out_dir "$candidates_dir" \
      --object_ids "$objects" \
      --iteration 1 \
      --diameter_mode mesh \
      --rot_degs 5,10 \
      --trans_steps_m 0.01 \
      --include_init_candidate 1 \
      --export_csv_name ycbv_res.csv \
      --bop_csv_name fpscorer_ycbv-test.csv \
      --resume 1 \
      --flush_every 25 \
      --duplicate_pose_policy best_score
  else
    echo "[scene$scene] candidates already exist: $candidates_dir/all_candidates_ycbv-test.csv"
  fi

  ln -sf "$candidates_dir/all_candidates_ycbv-test.csv" "$candidates_dir/allcandidates_ycbv-test.csv"

  if [[ ! -f "$allcand_eval/allcandidates_ycbv-test/error=mspd_ntop=0/errors_${scene_padded}.json" || ! -f "$allcand_eval/allcandidates_ycbv-test/error=vsd_ntop=0_delta=15.000_tau=0.500/errors_${scene_padded}.json" ]]; then
    echo "[scene$scene] evaluating all candidates for true n_top=0 BOP19 errors"
    run_allcandidate_error_eval "$candidates_dir" "$allcand_eval" "$targets_file"
  else
    echo "[scene$scene] true n_top=0 all-candidate eval errors already exist"
  fi

  if [[ ! -f "$candidates_dir/candidate_geometry_metrics.csv" ]]; then
    echo "[scene$scene] computing geometry metrics"
    "$FP_PY" /private/FoundationPose/tools/analyze_candidate_geometry_scores.py \
      --ycbv_dir "$FP_YCBV" \
      --candidates_csv "$candidates_dir/all_candidates_ycbv-test.csv" \
      --targets_json "$targets" \
      --cad_root "$mesh_root" \
      --cad_mesh_rel ball_pivoting_object_frame.ply \
      --mssd_errors "$allcand_eval/allcandidates_ycbv-test/error=mssd_ntop=0/errors_${scene_padded}.json" \
      --mspd_errors "$allcand_eval/allcandidates_ycbv-test/error=mspd_ntop=0/errors_${scene_padded}.json" \
      --models_info "$MODELS_INFO" \
      --out_json "$candidates_dir/candidate_geometry_summary.json" \
      --out_csv "$candidates_dir/candidate_geometry_metrics.csv"
  else
    echo "[scene$scene] geometry metrics already exist"
  fi

  local policy_dir="$candidates_dir/geometry_policy_exports"
  if [[ ! -f "$policy_dir/mask_recall_ycbv-test.csv" ]]; then
    echo "[scene$scene] exporting frozen fake fine policy: mask_recall"
    "$FP_PY" /private/FoundationPose/tools/export_geometry_policy_csv.py \
      --candidates_csv "$candidates_dir/all_candidates_ycbv-test.csv" \
      --metrics_csv "$candidates_dir/candidate_geometry_metrics.csv" \
      --targets_json "$targets" \
      --out_dir "$policy_dir" \
      --policies mask_recall
  else
    echo "[scene$scene] mask_recall policy CSV already exists"
  fi
  cp "$policy_dir/mask_recall_ycbv-test.csv" "$baseline_eval_dir/fakefine${scene}full_ycbv-test.csv"

  if [[ ! -f "$upper_dir/fakeupper${scene}full_ycbv-test.csv" ]]; then
    echo "[scene$scene] exporting fake upper full-BOP19 oracle"
    "$FP_PY" /private/FoundationPose/tools/export_full_bop19_oracle.py \
      --candidates_csv "$candidates_dir/all_candidates_ycbv-test.csv" \
      --targets_json "$targets" \
      --models_info_json "$MODELS_INFO" \
      --mssd_errors_json "$allcand_eval/allcandidates_ycbv-test/error=mssd_ntop=0/errors_${scene_padded}.json" \
      --mspd_errors_json "$allcand_eval/allcandidates_ycbv-test/error=mspd_ntop=0/errors_${scene_padded}.json" \
      --vsd_errors_root "$allcand_eval/allcandidates_ycbv-test" \
      --out_dir "$upper_dir" \
      --result_prefix "fakeupper${scene}full" \
      --baseline_prefix "oraclebaseline${scene}full"
  else
    echo "[scene$scene] fake upper CSV already exists"
  fi

  if [[ ! -f "$selected_eval_cpp/baseline${scene}full_ycbv-test/scores_bop19.json" || ! -f "$selected_eval_cpp/fakefine${scene}full_ycbv-test/scores_bop19.json" ]]; then
    echo "[scene$scene] evaluating baseline and fake fine"
    run_eval "$baseline_eval_dir" "$selected_eval_cpp" "baseline${scene}full_ycbv-test.csv,fakefine${scene}full_ycbv-test.csv" "$targets_file"
  else
    echo "[scene$scene] baseline/fakefine scores already exist"
  fi

  if [[ ! -f "$upper_eval_cpp/fakeupper${scene}full_ycbv-test/scores_bop19.json" ]]; then
    echo "[scene$scene] evaluating fake upper"
    run_eval "$upper_dir" "$upper_eval_cpp" "fakeupper${scene}full_ycbv-test.csv" "$targets_file"
  else
    echo "[scene$scene] fake upper score already exists"
  fi

  echo "[scene$scene] done"
}

mkdir -p "$ROOT_OUT"
echo "Started scene51-54 fake refinement/upper run at $(date -Is)"
for scene in 51 52 53 54; do
  run_scene "$scene"
done
echo "Finished scene51-54 fake refinement/upper run at $(date -Is)"
