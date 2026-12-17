#!/usr/bin/env bash
set -euo pipefail

cd /private/UNOPose

SMOKE=${SMOKE:-0}
SMOKE_SCENES=${SMOKE_SCENES:-56}
SMOKE_MAX_IMAGES=${SMOKE_MAX_IMAGES:-3}
GPU_ID=${GPU_ID:-0}

if [[ "$SMOKE" == 1 ]]; then
  ROOT_OUT=/private/UNOPose/output/scene55_59_unopose_full_fake_proxy_bpa_smoke
  BASELINE_ROOT=/private/UNOPose/output/scene55_59_unopose_full_gtmask_baseline_smoke/inference_model_final/ycbv
else
  ROOT_OUT=/private/UNOPose/output/scene55_59_unopose_full_fake_proxy_bpa_rerun
  BASELINE_ROOT=/private/UNOPose/output/scene55_59_unopose_full_gtmask_baseline/inference_model_final/ycbv
fi

BASELINE_OUT_ROOT=${BASELINE_ROOT%/inference_model_final/ycbv}
FP_YCBV=/private/FoundationPose/datasets/ycbv
UNOP_YCBV=/private/UNOPose/datasets/BOP_DATASETS/ycbv
SEG_ROOT=/private/UNOPose/datasets/segmentation
REF_VIEWS=/private/FoundationPose/datasets/ycbv/bowen_addon/ref_views_16
UNOP_PY=/private/conda_envs/unopose/bin/python
POINT2CAD_PY=/private/conda_envs/foundationpose/bin/python
FP_PY=/private/conda_envs/foundationpose/bin/python
EVAL_PY=/private/conda_envs/foundationpose/bin/python
CFG=/private/UNOPose/configs/main_cfg.py
CKPT=/private/UNOPose/output/model_final.pth
MODELS_INFO=/private/UNOPose/datasets/BOP_DATASETS/ycbv/test/models_eval/models_info.json
EVAL_PYTHONPATH=/private/conda_pkgs/termcolor-3.3.0-pyhd8ed1ab_0/site-packages:/private/conda_pkgs/pytz-2026.3.post1-pyhcf101f3_0/site-packages:/private/conda_pkgs/pypng-0.20220715.0-pyhd8ed1ab_1/site-packages:/private/conda_pkgs/imageio-2.37.0-pyhfb79c49_0/site-packages:/private/conda_pkgs/tqdm-4.69.1-pyh8f84b5b_0/site-packages:/private/bop_renderer/build_pybind303_cpp14:/private/UNOPose/third_party/bop_toolkit:/private/UNOPose
STATUS_FILE="$ROOT_OUT/STATUS.tsv"

export PYTHONPATH=/private/UNOPose:${PYTHONPATH:-}
export CUDA_VISIBLE_DEVICES=$GPU_ID
export NCCL_DEBUG=INFO
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p "$ROOT_OUT"
touch "$STATUS_FILE"
trap 'rc=$?; cmd=${BASH_COMMAND:-unknown}; printf "%s\tERROR\tline=%s\trc=%s\tcmd=%s\n" "$(date -Is)" "$LINENO" "$rc" "$cmd" | tee -a "$STATUS_FILE" >&2' ERR

status() {
  local scene=$1
  local stage=$2
  local state=$3
  printf '%s\tscene%s\t%s\t%s\n' "$(date -Is)" "$scene" "$stage" "$state" | tee -a "$STATUS_FILE"
}

scene_objects() {
  case "$1" in
    55) echo "1,3,4,12,14,16" ;;
    56) echo "1,10,11,15" ;;
    57) echo "4,12,18,20,21" ;;
    58) echo "3,7,8,11" ;;
    59) echo "2,4,6,9,15,18" ;;
    *) echo "unknown scene $1" >&2; return 1 ;;
  esac
}

obj_tag_for_scene() {
  scene_objects "$1" | tr ',' '_'
}

target_path_for_scene() {
  local scene=$1
  local obj_tag
  obj_tag=$(obj_tag_for_scene "$scene")
  if [[ "$SMOKE" == 1 ]]; then
    echo "$UNOP_YCBV/test_targets_bop19_scene${scene}_smoke${SMOKE_MAX_IMAGES}_objs${obj_tag}.json"
  else
    echo "$UNOP_YCBV/test_targets_bop19_scene${scene}_allframes_objs${obj_tag}.json"
  fi
}

ref_name_for_scene() {
  local scene=$1
  local obj_tag
  obj_tag=$(obj_tag_for_scene "$scene")
  if [[ "$SMOKE" == 1 ]]; then
    echo "test_ref_targets_scene${scene}_smoke${SMOKE_MAX_IMAGES}_objs${obj_tag}_generated.json"
  else
    echo "test_ref_targets_scene${scene}_allframes_objs${obj_tag}_generated.json"
  fi
}

ref_path_for_scene() {
  echo "$UNOP_YCBV/$(ref_name_for_scene "$1")"
}

det_path_for_scene() {
  local scene=$1
  local obj_tag
  obj_tag=$(obj_tag_for_scene "$scene")
  if [[ "$SMOKE" == 1 ]]; then
    echo "$SEG_ROOT/scene${scene}_unopose_gtmask_detections_smoke${SMOKE_MAX_IMAGES}_objs${obj_tag}.json"
  else
    echo "$SEG_ROOT/scene${scene}_unopose_gtmask_detections_allframes_objs${obj_tag}.json"
  fi
}

exp_name_for_scene() {
  if [[ "$SMOKE" == 1 ]]; then
    echo "g1baseline_scene$1_smoke${SMOKE_MAX_IMAGES}_full_gtmask"
  else
    echo "g1baseline_scene$1_full_gtmask"
  fi
}

baseline_csv() {
  echo "$BASELINE_ROOT/result$(exp_name_for_scene "$1")_ycbv-test.csv"
}

target_basename() {
  basename "$(target_path_for_scene "$1")"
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

prepare_full_inputs_if_needed() {
  local scene=$1
  local full_target="$UNOP_YCBV/test_targets_bop19_scene${scene}_allframes_objs$(obj_tag_for_scene "$scene").json"
  local full_ref="$UNOP_YCBV/test_ref_targets_scene${scene}_allframes_objs$(obj_tag_for_scene "$scene")_generated.json"
  local full_det="$SEG_ROOT/scene${scene}_unopose_gtmask_detections_allframes_objs$(obj_tag_for_scene "$scene").json"
  if [[ -f "$full_target" && -f "$full_ref" && -f "$full_det" ]]; then
    status "$scene" prepare "skip"
    return
  fi
  status "$scene" prepare "start"
  "$UNOP_PY" /private/UNOPose/tools/prepare_ycbv_scene_baseline_inputs.py --scenes "$scene"
  status "$scene" prepare "done"
}

prepare_smoke_inputs_if_needed() {
  local scene=$1
  local dst_target
  local dst_ref
  local dst_det
  dst_target=$(target_path_for_scene "$scene")
  dst_ref=$(ref_path_for_scene "$scene")
  dst_det=$(det_path_for_scene "$scene")
  if [[ -f "$dst_target" && -f "$dst_ref" && -f "$dst_det" ]]; then
    status "$scene" prepare_smoke "skip"
    return
  fi
  prepare_full_inputs_if_needed "$scene"
  status "$scene" prepare_smoke "start"
  "$UNOP_PY" - "$scene" "$SMOKE_MAX_IMAGES" "$UNOP_YCBV" "$SEG_ROOT" "$(obj_tag_for_scene "$scene")" <<'PY'
import json
import sys
from pathlib import Path

scene = int(sys.argv[1])
max_images = int(sys.argv[2])
ycbv = Path(sys.argv[3])
seg = Path(sys.argv[4])
obj_tag = sys.argv[5]

full_target = ycbv / f"test_targets_bop19_scene{scene}_allframes_objs{obj_tag}.json"
full_ref = ycbv / f"test_ref_targets_scene{scene}_allframes_objs{obj_tag}_generated.json"
full_det = seg / f"scene{scene}_unopose_gtmask_detections_allframes_objs{obj_tag}.json"
dst_target = ycbv / f"test_targets_bop19_scene{scene}_smoke{max_images}_objs{obj_tag}.json"
dst_ref = ycbv / f"test_ref_targets_scene{scene}_smoke{max_images}_objs{obj_tag}_generated.json"
dst_det = seg / f"scene{scene}_unopose_gtmask_detections_smoke{max_images}_objs{obj_tag}.json"

targets = json.load(open(full_target))
ref_targets = json.load(open(full_ref))
dets = json.load(open(full_det))
images = sorted({int(t["im_id"]) for t in targets})[:max_images]
image_set = set(images)

targets = [t for t in targets if int(t["im_id"]) in image_set]
ref_targets = [t for t in ref_targets if int(t["im_id"]) in image_set]
dets = [d for d in dets if int(d["image_id"]) in image_set]
for i, det in enumerate(dets):
    det["id"] = i

for path, data in [(dst_target, targets), (dst_ref, ref_targets), (dst_det, dets)]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")

print(json.dumps({
    "scene_id": scene,
    "images": images,
    "targets": len(targets),
    "ref_targets": len(ref_targets),
    "detections": len(dets),
    "target_path": str(dst_target),
    "ref_path": str(dst_ref),
    "det_path": str(dst_det),
}, indent=2))
PY
  status "$scene" prepare_smoke "done"
}

prepare_inputs_if_needed() {
  if [[ "$SMOKE" == 1 ]]; then
    prepare_smoke_inputs_if_needed "$1"
  else
    prepare_full_inputs_if_needed "$1"
  fi
}

run_baseline_if_needed() {
  local scene=$1
  local csv
  csv=$(baseline_csv "$scene")
  if [[ -f "$csv" ]]; then
    status "$scene" baseline "skip"
    return
  fi
  status "$scene" baseline "start"
  "$UNOP_PY" /private/UNOPose/core/unopose/main_unopose.py \
    --config-file "$CFG" \
    --num-gpus 1 \
    test.save_results_only=True \
    misc.load_from="$CKPT" \
    misc.output_dir="$BASELINE_OUT_ROOT" \
    misc.exp_name="$(exp_name_for_scene "$scene")" \
    dataloader.test.dataset.cfg.ref_targets_name="$(ref_name_for_scene "$scene")" \
    dataloader.test.dataset.detetion_path="$(det_path_for_scene "$scene")" \
    dataloader.test.num_workers=4 \
    test.instance_batch_size=16
  status "$scene" baseline "done"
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
    status "$scene" proxy_mesh "skip"
    return
  fi
  status "$scene" proxy_mesh "start"
  for obj in "${obj_array[@]}"; do
    local obj_name
    obj_name=$(printf "ob_%07d" "$obj")
    local fused="$gen_root/$obj_name/${obj_name}_fused.ply"
    if [[ -f "$fused" ]]; then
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
  "$POINT2CAD_PY" /private/point2cad/tools/build_proxy_mesh_baseline.py \
    --input_root "$gen_root" \
    --out_root "$mesh_root" \
    --object_ids "$objects" \
    --methods ball_pivoting \
    --normal_radius 0.012 \
    --normal_max_nn 40 \
    --bpa_radii 0.004,0.008,0.012,0.018 \
    --smooth_iterations 1
  status "$scene" proxy_mesh "done"
}

run_scene() {
  local scene=$1
  status "$scene" scene "start"
  local objects
  case "$scene" in
    55) objects="1,3,4,12,14,16" ;;
    56) objects="1,10,11,15" ;;
    57) objects="4,12,18,20,21" ;;
    58) objects="3,7,8,11" ;;
    59) objects="2,4,6,9,15,18" ;;
    *) echo "unknown scene $scene" >&2; return 1 ;;
  esac
  local targets
  targets=$(target_path_for_scene "$scene")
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

  prepare_inputs_if_needed "$scene"
  run_baseline_if_needed "$scene"

  mkdir -p "$scene_out" "$baseline_eval_dir"
  write_headered_bop_csv "$(baseline_csv "$scene")" "$init_csv"
  cp "$init_csv" "$baseline_eval_dir/baseline${scene}full_ycbv-test.csv"

  build_proxy_meshes_if_needed "$scene" "$objects"

  if [[ ! -f "$candidates_dir/all_candidates_ycbv-test.csv" ]]; then
    status "$scene" candidate_refine "start"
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
    status "$scene" candidate_refine "done"
  else
    status "$scene" candidate_refine "skip"
  fi

  ln -sf "$candidates_dir/all_candidates_ycbv-test.csv" "$candidates_dir/allcandidates_ycbv-test.csv"

  if [[ ! -f "$allcand_eval/allcandidates_ycbv-test/error=mspd_ntop=0/errors_${scene_padded}.json" || ! -f "$allcand_eval/allcandidates_ycbv-test/error=vsd_ntop=0_delta=15.000_tau=0.500/errors_${scene_padded}.json" ]]; then
    status "$scene" allcandidate_eval "start_true_ntop0"
    run_allcandidate_error_eval "$candidates_dir" "$allcand_eval" "$targets_file"
    status "$scene" allcandidate_eval "done_true_ntop0"
  else
    status "$scene" allcandidate_eval "skip_true_ntop0"
  fi

  if [[ ! -f "$candidates_dir/candidate_geometry_metrics.csv" ]]; then
    status "$scene" geometry_metrics "start"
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
    status "$scene" geometry_metrics "done"
  else
    status "$scene" geometry_metrics "skip"
  fi

  local policy_dir="$candidates_dir/geometry_policy_exports"
  if [[ ! -f "$policy_dir/mask_recall_ycbv-test.csv" ]]; then
    status "$scene" fakefine_export "start"
    "$FP_PY" /private/FoundationPose/tools/export_geometry_policy_csv.py \
      --candidates_csv "$candidates_dir/all_candidates_ycbv-test.csv" \
      --metrics_csv "$candidates_dir/candidate_geometry_metrics.csv" \
      --targets_json "$targets" \
      --out_dir "$policy_dir" \
      --policies mask_recall
    status "$scene" fakefine_export "done"
  else
    status "$scene" fakefine_export "skip"
  fi
  cp "$policy_dir/mask_recall_ycbv-test.csv" "$baseline_eval_dir/fakefine${scene}full_ycbv-test.csv"

  if [[ ! -f "$upper_dir/fakeupper${scene}full_ycbv-test.csv" ]]; then
    status "$scene" fakeupper_export "start"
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
    status "$scene" fakeupper_export "done"
  else
    status "$scene" fakeupper_export "skip"
  fi

  if [[ ! -f "$selected_eval_cpp/baseline${scene}full_ycbv-test/scores_bop19.json" || ! -f "$selected_eval_cpp/fakefine${scene}full_ycbv-test/scores_bop19.json" ]]; then
    status "$scene" selected_eval "start"
    run_eval "$baseline_eval_dir" "$selected_eval_cpp" "baseline${scene}full_ycbv-test.csv,fakefine${scene}full_ycbv-test.csv" "$targets_file"
    status "$scene" selected_eval "done"
  else
    status "$scene" selected_eval "skip"
  fi

  if [[ ! -f "$upper_eval_cpp/fakeupper${scene}full_ycbv-test/scores_bop19.json" ]]; then
    status "$scene" fakeupper_eval "start"
    run_eval "$upper_dir" "$upper_eval_cpp" "fakeupper${scene}full_ycbv-test.csv" "$targets_file"
    status "$scene" fakeupper_eval "done"
  else
    status "$scene" fakeupper_eval "skip"
  fi

  status "$scene" scene "done"
}

if [[ "$SMOKE" == 1 ]]; then
  SCENES="$SMOKE_SCENES"
else
  SCENES="55 56 57 58 59"
fi

echo "Started scene55-59 fake refinement/upper run at $(date -Is), SMOKE=$SMOKE, SCENES=$SCENES" | tee -a "$STATUS_FILE"
for scene in $SCENES; do
  run_scene "$scene"
done
echo "Finished scene55-59 fake refinement/upper run at $(date -Is), SMOKE=$SMOKE" | tee -a "$STATUS_FILE"
