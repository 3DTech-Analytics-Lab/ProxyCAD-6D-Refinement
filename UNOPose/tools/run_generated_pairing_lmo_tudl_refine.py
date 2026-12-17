#!/usr/bin/env python3
"""Run fixed-Scheme-C proxy refinement on generated-pairing LMO and TUD-L.

The input pose CSVs are the generated-pairing baselines produced by
run_lmo_tudl_generated_baselines.py.  The UNOPose network is not changed.
This script uses the generic BOP reader, a 20-candidate proxy refinement
pool, geometry metrics, the frozen Scheme C selector, and official BOP19
evaluation.  Datasets are processed strictly in LMO -> TUD-L order.
"""

import json
import csv
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path("/private")
UNOP = ROOT / "UNOPose"
FP = ROOT / "FoundationPose"
DATASETS = UNOP / "datasets/BOP_DATASETS"
FP_DATASETS = FP / "datasets"
PY = ROOT / "conda_envs/foundationpose/bin/python"
UNOP_PY = ROOT / "conda_envs/unopose5090/bin/python"
REFINE = FP / "tools/refine_bop_candidates_with_cad.py"
GEOM = FP / "tools/analyze_candidate_geometry_scores_bop.py"
WEIGHTED = FP / "tools/export_weighted_geometry_policy_csv.py"
EVAL_ERRORS = UNOP / "third_party/bop_toolkit/scripts/eval_calc_errors.py"
EVAL_POSE = UNOP / "third_party/bop_toolkit/scripts/eval_bop19_pose.py"

STAMP = "20261012"
OUT_ROOT = UNOP / "output" / f"generated_pairing_refine_{STAMP}"

COMMON_PATH = (
    f"{ROOT}/conda_envs/foundationpose/bin:"
    "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
)
EVAL_LD = (
    f"{ROOT}/osmesa_runtime/root/usr/lib/x86_64-linux-gnu:"
    f"{ROOT}/osmesa_runtime/root/usr/lib"
)
EVAL_PYTHONPATH = ":".join(
    [
        str(ROOT / "conda_pkgs/termcolor-3.3.0-pyhd8ed1ab_0/site-packages"),
        str(ROOT / "conda_pkgs/pytz-2026.3.post1-pyhcf101f3_0/site-packages"),
        str(ROOT / "conda_pkgs/pypng-0.20220715.0-pyhd8ed1ab_1/site-packages"),
        str(ROOT / "conda_pkgs/imageio-2.37.0-pyhfb79c49_0/site-packages"),
        str(ROOT / "conda_pkgs/tqdm-4.69.1-pyh8f84b5b_0/site-packages"),
        str(ROOT / "bop_renderer/build_pybind303_cpp14"),
        str(UNOP / "third_party/bop_toolkit"),
        str(UNOP),
    ]
)

DATASET_CONFIG = {
    "lmo": {
        "dataset_root": DATASETS / "lmo",
        "dataset_name": "lmo",
        "bop_root": DATASETS,
        "init_csv": (
            UNOP
            / "output/generated_pairing_baselines_20261012/lmo/"
            "inference_model_final/lmo/genpairlmo_lmo-test.csv"
        ),
        "targets": DATASETS / "lmo/test_targets_bop19_scene2_allframes_objs1_5_6_8_9_10_11_12_generated.json",
        "objects": "1,5,6,8,9,10,11,12",
        "cad_root": ROOT / "point2cad/proxy_mesh_baselines/lmo_train_ref16_direct_observed",
        "cad_mesh_rel": "gt_model/model.obj",
        "models_info": DATASETS / "lmo/models_eval/models_info.json",
        "suffix": "lmo-test",
    },
    "tudl": {
        "dataset_root": DATASETS / "tudl",
        "dataset_name": "tudl",
        "bop_root": DATASETS,
        "init_csv": (
            UNOP
            / "output/generated_pairing_baselines_20261012/tudl/"
            "inference_model_final/tudl/genpairtudl_tudl-test.csv"
        ),
        "targets": DATASETS / "tudl/test_targets_bop19_allscenes_allframes_objs1_2_3_generated.json",
        "objects": "1,2,3",
        "cad_root": ROOT / "point2cad/proxy_mesh_baselines/tudl_train_ref16_direct_observed",
        "cad_mesh_rel": "ball_pivoting_object_frame.ply",
        "models_info": DATASETS / "tudl/models_eval/models_info.json",
        "suffix": "tudl-test",
    },
}


def log(message):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def env_refine():
    env = os.environ.copy()
    env.update(
        {
            "PATH": COMMON_PATH,
            "CUDA_VISIBLE_DEVICES": "0",
            "PYTHONPATH": f"{ROOT}/nvdiffrast_sm120:{FP}",
            "BOP_DIR": str(DATASETS),
        }
    )
    return env


def env_eval():
    env = os.environ.copy()
    env.update(
        {
            "PATH": COMMON_PATH,
            "BOP_PATH": str(DATASETS),
            "LD_LIBRARY_PATH": EVAL_LD,
            "PYTHONPATH": EVAL_PYTHONPATH,
        }
    )
    return env


def run(cmd, env, cwd):
    log("$ " + " ".join(str(x) for x in cmd))
    subprocess.run([str(x) for x in cmd], env=env, cwd=str(cwd), check=True)


def run_if_missing(output, cmd, env, cwd):
    if Path(output).exists():
        log(f"skip existing: {output}")
        return
    run(cmd, env, cwd)


def available_targets(init_csv, targets, output):
    """Keep only target keys for which the generated baseline has a pose."""
    if output.exists():
        return output
    available = set()
    with Path(init_csv).open(newline="") as handle:
        first = handle.readline()
        handle.seek(0)
        if first.lstrip().startswith("scene_id"):
            reader = csv.DictReader(handle)
            for row in reader:
                available.add((int(row["scene_id"]), int(row["im_id"]), int(row["obj_id"])))
        else:
            reader = csv.reader(handle)
            for row in reader:
                if row:
                    available.add((int(row[0]), int(row[1]), int(row[2])))
    source = json.loads(Path(targets).read_text())
    kept = [
        item
        for item in source
        if (int(item["scene_id"]), int(item["im_id"]), int(item["obj_id"])) in available
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(kept, indent=2) + "\n")
    log(
        f"wrote available targets: {output} "
        f"kept={len(kept)} source={len(source)} missing={len(source)-len(kept)}"
    )
    return output


def score_all_candidates(cfg, work, targets_path):
    candidate_dir = work / "candidates"
    eval_dir = work / "candidate_eval"
    candidate_csv = candidate_dir / f"allcandidates_{cfg['suffix']}.csv"
    eval_root = eval_dir / candidate_csv.stem
    for error_type in ("mssd", "mspd", "vsd"):
        expected = eval_root / (
            f"error={error_type}_ntop=0"
            if error_type != "vsd"
            else "error=vsd_ntop=0_delta=15.000_tau=0.500"
        )
        if expected.exists():
            log(f"skip existing candidate {error_type}: {expected}")
            continue
        cmd = [
            PY,
            EVAL_ERRORS,
            "--n_top=0",
            f"--error_type={error_type}",
            f"--result_filenames={candidate_csv.name}",
            "--renderer_type=cpp",
            f"--results_path={candidate_dir}",
            f"--eval_path={eval_dir}",
            f"--targets_filename={targets_path}",
            "--max_sym_disc_step=0.01",
            "--skip_missing=1",
        ]
        if error_type == "vsd":
            cmd += [
                f"--vsd_deltas={cfg['dataset_name']}:15",
                "--vsd_taus=0.05,0.1,0.15000000000000002,0.2,0.25,0.3,0.35000000000000003,0.4,0.45,0.5",
                "--vsd_normalized_by_diameter=True",
            ]
        run(cmd, env_eval(), FP)


def process_dataset(name):
    cfg = DATASET_CONFIG[name]
    work = OUT_ROOT / name
    candidate_dir = work / "candidates"
    metrics_dir = work / "geometry"
    policy_dir = work / "policies"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    policy_dir.mkdir(parents=True, exist_ok=True)

    if not cfg["init_csv"].exists():
        raise FileNotFoundError(cfg["init_csv"])
    if not cfg["targets"].exists():
        raise FileNotFoundError(cfg["targets"])
    if not cfg["cad_root"].exists():
        raise FileNotFoundError(cfg["cad_root"])

    refine_targets = available_targets(
        cfg["init_csv"], cfg["targets"], work / f"targets_baseline_available_{name}.json"
    )
    all_candidates = candidate_dir / f"allcandidates_{cfg['suffix']}.csv"
    log(f"===== {name.upper()} generated-pairing refinement =====")
    run_if_missing(
        all_candidates,
        [
            PY,
            REFINE,
            "--dataset_root",
            cfg["dataset_root"],
            "--dataset_name",
            cfg["dataset_name"],
            "--init_csv",
            cfg["init_csv"],
            "--targets_json",
            refine_targets,
            "--cad_root",
            cfg["cad_root"],
            "--cad_mesh_rel",
            cfg["cad_mesh_rel"],
            "--out_dir",
            candidate_dir,
            "--object_ids",
            cfg["objects"],
            "--iteration",
            "1",
            "--diameter_mode",
            "mesh",
            "--rot_degs",
            "5,10",
            "--trans_steps_m",
            "0.01",
            "--include_init_candidate",
            "1",
            "--export_csv_name",
            f"selected_{cfg['suffix']}.csv",
            "--bop_csv_name",
            f"fpscorer_{cfg['suffix']}.csv",
            "--all_candidates_csv_name",
            all_candidates.name,
            "--resume",
            "1",
            "--flush_every",
            "25",
            "--duplicate_pose_policy",
            "best_score",
        ],
        env_refine(),
        FP,
    )

    score_all_candidates(cfg, work, refine_targets)

    error_root = work / "candidate_eval" / all_candidates.stem
    mssd_errors = error_root / "error=mssd_ntop=0" / "errors_000002.json"
    mspd_errors = error_root / "error=mspd_ntop=0" / "errors_000002.json"
    if name == "tudl":
        mssd_errors = error_root / "error=mssd_ntop=0" / "errors_000001.json"
        mspd_errors = error_root / "error=mspd_ntop=0" / "errors_000001.json"
    # The geometry script accepts one error file. For multi-scene TUD-L, use
    # merged files assembled below; LMO has only scene 2.
    merged_mssd = work / "candidate_eval" / "mssd_errors.json"
    merged_mspd = work / "candidate_eval" / "mspd_errors.json"
    merge_error_files(error_root, "mssd", merged_mssd)
    merge_error_files(error_root, "mspd", merged_mspd)

    metrics_csv = metrics_dir / "candidate_geometry_metrics.csv"
    summary_json = metrics_dir / "candidate_geometry_summary.json"
    run_if_missing(
        metrics_csv,
        [
            PY,
            GEOM,
            "--dataset_root",
            cfg["dataset_root"],
            "--dataset_name",
            cfg["dataset_name"],
            "--candidates_csv",
            all_candidates,
            "--targets_json",
            refine_targets,
            "--cad_root",
            cfg["cad_root"],
            "--cad_mesh_rel",
            cfg["cad_mesh_rel"],
            "--mssd_errors",
            merged_mssd,
            "--mspd_errors",
            merged_mspd,
            "--models_info",
            cfg["models_info"],
            "--out_json",
            summary_json,
            "--out_csv",
            metrics_csv,
            "--batch_size",
            "64",
        ],
        env_refine(),
        FP,
    )

    scheme_csv = policy_dir / f"wtransC_{cfg['suffix']}.csv"
    run_if_missing(
        scheme_csv,
        [
            PY,
            WEIGHTED,
            "--candidates_csv",
            all_candidates,
            "--metrics_csv",
            metrics_csv,
            "--targets_json",
            refine_targets,
            "--out_dir",
            policy_dir,
            "--dataset_suffix",
            cfg["suffix"],
            "--policies",
            "wtransC",
            "--margin",
            "0",
        ],
        env_refine(),
        FP,
    )

    final_eval = work / "final_eval"
    final_score = final_eval / f"wtransC_{cfg['suffix']}" / "scores_bop19.json"
    run_if_missing(
        final_score,
        [
            UNOP_PY,
            EVAL_POSE,
            "--renderer_type=cpp",
            f"--result_filenames={scheme_csv.name}",
            f"--results_path={policy_dir}",
            f"--eval_path={final_eval}",
            f"--targets_filename={cfg['targets']}",
        ],
        env_eval(),
        UNOP,
    )
    log(f"{name} final scores: {json.loads(final_score.read_text())}")


def merge_error_files(error_root, error_type, output):
    """Merge per-scene errors and inject scene_id when omitted by the toolkit."""
    pattern = f"error={error_type}_ntop=0/errors_*.json"
    paths = sorted(error_root.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"no {error_type} error files under {error_root}")
    if output.exists():
        try:
            existing = json.loads(output.read_text())
            if all(item.get("scene_id") is not None for item in existing):
                return
        except (OSError, json.JSONDecodeError, AttributeError):
            pass
    merged = []
    for path in paths:
        scene_id = int(path.stem.split("_", 1)[1])
        for item in json.loads(path.read_text()):
            if item.get("scene_id") is None:
                item["scene_id"] = scene_id
            merged.append(item)
    output.write_text(json.dumps(merged))


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    for name in ("lmo", "tudl"):
        process_dataset(name)
    log(f"all done elapsed_minutes={(time.time() - started) / 60:.1f}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log(f"FAILED: {exc}")
        raise
