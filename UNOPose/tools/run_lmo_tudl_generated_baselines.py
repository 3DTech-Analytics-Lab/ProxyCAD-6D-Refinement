#!/usr/bin/env python3
"""Generate consistent GT-mask/generated-pairing baselines for LM-O and TUD-L.

The script deliberately keeps the UNOPose network and checkpoint unchanged.
It only rebuilds the BOP targets, reference pairing, and detection inputs, then
invokes the project's normal save-results-only inference entry point.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from pycocotools import mask as mask_utils


ROOT = Path("/private/UNOPose")
BOP_ROOT = ROOT / "datasets" / "BOP_DATASETS"
SEG_ROOT = ROOT / "datasets" / "segmentation"
PY = Path("/private/conda_envs/unopose5090/bin/python")
SAVE_SCRIPT = ROOT / "core" / "unopose" / "save_unopose.sh"
CONFIG = ROOT / "configs" / "main_cfg.py"
CHECKPOINT = ROOT / "output" / "model_final.pth"
OUT_ROOT = ROOT / "output" / "generated_pairing_baselines_20261012"


def load_json(path: Path):
    with path.open("r") as f:
        return json.load(f)


def dump_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def encode_mask(mask: np.ndarray) -> dict:
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    counts = rle["counts"]
    if isinstance(counts, bytes):
        counts = counts.decode("ascii")
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": counts}


def bbox_from_mask(mask: np.ndarray, info: dict) -> list[float]:
    bbox = info.get("bbox_visib") or info.get("bbox_obj")
    if bbox is not None:
        return [float(v) for v in bbox]
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise RuntimeError("Encountered an empty visible mask without a bbox.")
    return [
        float(xs.min()),
        float(ys.min()),
        float(xs.max() - xs.min() + 1),
        float(ys.max() - ys.min() + 1),
    ]


def collect_refs(test_root: Path) -> dict[int, list[tuple[int, int]]]:
    refs: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for scene_dir in sorted(test_root.glob("[0-9][0-9][0-9][0-9][0-9][0-9]")):
        scene_id = int(scene_dir.name)
        gt = load_json(scene_dir / "scene_gt.json")
        for im_id_s in sorted(gt, key=lambda x: int(x)):
            im_id = int(im_id_s)
            seen: set[int] = set()
            for item in gt[im_id_s]:
                obj_id = int(item["obj_id"])
                if obj_id not in seen:
                    refs[obj_id].append((scene_id, im_id))
                    seen.add(obj_id)
    return refs


def pick_ref(
    refs: dict[int, list[tuple[int, int]]],
    scene_id: int,
    im_id: int,
    obj_id: int,
) -> tuple[int, int, str]:
    for ref_scene, ref_im in refs[obj_id]:
        if ref_scene != scene_id:
            return ref_scene, ref_im, "cross_test_scene"
    for ref_scene, ref_im in refs[obj_id]:
        if ref_im != im_id:
            return ref_scene, ref_im, "same_scene_different_image"
    if refs[obj_id]:
        ref_scene, ref_im = refs[obj_id][0]
        return ref_scene, ref_im, "same_image_fallback"
    raise RuntimeError(f"No reference image found for object {obj_id}.")


def build_inputs(dataset: str, scene_ids: list[int]) -> dict:
    dataset_root = BOP_ROOT / dataset
    test_root = dataset_root / "test"
    refs = collect_refs(test_root)

    targets = []
    ref_targets = []
    detections = []
    object_ids: set[int] = set()
    ref_modes: defaultdict[str, int] = defaultdict(int)
    det_id = 0

    for scene_id in scene_ids:
        scene_dir = test_root / f"{scene_id:06d}"
        gt = load_json(scene_dir / "scene_gt.json")
        gt_info = load_json(scene_dir / "scene_gt_info.json")

        for im_id_s in sorted(gt, key=lambda x: int(x)):
            im_id = int(im_id_s)
            inst_count: defaultdict[int, int] = defaultdict(int)
            for item in gt[im_id_s]:
                inst_count[int(item["obj_id"])] += 1
            for obj_id in sorted(inst_count):
                object_ids.add(obj_id)
                targets.append(
                    {
                        "scene_id": scene_id,
                        "im_id": im_id,
                        "obj_id": obj_id,
                        "inst_count": int(inst_count[obj_id]),
                    }
                )

            for gt_i, item in enumerate(gt[im_id_s]):
                obj_id = int(item["obj_id"])
                ref_scene, ref_im, ref_mode = pick_ref(refs, scene_id, im_id, obj_id)
                ref_modes[ref_mode] += 1
                ref_targets.append(
                    {
                        "scene_id": scene_id,
                        "im_id": im_id,
                        "obj_id": obj_id,
                        "ref_scene_id": ref_scene,
                        "ref_im_id": ref_im,
                    }
                )

                info = gt_info[im_id_s][gt_i]
                mask_path = scene_dir / "mask_visib" / f"{im_id:06d}_{gt_i:06d}.png"
                mask = imageio.imread(mask_path) > 0
                detections.append(
                    {
                        "scene_id": scene_id,
                        "image_id": im_id,
                        "category_id": obj_id,
                        "score": 1.0,
                        "bbox": bbox_from_mask(mask, info),
                        "segmentation": encode_mask(mask),
                        "time": 0.0,
                        "id": det_id,
                        "area": float(info.get("px_count_visib", int(mask.sum()))),
                        "iscrowd": 0,
                        "width": int(mask.shape[1]),
                        "height": int(mask.shape[0]),
                        "ignore": False,
                    }
                )
                det_id += 1

    tag = "_".join(str(x) for x in sorted(object_ids))
    if dataset == "lmo":
        suffix = f"scene2_allframes_objs{tag}"
    else:
        suffix = f"allscenes_allframes_objs{tag}"

    target_name = f"test_targets_bop19_{suffix}_generated.json"
    ref_name = f"test_ref_targets_bop19_{suffix}_generated.json"
    det_name = f"{dataset}_unopose_gtmask_detections_{suffix}.json"
    dataset_target = dataset_root / target_name
    dataset_ref = dataset_root / ref_name
    det_path = SEG_ROOT / det_name

    dump_json(dataset_target, targets)
    dump_json(dataset_ref, ref_targets)
    dump_json(det_path, detections)

    meta = {
        "dataset": dataset,
        "scene_ids": scene_ids,
        "object_ids": sorted(object_ids),
        "target_name": target_name,
        "ref_targets_name": ref_name,
        "detection_path": str(det_path),
        "target_rows": len(targets),
        "ref_target_rows": len(ref_targets),
        "detections_count": len(detections),
        "images": len({(d["scene_id"], d["image_id"]) for d in detections}),
        "ref_modes": dict(sorted(ref_modes.items())),
        "pairing_policy": [
            "cross_test_scene",
            "same_scene_different_image",
            "same_image_fallback",
        ],
    }
    return {
        "dataset": dataset,
        "target_path": dataset_target,
        "ref_path": dataset_ref,
        "target_name": target_name,
        "ref_name": ref_name,
        "det_path": det_path,
        "meta": meta,
    }


def output_csv(output_dir: Path, dataset: str, exp_name: str) -> Path:
    return output_dir / "inference_model_final" / dataset / f"result{exp_name}_{dataset}-test.csv"


def run_inference(dataset: str, inputs: dict, output_dir: Path, exp_name: str) -> Path:
    csv_path = output_csv(output_dir, dataset, exp_name)
    if csv_path.exists():
        print(f"[{dataset}] inference already complete: {csv_path}", flush=True)
        return csv_path

    output_dir.mkdir(parents=True, exist_ok=True)
    dump_json(output_dir / "generated_pairing_inputs_meta.json", inputs["meta"])
    cmd = [
        "bash",
        str(SAVE_SCRIPT),
        str(CONFIG),
        "0",
        str(CHECKPOINT),
        "test.save_results_only=True",
        f"misc.output_dir={output_dir}",
        f"misc.exp_name={exp_name}",
        f"dataloader.test.dataset.eval_dataset_name={dataset}",
        f"dataloader.test.dataset.cfg.ref_targets_name={inputs['ref_name']}",
        f"dataloader.test.dataset.detetion_path={inputs['det_path']}",
        "dataloader.test.num_workers=4",
        "test.instance_batch_size=16",
    ]
    env = os.environ.copy()
    env["PATH"] = f"{PY.parent}:{env.get('PATH', '')}"
    env["BOP_PATH"] = str(BOP_ROOT)
    env["PYTHONPATH"] = (
        f"{ROOT}:{ROOT / 'third_party' / 'bop_toolkit'}:"
        + env.get("PYTHONPATH", "")
    )
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    print(f"[{dataset}] starting inference", flush=True)
    print(" ".join(cmd), flush=True)
    with (output_dir / "run_generated_baseline.log").open("a") as log:
        subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    if not csv_path.exists():
        raise RuntimeError(f"{dataset} inference exited without producing {csv_path}")
    return csv_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["lmo", "tudl", "both"], default="both")
    ap.add_argument("--output-root", type=Path, default=OUT_ROOT)
    args = ap.parse_args()

    if not PY.exists():
        raise FileNotFoundError(PY)
    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)

    jobs = []
    if args.only in ("lmo", "both"):
        jobs.append(("lmo", [2], "generated_pairing_lmo"))
    if args.only in ("tudl", "both"):
        jobs.append(("tudl", [1, 2, 3], "generated_pairing_tudl"))

    args.output_root.mkdir(parents=True, exist_ok=True)
    dump_json(
        args.output_root / "run_config.json",
        {
            "checkpoint": str(CHECKPOINT),
            "jobs": [{"dataset": d, "scene_ids": s, "exp_name": e} for d, s, e in jobs],
        },
    )

    for dataset, scene_ids, exp_name in jobs:
        job_dir = args.output_root / dataset
        inputs = build_inputs(dataset, scene_ids)
        dump_json(job_dir / "generated_pairing_inputs_meta.json", inputs["meta"])
        print(json.dumps(inputs["meta"], indent=2), flush=True)
        run_inference(dataset, inputs, job_dir, exp_name)
        print(f"[{dataset}] done", flush=True)

    print("all requested generated-pairing baselines complete", flush=True)


if __name__ == "__main__":
    main()
