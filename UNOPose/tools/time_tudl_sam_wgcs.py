#!/usr/bin/env python3
"""Time the complete SAM-mask WGCS selection stage on the fixed TUD-L-60 set.

The script deliberately reuses the saved candidate pool and SAM masks from the
reported 60-target validation.  It measures proxy rendering with CUDA
synchronization, CPU feature extraction, and fixed-weight selection separately.
It does not time SAM generation, UNOPose, candidate generation, or model load.
"""

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import trimesh

FP = Path("/private/FoundationPose")
sys.path.insert(0, str(FP))
from Utils import make_mesh_tensors, nvdiffrast_render, set_seed  # noqa: E402
from datareader import get_bop_reader  # noqa: E402
import nvdiffrast.torch as dr  # noqa: E402

FEATURES = ("mask_iou", "mask_recall", "mask_precision", "depth_inlier_frac",
            "depth_coverage", "neg_depth_mae", "fp_score", "neg_area_log_abs")
WEIGHTS = np.asarray((-0.124870, 0.241000, 0.289090, -0.059660,
                      0.011560, 0.048320, 0.041380, -0.089660), dtype=np.float64)


def args_parse():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--candidates-csv", required=True)
    p.add_argument("--targets-json", required=True)
    p.add_argument("--cad-root", required=True)
    p.add_argument("--sam-masks-json", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--cad-mesh-rel", default="ball_pivoting_object_frame.ply")
    p.add_argument("--depth-threshold-m", type=float, default=0.01)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--warmup-targets", type=int, default=5)
    return p.parse_args()


def key(row):
    return int(row["scene_id"]), int(row["im_id"]), int(row["obj_id"])


def load_candidates(path):
    groups, fields = defaultdict(list), None
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        for row in reader:
            pose = np.eye(4, dtype=np.float32)
            pose[:3, :3] = np.fromstring(row["R"], sep=" ", dtype=np.float32).reshape(3, 3)
            pose[:3, 3] = np.fromstring(row["t"], sep=" ", dtype=np.float32) / 1000.0
            groups[key(row)].append((row, pose))
    return dict(groups), fields


def decode_rle(rle):
    h, w = map(int, rle["size"])
    flat = np.zeros(h * w, dtype=bool)
    start, value = 0, False
    for count in rle["counts"]:
        end = start + int(count)
        if value:
            flat[start:end] = True
        start, value = end, not value
    if start != flat.size:
        raise ValueError(f"invalid RLE length {start}, expected {flat.size}")
    return flat.reshape((h, w), order="F")


def load_masks(path):
    masks = {}
    for item in json.loads(Path(path).read_text()):
        masks[(int(item["scene_id"]), int(item["image_id"]), int(item["category_id"]))] = decode_rle(item["segmentation"])
    return masks


def norm_high(values):
    values = np.asarray(values, dtype=np.float64)
    good = np.isfinite(values)
    if not good.any():
        return np.zeros_like(values)
    values = values.copy()
    values[~good] = values[good].min()
    lo, hi = values.min(), values.max()
    return np.zeros_like(values) if hi <= lo else (values - lo) / (hi - lo)


def select(metrics):
    raw = [
        [m["mask_iou"] for m in metrics], [m["mask_recall"] for m in metrics],
        [m["mask_precision"] for m in metrics], [m["depth_inlier_frac"] for m in metrics],
        [m["depth_coverage"] for m in metrics], [-m["depth_mae"] for m in metrics],
        [m["fp_score"] for m in metrics],
        [-abs(math.log(m["render_area"] / m["mask_area"])) if m["render_area"] and m["mask_area"] else -math.inf for m in metrics],
    ]
    scores = sum(weight * norm_high(values) for weight, values in zip(WEIGHTS, raw))
    best = int(np.argmax(scores))
    return best if scores[best] >= scores[0] else 0, scores


def process(key_, group, mask, reader, mesh, tensors, glctx, threshold, batch_size):
    _, image_id, _ = key_
    frame = reader.id_strs.index(f"{image_id:06d}")
    depth_obs = reader.get_depth(frame)
    valid_obs = depth_obs > 0.001
    K = reader.get_K(frame).astype(np.float32)
    h, w = depth_obs.shape
    poses = np.stack([pose for _, pose in group]).astype(np.float32)
    rendered = []
    render_s = 0.0
    for start in range(0, len(poses), batch_size):
        batch = torch.as_tensor(poses[start:start + batch_size], dtype=torch.float32, device="cuda")
        torch.cuda.synchronize()
        tic = time.perf_counter()
        _, depth_r, _ = nvdiffrast_render(K=K, H=h, W=w, ob_in_cams=batch, glctx=glctx,
                                          mesh=mesh, mesh_tensors=tensors,
                                          output_size=np.asarray([h, w]), extra={})
        torch.cuda.synchronize()
        render_s += time.perf_counter() - tic
        rendered.extend(depth_r.detach().cpu().numpy())
    tic = time.perf_counter()
    metrics = []
    for (row, _), depth_r in zip(group, rendered):
        rmask = depth_r > 0.001
        inter = rmask & mask
        union = rmask | mask
        valid = rmask & mask & valid_obs
        if valid.any():
            diff = np.abs(depth_r[valid] - depth_obs[valid])
            depth_mae = float(diff.mean())
            inlier = diff < threshold
            inlier_frac = float(inlier.mean())
            coverage = float(inlier.sum() / mask.sum()) if mask.sum() else 0.0
        else:
            depth_mae, inlier_frac, coverage = math.inf, 0.0, 0.0
        metrics.append({
            "mask_iou": float(inter.sum() / union.sum()) if union.sum() else 0.0,
            "mask_precision": float(inter.sum() / rmask.sum()) if rmask.sum() else 0.0,
            "mask_recall": float(inter.sum() / mask.sum()) if mask.sum() else 0.0,
            "depth_mae": depth_mae, "depth_inlier_frac": inlier_frac,
            "depth_coverage": coverage, "render_area": int(rmask.sum()),
            "mask_area": int(mask.sum()), "fp_score": float(row["score"]),
        })
    features_s = time.perf_counter() - tic
    tic = time.perf_counter()
    choice, scores = select(metrics)
    selection_s = time.perf_counter() - tic
    return choice, metrics, scores, render_s, features_s, selection_s


def main():
    args = args_parse()
    os.environ["YCB_VIDEO_DIR"] = str(Path(args.dataset_root).resolve())
    os.environ["BOP_DIR"] = str(Path(args.dataset_root).resolve().parent)
    set_seed(0)
    torch.cuda.set_device(0)
    groups, fields = load_candidates(args.candidates_csv)
    targets = [(int(x["scene_id"]), int(x["im_id"]), int(x["obj_id"])) for x in json.loads(Path(args.targets_json).read_text())]
    masks = load_masks(args.sam_masks_json)
    missing = [k for k in targets if k not in groups or k not in masks]
    if missing:
        raise RuntimeError(f"missing candidate group or SAM mask: {missing[0]} ({len(missing)} total)")
    if any(len(groups[k]) != 20 for k in targets):
        raise RuntimeError("each target must have exactly 20 candidates")
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=False)
    glctx = dr.RasterizeCudaContext()
    readers, meshes = {}, {}
    for k in targets[:args.warmup_targets]:
        sid, _, oid = k
        reader = readers.setdefault(sid, get_bop_reader(str(Path(args.dataset_root) / "test" / f"{sid:06d}")))
        if oid not in meshes:
            mesh = trimesh.load(Path(args.cad_root) / f"ob_{oid:07d}" / args.cad_mesh_rel, process=False)
            meshes[oid] = (mesh, make_mesh_tensors(mesh))
        process(k, groups[k], masks[k], reader, *meshes[oid], glctx, args.depth_threshold_m, args.batch_size)
    rows, selected, timing = [], [], []
    for n, k in enumerate(targets, 1):
        sid, _, oid = k
        reader = readers.setdefault(sid, get_bop_reader(str(Path(args.dataset_root) / "test" / f"{sid:06d}")))
        if oid not in meshes:
            mesh = trimesh.load(Path(args.cad_root) / f"ob_{oid:07d}" / args.cad_mesh_rel, process=False)
            meshes[oid] = (mesh, make_mesh_tensors(mesh))
        choice, metrics, scores, render_s, feature_s, select_s = process(k, groups[k], masks[k], reader, *meshes[oid], glctx, args.depth_threshold_m, args.batch_size)
        selected.append(groups[k][choice][0])
        for idx, metric in enumerate(metrics):
            rows.append({"scene_id": sid, "im_id": k[1], "obj_id": oid, "cand_idx": idx, "wgcs_score": float(scores[idx]), **metric})
        timing.append({"scene_id": sid, "im_id": k[1], "obj_id": oid, "render_s": render_s, "feature_cpu_s": feature_s, "selection_s": select_s, "wgcs_total_s": render_s + feature_s + select_s, "selected_idx": choice})
        print(f"processed {n}/{len(targets)}", flush=True)
    with (out / "selected_tudl-test.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(selected)
    with (out / "candidate_geometry_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    with (out / "per_target_timing.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(timing[0])); writer.writeheader(); writer.writerows(timing)
    values = {name: np.asarray([r[name] for r in timing], dtype=float) for name in ("render_s", "feature_cpu_s", "selection_s", "wgcs_total_s")}
    summary = {"targets": len(targets), "candidates_per_target": 20, "warmup_targets": args.warmup_targets,
               "inclusion": "proxy rendering + CPU geometric features + fixed WGCS selection; excludes SAM, UNOPose, candidate generation, and model/mesh loading",
               "seconds_per_target": {name: {"mean": float(v.mean()), "median": float(np.median(v)), "p95": float(np.quantile(v, .95))} for name, v in values.items()}}
    (out / "timing_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
