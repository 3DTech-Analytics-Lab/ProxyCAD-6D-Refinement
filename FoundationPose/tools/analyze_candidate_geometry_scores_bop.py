#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import trimesh

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
sys.path.append(str(CODE_DIR / 'mycpp/build'))

from Utils import make_mesh_tensors, nvdiffrast_render, set_seed  # noqa: E402
from datareader import get_bop_reader  # noqa: E402
try:
    import nvdiffrast.torch as dr
except Exception:
    dr = None

MSSD_THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
MSPD_THRESHOLDS = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset_root', required=True)
    p.add_argument('--dataset_name', default='auto')
    p.add_argument('--candidates_csv', required=True)
    p.add_argument('--targets_json', required=True)
    p.add_argument('--cad_root', required=True)
    p.add_argument('--cad_mesh_rel', default='gt_model/model.obj')
    p.add_argument('--mssd_errors', required=True)
    p.add_argument('--mspd_errors', required=True)
    p.add_argument('--models_info', required=True)
    p.add_argument('--out_json', required=True)
    p.add_argument('--out_csv', required=True)
    p.add_argument('--zfar', type=float, default=1.5)
    p.add_argument('--depth_threshold_m', type=float, default=0.01)
    p.add_argument('--batch_size', type=int, default=64)
    return p.parse_args()


def parse_pose_row(row):
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = np.fromstring(row['R'], sep=' ', dtype=np.float32).reshape(3, 3)
    pose[:3, 3] = np.fromstring(row['t'], sep=' ', dtype=np.float32) / 1000.0
    return pose


def load_candidate_rows(path):
    groups = defaultdict(list)
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            key = (int(row['scene_id']), int(row['im_id']), int(row['obj_id']))
            groups[key].append({
                'score': float(row['score']),
                'pose': parse_pose_row(row),
            })
    return dict(groups)


def load_targets(path):
    targets = json.loads(Path(path).read_text())
    return [(int(t['scene_id']), int(t['im_id']), int(t['obj_id'])) for t in targets for _ in range(int(t.get('inst_count', 1)))]


def load_errors(path, normalize_by_diameter, diameters):
    out = defaultdict(list)
    path = Path(path)
    scene_from_file = None
    stem = path.stem
    if stem.startswith('errors_'):
        scene_from_file = int(stem.split('_', 1)[1])
    for item in json.loads(path.read_text()):
        scene_id = int(item.get('scene_id', scene_from_file))
        key = (scene_id, int(item['im_id']), int(item['obj_id']))
        vals = []
        for gt_errors in item['errors'].values():
            vals.extend(float(v) for v in gt_errors)
        err = min(vals) if vals else math.inf
        if normalize_by_diameter:
            err /= diameters[key[2]]
        out[key].append((int(item['est_id']), err))
    return {k: [err for _, err in sorted(v)] for k, v in out.items()}


def ar_from_errors(errors_by_target, targets, thresholds):
    vals = [errors_by_target.get(k, math.inf) for k in targets]
    return float(np.mean([sum(v <= th for v in vals) / len(vals) for th in thresholds]))


def choose_indices(metrics_by_target, groups, policy):
    choice = {}
    for key, metrics in metrics_by_target.items():
        scores = np.asarray([c['score'] for c in groups[key]], dtype=np.float64)
        if policy == 'fp_scorer':
            idx = int(np.argmax(scores))
        elif policy == 'mask_iou':
            idx = int(np.argmax([m['mask_iou'] for m in metrics]))
        elif policy == 'mask_recall':
            idx = int(np.argmax([m['mask_recall'] for m in metrics]))
        elif policy == 'depth_mae':
            vals = [m['depth_mae'] if np.isfinite(m['depth_mae']) else 1e9 for m in metrics]
            idx = int(np.argmin(vals))
        elif policy == 'depth_inlier':
            idx = int(np.argmax([m['depth_inlier_frac'] for m in metrics]))
        elif policy == 'depth_coverage':
            idx = int(np.argmax([m['depth_coverage'] for m in metrics]))
        elif policy == 'combo_v1':
            vals = []
            for m, s in zip(metrics, scores):
                mae = m['depth_mae'] if np.isfinite(m['depth_mae']) else 0.2
                vals.append(2.0*m['depth_inlier_frac'] + 1.0*m['mask_iou'] + 0.5*m['depth_coverage'] - 2.0*mae + 0.01*s)
            idx = int(np.argmax(vals))
        else:
            raise ValueError(policy)
        choice[key] = idx
    return choice


def eval_choice(choice, mssd_errors, mspd_errors, targets):
    picked_mssd = {}
    picked_mspd = {}
    for key in targets:
        idx = choice.get(key, 0)
        picked_mssd[key] = mssd_errors[key][idx] if key in mssd_errors and idx < len(mssd_errors[key]) else math.inf
        picked_mspd[key] = mspd_errors[key][idx] if key in mspd_errors and idx < len(mspd_errors[key]) else math.inf
    ar_mssd = ar_from_errors(picked_mssd, targets, MSSD_THRESHOLDS)
    ar_mspd = ar_from_errors(picked_mspd, targets, MSPD_THRESHOLDS)
    return {'ar_mssd': ar_mssd, 'ar_mspd': ar_mspd, 'ar_no_vsd': float((ar_mssd + ar_mspd) / 2.0)}


def load_mesh(cad_root, cad_mesh_rel, obj_id):
    mesh_path = Path(cad_root) / f'ob_{obj_id:07d}' / cad_mesh_rel
    mesh = trimesh.load(str(mesh_path), process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    return mesh


def compute_metrics_for_group(reader, mesh, mesh_tensors, glctx, key, candidates, depth_threshold_m, batch_size):
    scene_id, im_id, obj_id = key
    id_str = f'{im_id:06d}'
    i_frame = reader.id_strs.index(id_str)
    depth_obs = reader.get_depth(i_frame)
    mask = reader.get_mask(i_frame, obj_id, type='mask_visib')
    if mask is None:
        mask = np.zeros_like(depth_obs, dtype=bool)
    mask = mask.astype(bool)
    obs_valid = depth_obs > 0.001
    H, W = depth_obs.shape
    K = reader.get_K(i_frame).astype(np.float32) if hasattr(reader, 'get_K') else reader.K.astype(np.float32)

    poses = np.stack([c['pose'] for c in candidates], axis=0).astype(np.float32)
    metrics = []
    for start in range(0, len(poses), batch_size):
        batch = torch.as_tensor(poses[start:start+batch_size], dtype=torch.float32, device='cuda')
        extra = {}
        _, depth_r, _ = nvdiffrast_render(K=K, H=H, W=W, ob_in_cams=batch, glctx=glctx, mesh=mesh, mesh_tensors=mesh_tensors, output_size=np.asarray([H, W]), extra=extra)
        depth_np = depth_r.detach().cpu().numpy()
        for d in depth_np:
            render_mask = d > 0.001
            inter = render_mask & mask
            union = render_mask | mask
            mask_iou = float(inter.sum() / union.sum()) if union.sum() else 0.0
            mask_precision = float(inter.sum() / render_mask.sum()) if render_mask.sum() else 0.0
            mask_recall = float(inter.sum() / mask.sum()) if mask.sum() else 0.0

            valid = render_mask & mask & obs_valid
            if valid.sum() > 0:
                absdiff = np.abs(d[valid] - depth_obs[valid])
                depth_mae = float(absdiff.mean())
                depth_median = float(np.median(absdiff))
                inlier = absdiff < depth_threshold_m
                depth_inlier_frac = float(inlier.mean())
                depth_coverage = float(inlier.sum() / mask.sum()) if mask.sum() else 0.0
            else:
                depth_mae = math.inf
                depth_median = math.inf
                depth_inlier_frac = 0.0
                depth_coverage = 0.0
            metrics.append({
                'mask_iou': mask_iou,
                'mask_precision': mask_precision,
                'mask_recall': mask_recall,
                'depth_mae': depth_mae,
                'depth_median': depth_median,
                'depth_inlier_frac': depth_inlier_frac,
                'depth_coverage': depth_coverage,
                'render_area': int(render_mask.sum()),
                'mask_area': int(mask.sum()),
            })
    return metrics


def main():
    args = parse_args()
    dataset_root = Path(args.dataset_root).resolve()
    os.environ['YCB_VIDEO_DIR'] = str(dataset_root)
    os.environ['BOP_DIR'] = str(dataset_root.parent)
    set_seed(0)
    torch.cuda.set_device(0)
    glctx = dr.RasterizeCudaContext() if dr is not None else None

    print('loading targets', flush=True)
    targets = load_targets(args.targets_json)
    print(f'loaded {len(targets)} targets', flush=True)
    print('loading candidates', flush=True)
    groups = load_candidate_rows(args.candidates_csv)
    print(f'loaded {sum(len(v) for v in groups.values())} candidates in {len(groups)} groups', flush=True)
    print('loading models_info and errors', flush=True)
    models_info = json.loads(Path(args.models_info).read_text())
    diameters = {int(k): float(v['diameter']) for k, v in models_info.items()}
    mssd_errors = load_errors(args.mssd_errors, True, diameters)
    print(f'loaded mssd errors for {len(mssd_errors)} groups', flush=True)
    mspd_errors = load_errors(args.mspd_errors, False, diameters)
    print(f'loaded mspd errors for {len(mspd_errors)} groups', flush=True)

    readers = {}
    mesh_cache = {}
    metrics_by_target = {}
    flat_rows = []

    for n, key in enumerate(targets):
        scene_id, im_id, obj_id = key
        if key not in groups:
            continue
        reader = readers.setdefault(scene_id, get_bop_reader(str(dataset_root / 'test' / f'{scene_id:06d}'), zfar=args.zfar))
        if obj_id not in mesh_cache:
            print(f'loading mesh obj={obj_id}', flush=True)
            mesh = load_mesh(args.cad_root, args.cad_mesh_rel, obj_id)
            mesh_cache[obj_id] = (mesh, make_mesh_tensors(mesh))
            print(f'loaded mesh obj={obj_id}', flush=True)
        mesh, mesh_tensors = mesh_cache[obj_id]
        metrics = compute_metrics_for_group(reader, mesh, mesh_tensors, glctx, key, groups[key], args.depth_threshold_m, args.batch_size)
        metrics_by_target[key] = metrics
        for idx, (cand, met) in enumerate(zip(groups[key], metrics)):
            row = {'scene_id': scene_id, 'im_id': im_id, 'obj_id': obj_id, 'cand_idx': idx, 'fp_score': cand['score']}
            row.update(met)
            if key in mssd_errors and idx < len(mssd_errors[key]):
                row['mssd_norm_error'] = mssd_errors[key][idx]
            if key in mspd_errors and idx < len(mspd_errors[key]):
                row['mspd_error'] = mspd_errors[key][idx]
            flat_rows.append(row)
        if (n + 1) % 10 == 0:
            print(f'processed {n+1}/{len(targets)} targets', flush=True)

    policies = ['fp_scorer', 'mask_iou', 'mask_recall', 'depth_mae', 'depth_inlier', 'depth_coverage', 'combo_v1']
    summary = {}
    for policy in policies:
        choice = choose_indices(metrics_by_target, groups, policy)
        summary[policy] = eval_choice(choice, mssd_errors, mspd_errors, targets)
        summary[policy]['changed_targets'] = int(sum(choice.get(k, 0) != 0 for k in targets))

    oracle_mssd = {k: min(mssd_errors[k]) for k in targets}
    oracle_mspd = {k: min(mspd_errors[k]) for k in targets}
    ar_mssd = ar_from_errors(oracle_mssd, targets, MSSD_THRESHOLDS)
    ar_mspd = ar_from_errors(oracle_mspd, targets, MSPD_THRESHOLDS)
    summary['oracle_per_metric'] = {'ar_mssd': ar_mssd, 'ar_mspd': ar_mspd, 'ar_no_vsd': float((ar_mssd + ar_mspd) / 2.0)}

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({'targets_count': len(targets), 'summary': summary}, indent=2) + '\n')

    out_csv = Path(args.out_csv)
    fields = sorted({k for row in flat_rows for k in row.keys()})
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(flat_rows)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
