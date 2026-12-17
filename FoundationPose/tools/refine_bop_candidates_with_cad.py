#!/usr/bin/env python3
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
import yaml

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
sys.path.append(str(CODE_DIR / 'mycpp/build'))

from Utils import (  # noqa: E402
    NestDict,
    compute_mesh_diameter,
    depth2xyzmap,
    euler_matrix,
    make_mesh_tensors,
    make_yaml_dumpable,
    set_seed,
)
from datareader import get_bop_reader  # noqa: E402
from learning.training.predict_pose_refine import PoseRefinePredictor  # noqa: E402
from learning.training.predict_score import ScorePredictor  # noqa: E402
try:
    import nvdiffrast.torch as dr
except Exception:
    dr = None


def parse_args():
    parser = argparse.ArgumentParser(description='Generate CAD-refined local pose candidates and select with scorer.')
    parser.add_argument('--dataset_root', required=True)
    parser.add_argument('--dataset_name', default='auto')
    parser.add_argument('--init_csv', required=True)
    parser.add_argument('--targets_json', required=True)
    parser.add_argument('--cad_root', required=True)
    parser.add_argument('--cad_mesh_rel', default='gt_model/model.obj')
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--object_ids', default='1,6,14,19,20')
    parser.add_argument('--iteration', type=int, default=1)
    parser.add_argument('--diameter_mode', choices=['bbox', 'mesh'], default='mesh')
    parser.add_argument('--rot_degs', default='5,10')
    parser.add_argument('--trans_steps_m', default='0.01')
    parser.add_argument('--include_init_candidate', type=int, default=1)
    parser.add_argument('--zfar', type=float, default=1.5)
    parser.add_argument('--export_csv_name', default='ycbv_res.csv')
    parser.add_argument('--bop_csv_name', default='fpscorer_bop-test.csv')
    parser.add_argument('--all_candidates_csv_name', default='allcandidates_bop-test.csv')
    parser.add_argument('--resume', type=int, default=1)
    parser.add_argument('--flush_every', type=int, default=50)
    parser.add_argument(
        '--duplicate_pose_policy',
        choices=['last', 'first', 'best_score'],
        default='last',
        help='How to resolve duplicate init rows with the same scene/im/obj key.',
    )
    return parser.parse_args()


def load_targets(path):
    targets = json.loads(Path(path).read_text())
    return {
        (int(t['scene_id']), int(t['im_id']), int(t['obj_id']))
        for t in targets
        for _ in range(int(t.get('inst_count', 1)))
    }


def parse_pose_row(row):
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = np.fromstring(row['R'], sep=' ', dtype=np.float64).reshape(3, 3)
    pose[:3, 3] = np.fromstring(row['t'], sep=' ', dtype=np.float64) / 1000.0
    return pose


def iter_bop_rows(path):
    with open(path, newline='') as f:
        first = f.readline()
        f.seek(0)
        if first.lstrip().startswith('scene_id'):
            yield from csv.DictReader(f)
        else:
            reader = csv.reader(f)
            for row in reader:
                if not row:
                    continue
                if len(row) < 7:
                    raise ValueError(f'Expected at least 7 BOP columns in {path}, got: {row}')
                yield {
                    'scene_id': row[0],
                    'im_id': row[1],
                    'obj_id': row[2],
                    'score': row[3],
                    'R': row[4],
                    't': row[5],
                    'time': row[6],
                }


def load_init_poses(path, target_keys, duplicate_policy='last'):
    poses = {}
    pose_scores = {}
    for row in iter_bop_rows(path):
        key = (int(row['scene_id']), int(row['im_id']), int(row['obj_id']))
        if key not in target_keys:
            continue
        if duplicate_policy == 'first' and key in poses:
            continue
        if duplicate_policy == 'best_score' and key in poses:
            prev_score = pose_scores.get(key, float('-inf'))
            score = float(row.get('score', 0.0))
            if score <= prev_score:
                continue
            pose_scores[key] = score
        elif duplicate_policy == 'best_score':
            pose_scores[key] = float(row.get('score', 0.0))
        poses[key] = parse_pose_row(row)
    missing = sorted(target_keys - set(poses))
    if missing:
        raise ValueError(f'Missing {len(missing)} target poses in init CSV, first missing: {missing[:5]}')
    return poses

def load_mesh(root, rel, obj_id):
    mesh_path = Path(root) / f'ob_{obj_id:07d}' / rel
    if not mesh_path.exists():
        raise FileNotFoundError(mesh_path)
    mesh = trimesh.load(str(mesh_path), process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f'Empty CAD mesh: {mesh_path}')
    return mesh, mesh_path


def mesh_center(mesh):
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    return (verts.min(axis=0) + verts.max(axis=0)) * 0.5


def centered_pose_from_object_pose(object_pose, center):
    tf = np.eye(4, dtype=np.float64)
    tf[:3, 3] = center
    return object_pose @ tf


def object_pose_from_centered_pose(centered_pose, center):
    tf = np.eye(4, dtype=np.float64)
    tf[:3, 3] = -center
    return centered_pose @ tf


def parse_float_list(text):
    return [float(x) for x in text.split(',') if x.strip()]


def make_local_hypotheses(init_pose, rot_degs, trans_steps):
    poses = []
    labels = []
    poses.append(init_pose.copy())
    labels.append('init')

    for deg in rot_degs:
        rad = np.deg2rad(deg)
        for axis, angles in [('rx', (rad, -rad)), ('ry', (rad, -rad)), ('rz', (rad, -rad))]:
            for angle in angles:
                delta = np.eye(4, dtype=np.float64)
                if axis == 'rx':
                    delta[:3, :3] = euler_matrix(angle, 0, 0)[:3, :3]
                elif axis == 'ry':
                    delta[:3, :3] = euler_matrix(0, angle, 0)[:3, :3]
                else:
                    delta[:3, :3] = euler_matrix(0, 0, angle)[:3, :3]
                pose = init_pose.copy()
                pose[:3, :3] = pose[:3, :3] @ delta[:3, :3]
                poses.append(pose)
                labels.append(f'{axis}{np.rad2deg(angle):+.1f}')

    for step in trans_steps:
        for axis_idx, axis in enumerate('xyz'):
            for sign in (1.0, -1.0):
                pose = init_pose.copy()
                pose[axis_idx, 3] += sign * step
                poses.append(pose)
                labels.append(f't{axis}{sign * step:+.3f}')

    return np.asarray(poses, dtype=np.float32), labels


def preprocess_depth(depth):
    try:
        from estimater import bilateral_filter_depth, erode_depth

        depth = erode_depth(depth, radius=2, device='cuda')
        depth = bilateral_filter_depth(depth, radius=2, device='cuda')
    except Exception:
        pass
    return depth


def refine_and_select(refiner, scorer, glctx, mesh_centered, mesh_tensors, diameter, reader, i_frame, init_centered_pose, labels, rot_degs, trans_steps, iteration, include_init):
    color = reader.get_color(i_frame)
    depth = preprocess_depth(reader.get_depth(i_frame))
    K = reader.K.astype(np.float32)
    xyz_map = depth2xyzmap(depth, K)

    hypo_poses, hypo_labels = make_local_hypotheses(init_centered_pose, rot_degs, trans_steps)
    refined, _ = refiner.predict(
        mesh=mesh_centered,
        mesh_tensors=mesh_tensors,
        rgb=color,
        depth=depth,
        K=K,
        ob_in_cams=hypo_poses,
        normal_map=None,
        xyz_map=xyz_map,
        glctx=glctx,
        mesh_diameter=diameter,
        iteration=iteration,
        get_vis=False,
    )
    candidate_poses = refined.data.cpu().numpy().reshape(-1, 4, 4)
    candidate_labels = [f'refine:{label}' for label in hypo_labels]
    if include_init:
        candidate_poses = np.concatenate([init_centered_pose.astype(np.float32).reshape(1, 4, 4), candidate_poses], axis=0)
        candidate_labels = ['keep:init'] + candidate_labels

    scores, _ = scorer.predict(
        mesh=mesh_centered,
        rgb=color,
        depth=depth,
        K=K,
        ob_in_cams=candidate_poses,
        normal_map=None,
        mesh_tensors=mesh_tensors,
        glctx=glctx,
        mesh_diameter=diameter,
        get_vis=False,
    )
    scores_np = scores.data.cpu().numpy().reshape(-1)
    best_idx = int(np.argmax(scores_np))
    selection = {
        'best_idx': best_idx,
        'best_label': candidate_labels[best_idx],
        'best_score': float(scores_np[best_idx]),
        'candidate_count': int(len(candidate_labels)),
        'labels': candidate_labels,
        'scores': [float(x) for x in scores_np],
    }
    return candidate_poses[best_idx], selection, candidate_poses, candidate_labels, scores_np


def export_csv(rows, out_file):
    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['scene_id', 'im_id', 'obj_id', 'score', 'R', 't', 'time'])
        writer.writeheader()
        writer.writerows(rows)


CSV_FIELDS = ['scene_id', 'im_id', 'obj_id', 'score', 'R', 't', 'time']


def append_csv(rows, out_file):
    if not rows:
        return
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    need_header = (not out_file.exists()) or out_file.stat().st_size == 0
    with open(out_file, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if need_header:
            writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())


def load_existing_rows(path):
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return []
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def target_key_from_row(row):
    return (int(row['scene_id']), int(row['im_id']), int(row['obj_id']))


def selection_jsonl_path(out_dir):
    return Path(out_dir) / 'candidate_selection.jsonl'


def load_completed_from_jsonl(path):
    path = Path(path)
    completed = set()
    if not path.exists():
        return completed
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            completed.add((int(rec['scene_id']), int(rec['im_id']), int(rec['obj_id'])))
    return completed


def append_selection_jsonl(records, path):
    if not records:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a') as f:
        for rec in records:
            f.write(json.dumps(rec) + '\n')
        f.flush()
        os.fsync(f.fileno())


def build_result_from_csv(rows):
    result = NestDict()
    for row in rows:
        pose = parse_pose_row(row)
        scene_id = int(row['scene_id'])
        im_id = int(row['im_id'])
        obj_id = int(row['obj_id'])
        result[scene_id][f'{im_id:06d}'][obj_id] = pose
    return result


def build_selection_from_jsonl(path):
    selection = {}
    path = Path(path)
    if not path.exists():
        return selection
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            key = f"{int(rec['scene_id'])}/{int(rec['im_id']):06d}/{int(rec['obj_id'])}"
            selection[key] = rec['selection']
    return selection


def main():
    args = parse_args()
    os.environ['YCB_VIDEO_DIR'] = args.dataset_root
    dataset_root = Path(args.dataset_root).resolve()
    os.environ['BOP_DIR'] = str(dataset_root.parent)
    set_seed(0)

    object_ids = [int(x) for x in args.object_ids.split(',') if x.strip()]
    rot_degs = parse_float_list(args.rot_degs)
    trans_steps = parse_float_list(args.trans_steps_m)
    target_keys = {key for key in load_targets(args.targets_json) if key[2] in object_ids}
    init_poses = load_init_poses(args.init_csv, target_keys, args.duplicate_pose_policy)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.cuda.set_device(0)
    glctx = dr.RasterizeCudaContext() if dr is not None else None
    refiner = PoseRefinePredictor()
    scorer = ScorePredictor()
    refiner.model.to('cuda:0')
    scorer.model.to('cuda:0')

    readers = {}
    csv_rows = []
    all_candidate_rows = []
    selection_records = []
    mesh_cache = {}
    selected_csv = out_dir / args.export_csv_name
    bop_csv = out_dir / args.bop_csv_name
    all_candidates_csv = out_dir / args.all_candidates_csv_name
    selection_jsonl = selection_jsonl_path(out_dir)
    completed = load_completed_from_jsonl(selection_jsonl) if args.resume else set()
    if completed:
        print(f'resuming: found {len(completed)} completed targets in {selection_jsonl}', flush=True)

    def flush_buffers():
        nonlocal csv_rows, all_candidate_rows, selection_records
        append_csv(all_candidate_rows, all_candidates_csv)
        append_csv(csv_rows, selected_csv)
        append_csv(csv_rows, bop_csv)
        append_selection_jsonl(selection_records, selection_jsonl)
        csv_rows = []
        all_candidate_rows = []
        selection_records = []

    for obj_id in object_ids:
        mesh, mesh_path = load_mesh(args.cad_root, args.cad_mesh_rel, obj_id)
        center = mesh_center(mesh)
        mesh_centered = mesh.copy()
        mesh_centered.vertices = np.asarray(mesh_centered.vertices) - center.reshape(1, 3)
        if args.diameter_mode == 'mesh':
            diameter = float(compute_mesh_diameter(model_pts=np.asarray(mesh_centered.vertices), n_sample=10000))
        else:
            diameter = float(np.linalg.norm(mesh_centered.bounds[1] - mesh_centered.bounds[0]))
        mesh_tensors = make_mesh_tensors(mesh_centered)
        mesh_cache[obj_id] = {'mesh_path': str(mesh_path), 'center': center.tolist(), 'diameter': diameter}

        for scene_id, im_id, _ in sorted(key for key in target_keys if key[2] == obj_id):
            if (scene_id, im_id, obj_id) in completed:
                continue
            scene_dir = dataset_root / 'test' / f'{scene_id:06d}'
            reader = readers.setdefault(scene_id, get_bop_reader(str(scene_dir), zfar=args.zfar))
            id_str = f'{im_id:06d}'
            if id_str not in reader.id_strs:
                raise ValueError(f'Frame {scene_id}/{id_str} not found')
            i_frame = reader.id_strs.index(id_str)

            init_object_pose = init_poses[(scene_id, im_id, obj_id)]
            init_centered_pose = centered_pose_from_object_pose(init_object_pose, center)
            best_centered_pose, sel, candidate_centered_poses, candidate_labels, candidate_scores = refine_and_select(
                refiner,
                scorer,
                glctx,
                mesh_centered,
                mesh_tensors,
                diameter,
                reader,
                i_frame,
                init_centered_pose,
                None,
                rot_degs,
                trans_steps,
                args.iteration,
                bool(args.include_init_candidate),
            )
            final_pose = object_pose_from_centered_pose(best_centered_pose, center)

            R = final_pose[:3, :3].reshape(-1)
            t = final_pose[:3, 3] * 1000.0
            csv_rows.append({
                'scene_id': scene_id,
                'im_id': im_id,
                'obj_id': obj_id,
                'score': sel['best_score'],
                'R': ' '.join(f'{v:.6f}' for v in R),
                't': ' '.join(f'{v:.6f}' for v in t),
                'time': 0.0,
            })
            for cand_pose_centered, cand_label, cand_score in zip(candidate_centered_poses, candidate_labels, candidate_scores):
                cand_pose = object_pose_from_centered_pose(cand_pose_centered, center)
                cand_R = cand_pose[:3, :3].reshape(-1)
                cand_t = cand_pose[:3, 3] * 1000.0
                all_candidate_rows.append({
                    'scene_id': scene_id,
                    'im_id': im_id,
                    'obj_id': obj_id,
                    'score': float(cand_score),
                    'R': ' '.join(f'{v:.6f}' for v in cand_R),
                    't': ' '.join(f'{v:.6f}' for v in cand_t),
                    'time': 0.0,
                })
            selection_records.append({
                'scene_id': scene_id,
                'im_id': im_id,
                'obj_id': obj_id,
                'selection': sel,
            })
            if len(selection_records) >= args.flush_every:
                flush_buffers()
                print(f'flushed through obj={obj_id} scene={scene_id} im={im_id}', flush=True)

    flush_buffers()

    final_rows = load_existing_rows(selected_csv)
    final_rows.sort(key=lambda r: target_key_from_row(r))
    export_csv(final_rows, selected_csv)
    export_csv(final_rows, bop_csv)
    result = build_result_from_csv(final_rows)
    (out_dir / 'ycbv_res.yml').write_text(yaml.safe_dump(make_yaml_dumpable(result)))
    (out_dir / 'candidate_refine_meta.json').write_text(json.dumps({
        'init_csv': str(Path(args.init_csv).resolve()),
        'targets_json': str(Path(args.targets_json).resolve()),
        'cad_root': str(Path(args.cad_root).resolve()),
        'cad_mesh_rel': args.cad_mesh_rel,
        'iteration': args.iteration,
        'diameter_mode': args.diameter_mode,
        'rot_degs': rot_degs,
        'trans_steps_m': trans_steps,
        'include_init_candidate': bool(args.include_init_candidate),
        'duplicate_pose_policy': args.duplicate_pose_policy,
        'object_ids': object_ids,
        'mesh_cache': mesh_cache,
        'note': 'Local hypotheses are generated around model-free init, refined with CAD, then selected by FoundationPose ScorePredictor without GT.',
    }, indent=2) + '\n')
    selection = build_selection_from_jsonl(selection_jsonl)
    (out_dir / 'candidate_selection.json').write_text(json.dumps(selection, indent=2) + '\n')
    candidate_count = max(0, sum(1 for _ in open(all_candidates_csv)) - 1) if all_candidates_csv.exists() else 0
    print(f'wrote {len(final_rows)} selected rows to {out_dir / args.export_csv_name}')
    print(f'wrote {candidate_count} candidate rows to {all_candidates_csv}')


if __name__ == '__main__':
    main()
