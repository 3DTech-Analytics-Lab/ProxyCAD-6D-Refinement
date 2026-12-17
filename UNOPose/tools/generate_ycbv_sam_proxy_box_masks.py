#!/usr/bin/env python3
"""Generate reproducible SAM masks for YCB-V proxy-refinement targets.

SAM is encoded exactly once per test image.  For each object in that image, a
box prompt is derived from rendering the proxy mesh at candidate 0 (the
preserved UNOPose pose).  No test GT box or mask is used.
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import trimesh

ROOT = Path('/private')
FP = ROOT / 'FoundationPose'
UNOP = ROOT / 'UNOPose'
sys.path[:0] = [str(FP), str(FP / 'third_party/cnos')]
from Utils import make_mesh_tensors, nvdiffrast_render, set_seed  # noqa: E402
from datareader import get_bop_reader  # noqa: E402
import nvdiffrast.torch as dr  # noqa: E402
from segment_anything import SamPredictor, sam_model_registry  # noqa: E402

CHECKPOINT = FP / 'cnos_work/pretrained/segment-anything/sam_vit_h_4b8939.pth'


def experiment_paths(scene):
    if scene == 50:
        root = UNOP / 'output/scene50_unopose_full_fake_proxy_bpa_rerun'
        candidate_dir = root / 'candidates_fp_refiner_full'
    elif scene <= 54:
        root = UNOP / f'output/scene51_54_unopose_full_fake_proxy_bpa_rerun/scene{scene}'
        candidate_dir = root / 'candidates_fp_refiner_full'
    else:
        root = UNOP / f'output/scene55_59_unopose_full_fake_proxy_bpa_rerun/scene{scene}'
        candidate_dir = root / 'candidates_fp_refiner_full'
    meta = json.loads((candidate_dir / 'candidate_refine_meta.json').read_text())
    return candidate_dir / 'all_candidates_ycbv-test.csv', Path(meta['targets_json']), Path(meta['cad_root']), meta['cad_mesh_rel']


def key(row):
    return int(row['scene_id']), int(row['im_id']), int(row['obj_id'])


def load_initial_poses(candidate_csv, wanted):
    poses = {}
    with candidate_csv.open(newline='') as handle:
        for row in csv.DictReader(handle):
            k = key(row)
            if k not in wanted or k in poses:
                continue
            pose = np.eye(4, dtype=np.float32)
            pose[:3, :3] = np.fromstring(row['R'], sep=' ', dtype=np.float32).reshape(3, 3)
            pose[:3, 3] = np.fromstring(row['t'], sep=' ', dtype=np.float32) / 1000.0
            poses[k] = pose
    missing = wanted - set(poses)
    if missing:
        raise RuntimeError(f'missing initial pose, first={next(iter(missing))}')
    return poses


def rle(mask):
    flat = np.asarray(mask, dtype=np.uint8).reshape(-1, order='F')
    counts, old, count = [], 0, 0
    for value in flat:
        if value == old:
            count += 1
        else:
            counts.append(count)
            old, count = value, 1
    counts.append(count)
    return {'size': [int(mask.shape[0]), int(mask.shape[1])], 'counts': counts}


def render_box(K, h, w, pose, ctx, mesh, tensors):
    batch = torch.as_tensor(pose[None], dtype=torch.float32, device='cuda')
    _, depth, _ = nvdiffrast_render(K=K, H=h, W=w, ob_in_cams=batch, glctx=ctx,
                                    mesh=mesh, mesh_tensors=tensors,
                                    output_size=np.asarray([h, w]), extra={})
    mask = depth[0].detach().cpu().numpy() > 0.001
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return [float(max(0, xs.min() - 4)), float(max(0, ys.min() - 4)),
            float(min(w - 1, xs.max() + 4)), float(min(h - 1, ys.max() + 4))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', required=True, type=int)
    ap.add_argument('--out-root', required=True, type=Path)
    ap.add_argument('--max-images', type=int)
    args = ap.parse_args()
    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)
    candidate_csv, targets_json, cad_root, mesh_rel = experiment_paths(args.scene)
    targets = json.loads(targets_json.read_text())
    by_image = defaultdict(list)
    for target in targets:
        k = int(target['scene_id']), int(target['im_id']), int(target['obj_id'])
        by_image[(k[0], k[1])].append(k)
    image_keys = sorted(by_image)
    if args.max_images:
        image_keys = image_keys[:args.max_images]
    wanted = {k for image in image_keys for k in by_image[image]}
    print(f'stage=load_candidates images={len(image_keys)} targets={len(wanted)}', flush=True)
    poses = load_initial_poses(candidate_csv, wanted)
    out_dir = args.out_root / f'scene{args.scene}'
    masks_dir = out_dir / 'per_image'
    masks_dir.mkdir(parents=True, exist_ok=True)
    os.environ['YCB_VIDEO_DIR'] = str(UNOP / 'datasets/BOP_DATASETS/ycbv')
    os.environ['BOP_DIR'] = str(UNOP / 'datasets/BOP_DATASETS')
    set_seed(0); torch.cuda.set_device(0)
    ctx = dr.RasterizeCudaContext()
    print('stage=load_sam', flush=True)
    sam = sam_model_registry['vit_h'](checkpoint=str(CHECKPOINT)); sam.to('cuda')
    predictor = SamPredictor(sam)
    readers, meshes = {}, {}
    started = time.perf_counter(); completed = 0
    for image_no, (scene, im_id) in enumerate(image_keys, 1):
        image_file = masks_dir / f'{scene:06d}_{im_id:06d}.json'
        if image_file.exists():
            completed += 1; continue
        reader = readers.setdefault(scene, get_bop_reader(str(UNOP / 'datasets/BOP_DATASETS/ycbv/test' / f'{scene:06d}')))
        frame = reader.id_strs.index(f'{im_id:06d}')
        rgb = reader.get_color(frame); depth = reader.get_depth(frame); K = reader.get_K(frame).astype(np.float32)
        predictor.set_image(rgb)
        records = []
        for _, _, obj_id in by_image[(scene, im_id)]:
            k = (scene, im_id, obj_id)
            if obj_id not in meshes:
                mesh = trimesh.load(cad_root / f'ob_{obj_id:07d}' / mesh_rel, process=False)
                meshes[obj_id] = mesh, make_mesh_tensors(mesh)
            box = render_box(K, *depth.shape, poses[k], ctx, *meshes[obj_id])
            mask, score, chosen = np.zeros(depth.shape, dtype=bool), -1.0, -1
            if box is not None:
                proposals, scores, _ = predictor.predict(box=np.asarray(box, dtype=np.float32), multimask_output=True)
                chosen = int(np.argmax(scores)); mask = proposals[chosen].astype(bool); score = float(scores[chosen])
            records.append({'scene_id': scene, 'image_id': im_id, 'category_id': obj_id,
                            'score': score, 'sam_candidate_index': chosen, 'bbox': box,
                            'segmentation': rle(mask), 'prompt': 'proxy_rendered_initial_pose_box'})
        tmp = image_file.with_suffix('.tmp')
        tmp.write_text(json.dumps(records) + '\n'); tmp.replace(image_file)
        completed += 1
        elapsed = time.perf_counter() - started
        print(f'progress scene={args.scene} images={completed}/{len(image_keys)} targets={sum(len(by_image[x]) for x in image_keys[:image_no])} elapsed_s={elapsed:.1f}', flush=True)
    metadata = {'scene': args.scene, 'images_requested': len(image_keys), 'targets_requested': len(wanted),
                'sam_model': 'ViT-H', 'checkpoint': str(CHECKPOINT),
                'prompt': '4-pixel-padded proxy-mesh render box at preserved candidate 0; highest SAM predicted-IoU mask.',
                'uses_test_gt_mask_or_box': False, 'empty_mask_policy': 'emit empty RLE; downstream selector must preserve candidate 0.'}
    (out_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == '__main__':
    main()
