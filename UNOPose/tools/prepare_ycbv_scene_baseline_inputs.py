#!/usr/bin/env python3
import argparse
import json
from collections import defaultdict
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from pycocotools import mask as mask_utils


def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)


def dump_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)
        f.write('\n')


def encode_mask(mask):
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    counts = rle['counts']
    if isinstance(counts, bytes):
        counts = counts.decode('ascii')
    return {'size': [int(mask.shape[0]), int(mask.shape[1])], 'counts': counts}


def first_ref_by_object(test_root):
    refs = defaultdict(list)
    for scene_dir in sorted(test_root.glob('[0-9][0-9][0-9][0-9][0-9][0-9]')):
        scene_id = int(scene_dir.name)
        gt = load_json(scene_dir / 'scene_gt.json')
        for im_id_s in sorted(gt, key=lambda x: int(x)):
            im_id = int(im_id_s)
            seen = set()
            for gt_item in gt[im_id_s]:
                obj_id = int(gt_item['obj_id'])
                if obj_id not in seen:
                    refs[obj_id].append((scene_id, im_id))
                    seen.add(obj_id)
    return refs


def pick_ref(refs, scene_id, obj_id):
    for ref_scene, ref_im in refs[obj_id]:
        if ref_scene != scene_id:
            return ref_scene, ref_im, 'cross_test_scene'
    if refs[obj_id]:
        ref_scene, ref_im = refs[obj_id][0]
        return ref_scene, ref_im, 'same_test_scene_fallback'
    raise RuntimeError(f'No reference found for obj {obj_id}')


def prepare_scene(scene_id, bop_root, seg_root):
    ycbv_root = bop_root / 'ycbv'
    test_root = ycbv_root / 'test'
    scene_dir = test_root / f'{scene_id:06d}'
    gt = load_json(scene_dir / 'scene_gt.json')
    gt_info = load_json(scene_dir / 'scene_gt_info.json')
    refs = first_ref_by_object(test_root)

    obj_ids = sorted({int(item['obj_id']) for items in gt.values() for item in items})
    obj_tag = '_'.join(str(o) for o in obj_ids)
    target_name = f'test_targets_bop19_scene{scene_id}_allframes_objs{obj_tag}.json'
    ref_name = f'test_ref_targets_scene{scene_id}_allframes_objs{obj_tag}_generated.json'
    det_name = f'scene{scene_id}_unopose_gtmask_detections_allframes_objs{obj_tag}.json'

    targets = []
    ref_targets = []
    dets = []
    ref_modes = {}
    det_id = 0

    for im_id_s in sorted(gt, key=lambda x: int(x)):
        im_id = int(im_id_s)
        inst_count = defaultdict(int)
        for item in gt[im_id_s]:
            inst_count[int(item['obj_id'])] += 1
        for obj_id in sorted(inst_count):
            targets.append({'scene_id': scene_id, 'im_id': im_id, 'obj_id': obj_id, 'inst_count': int(inst_count[obj_id])})

        for gt_i, item in enumerate(gt[im_id_s]):
            obj_id = int(item['obj_id'])
            ref_scene, ref_im, ref_mode = pick_ref(refs, scene_id, obj_id)
            ref_modes[str(obj_id)] = {'ref_scene_id': ref_scene, 'ref_im_id': ref_im, 'mode': ref_mode}
            ref_targets.append({
                'scene_id': scene_id,
                'im_id': im_id,
                'obj_id': obj_id,
                'ref_scene_id': ref_scene,
                'ref_im_id': ref_im,
            })

            info = gt_info[im_id_s][gt_i]
            mask_path = scene_dir / 'mask_visib' / f'{im_id:06d}_{gt_i:06d}.png'
            mask = imageio.imread(mask_path) > 0
            bbox = info.get('bbox_visib') or info.get('bbox_obj')
            if bbox is None:
                ys, xs = np.nonzero(mask)
                x0, x1 = int(xs.min()), int(xs.max())
                y0, y1 = int(ys.min()), int(ys.max())
                bbox = [x0, y0, x1 - x0 + 1, y1 - y0 + 1]
            dets.append({
                'scene_id': scene_id,
                'image_id': im_id,
                'category_id': obj_id,
                'score': 1.0,
                'bbox': [float(v) for v in bbox],
                'segmentation': encode_mask(mask),
                'time': 0.0,
                'id': det_id,
                'area': float(info.get('px_count_visib', int(mask.sum()))),
                'iscrowd': 0,
                'width': int(mask.shape[1]),
                'height': int(mask.shape[0]),
                'ignore': False,
            })
            det_id += 1

    target_path = ycbv_root / target_name
    ref_path = ycbv_root / ref_name
    det_path = seg_root / det_name
    meta_path = seg_root / f'scene{scene_id}_unopose_gtmask_baseline_inputs_meta.json'

    dump_json(target_path, targets)
    dump_json(ref_path, ref_targets)
    dump_json(det_path, dets)
    dump_json(meta_path, {
        'scene_id': scene_id,
        'obj_ids': obj_ids,
        'targets_name': target_name,
        'ref_targets_name': ref_name,
        'detection_path': str(det_path),
        'targets_count': sum(t['inst_count'] for t in targets),
        'target_rows': len(targets),
        'detections_count': len(dets),
        'ref_modes_by_obj': ref_modes,
    })
    print(json.dumps({
        'scene_id': scene_id,
        'obj_ids': obj_ids,
        'targets_name': target_name,
        'ref_targets_name': ref_name,
        'detection_path': str(det_path),
        'targets_count': sum(t['inst_count'] for t in targets),
        'target_rows': len(targets),
        'detections_count': len(dets),
        'ref_modes_by_obj': ref_modes,
    }, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenes', nargs='+', type=int, required=True)
    ap.add_argument('--bop-root', type=Path, default=Path('/private/UNOPose/datasets/BOP_DATASETS'))
    ap.add_argument('--seg-root', type=Path, default=Path('/private/UNOPose/datasets/segmentation'))
    args = ap.parse_args()
    for scene_id in args.scenes:
        prepare_scene(scene_id, args.bop_root, args.seg_root)


if __name__ == '__main__':
    main()
