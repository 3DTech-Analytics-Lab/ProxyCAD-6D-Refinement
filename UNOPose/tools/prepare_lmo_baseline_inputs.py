#!/usr/bin/env python3
import argparse
import json
from collections import defaultdict
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from pycocotools import mask as mask_utils


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def dump_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def encode_mask(mask):
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    counts = rle["counts"]
    if isinstance(counts, bytes):
        counts = counts.decode("ascii")
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": counts}


def build_gt_index(scene_dir):
    gt = load_json(scene_dir / "scene_gt.json")
    gt_info = load_json(scene_dir / "scene_gt_info.json")
    by_key = {}
    refs_by_obj = defaultdict(list)

    for im_id_s in sorted(gt, key=lambda x: int(x)):
        im_id = int(im_id_s)
        seen = set()
        for gt_i, item in enumerate(gt[im_id_s]):
            obj_id = int(item["obj_id"])
            by_key[(im_id, obj_id)] = (gt_i, item, gt_info[im_id_s][gt_i])
            if obj_id not in seen:
                refs_by_obj[obj_id].append(im_id)
                seen.add(obj_id)

    return by_key, refs_by_obj


def pick_ref(refs_by_obj, query_im_id, obj_id):
    refs = refs_by_obj[obj_id]
    for ref_im_id in refs:
        if ref_im_id != query_im_id:
            return ref_im_id, "same_scene_different_image"
    if refs:
        return refs[0], "same_image_fallback"
    raise RuntimeError(f"No reference found for obj {obj_id}")


def prepare_lmo(bop_root, seg_root, target_name):
    lmo_root = bop_root / "lmo"
    scene_id = 2
    scene_dir = lmo_root / "test" / f"{scene_id:06d}"
    targets = load_json(lmo_root / target_name)
    by_key, refs_by_obj = build_gt_index(scene_dir)

    obj_ids = sorted({int(t["obj_id"]) for t in targets})
    obj_tag = "_".join(str(o) for o in obj_ids)
    ref_name = f"test_ref_targets_bop19_lmo_scene2_objs{obj_tag}_generated.json"
    det_name = f"lmo_scene2_unopose_gtmask_detections_bop19_objs{obj_tag}.json"

    ref_targets = []
    dets = []
    ref_modes = {}

    for det_id, target in enumerate(targets):
        im_id = int(target["im_id"])
        obj_id = int(target["obj_id"])
        if int(target["scene_id"]) != scene_id:
            raise RuntimeError(f"Unexpected LM-O scene id: {target['scene_id']}")

        if (im_id, obj_id) not in by_key:
            raise RuntimeError(f"No GT instance for im_id={im_id}, obj_id={obj_id}")

        gt_i, _item, info = by_key[(im_id, obj_id)]
        ref_im_id, ref_mode = pick_ref(refs_by_obj, im_id, obj_id)
        ref_modes[str(obj_id)] = {
            "ref_scene_id": scene_id,
            "ref_im_id": ref_im_id,
            "mode": ref_mode,
        }
        ref_targets.append(
            {
                "scene_id": scene_id,
                "im_id": im_id,
                "obj_id": obj_id,
                "ref_scene_id": scene_id,
                "ref_im_id": ref_im_id,
            }
        )

        mask_path = scene_dir / "mask_visib" / f"{im_id:06d}_{gt_i:06d}.png"
        mask = imageio.imread(mask_path) > 0
        bbox = info.get("bbox_visib") or info.get("bbox_obj")
        if bbox is None:
            ys, xs = np.nonzero(mask)
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            bbox = [x0, y0, x1 - x0 + 1, y1 - y0 + 1]

        dets.append(
            {
                "scene_id": scene_id,
                "image_id": im_id,
                "category_id": obj_id,
                "score": 1.0,
                "bbox": [float(v) for v in bbox],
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

    ref_path = lmo_root / ref_name
    det_path = seg_root / det_name
    meta_path = seg_root / "lmo_scene2_unopose_gtmask_baseline_inputs_meta.json"
    meta = {
        "dataset": "lmo",
        "scene_id": scene_id,
        "obj_ids": obj_ids,
        "targets_name": target_name,
        "ref_targets_name": ref_name,
        "detection_path": str(det_path),
        "target_rows": len(targets),
        "detections_count": len(dets),
        "images": len({(d["scene_id"], d["image_id"]) for d in dets}),
        "ref_modes_by_obj": ref_modes,
    }

    dump_json(ref_path, ref_targets)
    dump_json(det_path, dets)
    dump_json(meta_path, meta)
    print(json.dumps(meta, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bop-root", type=Path, default=Path("/private/UNOPose/datasets/BOP_DATASETS"))
    ap.add_argument("--seg-root", type=Path, default=Path("/private/UNOPose/datasets/segmentation"))
    ap.add_argument("--target-name", default="test_targets_bop19.json")
    args = ap.parse_args()
    prepare_lmo(args.bop_root, args.seg_root, args.target_name)


if __name__ == "__main__":
    main()
