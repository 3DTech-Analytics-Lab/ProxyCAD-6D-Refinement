#!/usr/bin/env python3
import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser(
        description="Export TUD-L BOP train_real frames as FoundationPose-style ref views."
    )
    p.add_argument(
        "--tudl_root",
        default="/private/UNOPose/datasets/BOP_DATASETS/tudl",
    )
    p.add_argument(
        "--out_root",
        default="/private/FoundationPose/datasets/tudl/bowen_addon/ref_views_16",
    )
    p.add_argument("--object_ids", default="1,2,3")
    p.add_argument("--max_views", type=int, default=16)
    p.add_argument("--min_visib_fract", type=float, default=0.2)
    p.add_argument("--min_px", type=int, default=400)
    return p.parse_args()


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def cam_t_obj_from_bop(ann):
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = np.asarray(ann["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
    mat[:3, 3] = np.asarray(ann["cam_t_m2c"], dtype=np.float64) / 1000.0
    return mat


def score_item(info):
    return (float(info.get("visib_fract", 0.0)), int(info.get("px_count_visib", 0)))


def choose_evenly(items, max_views):
    if max_views <= 0 or len(items) <= max_views:
        return items
    order = np.linspace(0, len(items) - 1, max_views)
    return [items[int(round(i))] for i in order]


def export_object(tudl_root, out_root, obj_id, max_views, min_visib_fract, min_px):
    scene_dir = tudl_root / "train_real" / f"{obj_id:06d}"
    if not scene_dir.exists():
        raise FileNotFoundError(scene_dir)

    gt = load_json(scene_dir / "scene_gt.json")
    info = load_json(scene_dir / "scene_gt_info.json")
    cam = load_json(scene_dir / "scene_camera.json")

    candidates = []
    for im_key, anns in gt.items():
        im_id = int(im_key)
        for inst_id, ann in enumerate(anns):
            if int(ann["obj_id"]) != obj_id:
                continue
            item_info = info[im_key][inst_id]
            if float(item_info.get("visib_fract", 0.0)) < min_visib_fract:
                continue
            if int(item_info.get("px_count_visib", 0)) < min_px:
                continue
            candidates.append((score_item(item_info), im_id, inst_id, ann))

    if not candidates:
        raise RuntimeError(f"No usable views for obj {obj_id}")

    candidates.sort(key=lambda x: (-x[0][0], -x[0][1], x[1]))
    selected = choose_evenly(candidates, max_views)
    selected.sort(key=lambda x: x[1])

    obj_name = f"ob_{obj_id:07d}"
    obj_dir = out_root / obj_name
    for sub in ["rgb", "depth", "depth_enhanced", "mask", "cam_in_ob"]:
        (obj_dir / sub).mkdir(parents=True, exist_ok=True)

    first_k = None
    manifest = []
    for view_idx, (_, im_id, inst_id, ann) in enumerate(selected):
        src_stem = f"{im_id:06d}"
        dst_stem = f"{view_idx:07d}"
        shutil.copy2(scene_dir / "rgb" / f"{src_stem}.png", obj_dir / "rgb" / f"{dst_stem}.png")
        shutil.copy2(scene_dir / "depth" / f"{src_stem}.png", obj_dir / "depth" / f"{dst_stem}.png")
        shutil.copy2(scene_dir / "depth" / f"{src_stem}.png", obj_dir / "depth_enhanced" / f"{dst_stem}.png")
        shutil.copy2(
            scene_dir / "mask_visib" / f"{src_stem}_{inst_id:06d}.png",
            obj_dir / "mask" / f"{dst_stem}.png",
        )

        cam_t_obj = cam_t_obj_from_bop(ann)
        obj_t_cam = np.linalg.inv(cam_t_obj)
        np.savetxt(obj_dir / "cam_in_ob" / f"{dst_stem}.txt", obj_t_cam)

        k = np.asarray(cam[str(im_id)]["cam_K"], dtype=np.float64).reshape(3, 3)
        if first_k is None:
            first_k = k
            np.savetxt(obj_dir / "K.txt", k)

        manifest.append(
            {
                "view_index": view_idx,
                "scene_id": obj_id,
                "im_id": im_id,
                "inst_id": inst_id,
                "visib_fract": selected[view_idx][0][0],
                "px_count_visib": selected[view_idx][0][1],
            }
        )

    (obj_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {
        "object": obj_name,
        "source_scene": f"{obj_id:06d}",
        "candidate_views": len(candidates),
        "exported_views": len(selected),
        "out_dir": str(obj_dir),
    }


def main():
    args = parse_args()
    tudl_root = Path(args.tudl_root)
    out_root = Path(args.out_root)
    object_ids = [int(x) for x in args.object_ids.split(",") if x.strip()]
    rows = [
        export_object(
            tudl_root,
            out_root,
            obj_id,
            args.max_views,
            args.min_visib_fract,
            args.min_px,
        )
        for obj_id in object_ids
    ]
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    for row in rows:
        print(f"{row['object']}: exported {row['exported_views']} / {row['candidate_views']} views")
    print(f"wrote {out_root / 'summary.json'}")


if __name__ == "__main__":
    main()
