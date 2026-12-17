#!/usr/bin/env python3
"""Run point-to-plane ICP with observation-derived proxy point clouds."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh


def pose(row):
    out = np.eye(4)
    out[:3, :3] = np.fromstring(row["R"], sep=" ").reshape(3, 3)
    out[:3, 3] = np.fromstring(row["t"], sep=" ") / 1000.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-csv", required=True)
    ap.add_argument("--mask-npz", required=True)
    ap.add_argument("--mask-index", required=True)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--cad-root", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--max-points", type=int, default=3000)
    ap.add_argument("--max-correspondence-m", type=float, default=0.02)
    ap.add_argument("--iterations", type=int, default=30)
    args = ap.parse_args()

    from datareader import get_bop_reader

    masks = np.load(args.mask_npz)
    mask_keys = {(int(a), int(b), int(c)): masks[name].astype(bool)
                 for a, b, c, name in json.loads(Path(args.mask_index).read_text())}
    rows = list(csv.DictReader(open(args.init_csv)))
    readers, meshes = {}, {}
    out_rows = []
    rng = np.random.default_rng(0)

    for row in rows:
        sid, iid, oid = int(row["scene_id"]), int(row["im_id"]), int(row["obj_id"])
        start = time.perf_counter()
        reader = readers.setdefault(sid, get_bop_reader(str(Path(args.dataset_root) / "test" / f"{sid:06d}")))
        frame = reader.id_strs.index(f"{iid:06d}")
        depth = reader.get_depth(frame)
        K = reader.get_K(frame)
        mask = mask_keys[(sid, iid, oid)] & (depth > 0.001)
        ys, xs = np.nonzero(mask)
        z = depth[ys, xs]
        target = np.stack(((xs - K[0, 2]) * z / K[0, 0], (ys - K[1, 2]) * z / K[1, 1], z), axis=1)
        mesh = meshes.get(oid)
        if mesh is None:
            mesh = trimesh.load(Path(args.cad_root) / f"ob_{oid:07d}" / "ball_pivoting_object_frame.ply", process=False)
            meshes[oid] = mesh
        source = np.asarray(mesh.vertices, dtype=np.float64)
        if len(source) > args.max_points:
            source = source[rng.choice(len(source), args.max_points, replace=False)]
        if len(target) > args.max_points:
            target = target[rng.choice(len(target), args.max_points, replace=False)]
        init = pose(row)
        src = (init[:3, :3] @ source.T).T + init[:3, 3]
        final = init.copy()
        if len(src) >= 30 and len(target) >= 30:
            src_pc, tgt_pc = o3d.geometry.PointCloud(), o3d.geometry.PointCloud()
            src_pc.points, tgt_pc.points = o3d.utility.Vector3dVector(src), o3d.utility.Vector3dVector(target)
            src_pc.estimate_normals(); tgt_pc.estimate_normals()
            reg = o3d.pipelines.registration.registration_icp(
                src_pc, tgt_pc, args.max_correspondence_m, np.eye(4),
                o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=args.iterations),
            )
            if reg.fitness > 0.05:
                final = reg.transformation @ init
        elapsed = time.perf_counter() - start
        out_rows.append({"scene_id": sid, "im_id": iid, "obj_id": oid, "score": row["score"],
                         "R": " ".join(map(str, final[:3, :3].reshape(-1))),
                         "t": " ".join(map(str, final[:3, 3] * 1000.0)), "time": elapsed})

    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scene_id", "im_id", "obj_id", "score", "R", "t", "time"])
        w.writeheader(); w.writerows(out_rows)


if __name__ == "__main__":
    main()
