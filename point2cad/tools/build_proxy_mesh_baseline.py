#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d


OBJECT_IDS = [1, 6, 14, 19, 20]


def parse_args():
    p = argparse.ArgumentParser(description="Build direct proxy meshes from fused RGB-D point clouds.")
    p.add_argument("--input_root", default="/private/point2cad/generalization/scene48_base_eps014")
    p.add_argument("--out_root", default="/private/point2cad/proxy_mesh_baselines/scene48_direct_observed")
    p.add_argument("--object_ids", default="1,6,14,19,20")
    p.add_argument("--methods", default="ball_pivoting,alpha")
    p.add_argument("--normal_radius", type=float, default=0.012)
    p.add_argument("--normal_max_nn", type=int, default=40)
    p.add_argument("--poisson_depth", type=int, default=8)
    p.add_argument("--alpha", type=float, default=0.015)
    p.add_argument("--bpa_radii", default="0.004,0.008,0.012,0.018")
    p.add_argument("--smooth_iterations", type=int, default=1)
    return p.parse_args()


def read_pcd(path):
    pcd = o3d.io.read_point_cloud(str(path))
    if pcd.is_empty():
        raise RuntimeError(f"Empty point cloud: {path}")
    return pcd


def prepare_pcd(pcd, normal_radius, normal_max_nn):
    pcd = pcd.voxel_down_sample(0.002)
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=normal_radius, max_nn=normal_max_nn)
    )
    pcd.orient_normals_consistent_tangent_plane(30)
    return pcd


def clean_mesh(mesh, smooth_iterations):
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_non_manifold_edges()
    mesh.remove_unreferenced_vertices()
    if smooth_iterations > 0 and len(mesh.triangles) > 0:
        mesh = mesh.filter_smooth_simple(number_of_iterations=smooth_iterations)
        mesh.compute_vertex_normals()
    return mesh


def build_ball_pivoting(pcd, radii, smooth_iterations):
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
        pcd, o3d.utility.DoubleVector(radii)
    )
    return clean_mesh(mesh, smooth_iterations)


def build_alpha(pcd, alpha, smooth_iterations):
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(pcd, alpha)
    mesh.compute_vertex_normals()
    return clean_mesh(mesh, smooth_iterations)


def bbox_stats(geometry):
    bbox = geometry.get_axis_aligned_bounding_box()
    extent = np.asarray(bbox.get_extent(), dtype=float)
    center = np.asarray(bbox.get_center(), dtype=float)
    return {
        "center": center.tolist(),
        "extent": extent.tolist(),
        "max_extent": float(extent.max()),
    }


def write_mesh(mesh, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = o3d.io.write_triangle_mesh(str(path), mesh, write_ascii=False)
    if not ok:
        raise RuntimeError(f"Failed to write mesh: {path}")


def main():
    args = parse_args()
    object_ids = [int(x) for x in args.object_ids.split(",") if x.strip()]
    methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    radii = [float(x) for x in args.bpa_radii.split(",") if x.strip()]
    input_root = Path(args.input_root)
    out_root = Path(args.out_root)

    summary = []
    for obj_id in object_ids:
        obj_name = f"ob_{obj_id:07d}"
        pcd_path = input_root / obj_name / f"{obj_name}_fused.ply"
        pcd = prepare_pcd(read_pcd(pcd_path), args.normal_radius, args.normal_max_nn)
        obj_out = out_root / obj_name
        obj_out.mkdir(parents=True, exist_ok=True)
        o3d.io.write_point_cloud(str(obj_out / "fused_observed_object_frame.ply"), pcd)

        item = {
            "object": obj_name,
            "input_point_cloud": str(pcd_path),
            "output_point_cloud": str(obj_out / "fused_observed_object_frame.ply"),
            "point_count": len(pcd.points),
            "point_cloud_bbox": bbox_stats(pcd),
            "meshes": {},
        }

        if "ball_pivoting" in methods:
            mesh = build_ball_pivoting(pcd, radii, args.smooth_iterations)
            path = obj_out / "ball_pivoting_object_frame.ply"
            write_mesh(mesh, path)
            item["meshes"]["ball_pivoting"] = {
                "path": str(path),
                "vertices": len(mesh.vertices),
                "faces": len(mesh.triangles),
                "bbox": bbox_stats(mesh),
                "radii": radii,
            }

        if "alpha" in methods:
            mesh = build_alpha(pcd, args.alpha, args.smooth_iterations)
            path = obj_out / "alpha_object_frame.ply"
            write_mesh(mesh, path)
            item["meshes"]["alpha"] = {
                "path": str(path),
                "vertices": len(mesh.vertices),
                "faces": len(mesh.triangles),
                "bbox": bbox_stats(mesh),
                "alpha": args.alpha,
            }

        summary.append(item)
        print(f"{obj_name}: points={item['point_count']} meshes={list(item['meshes'])}")

    (out_root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {out_root / 'summary.json'}")


if __name__ == "__main__":
    main()
