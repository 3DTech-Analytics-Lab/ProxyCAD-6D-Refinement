import argparse
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image
from scipy import ndimage


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fuse FoundationPose ref_views RGB-D + mask into an object-frame point cloud."
    )
    parser.add_argument("--object_dir", required=True, help="Path to ob_XXXXXXX directory")
    parser.add_argument("--path_out", required=True, help="Output fused .ply")
    parser.add_argument("--depth_dir", default="depth_enhanced")
    parser.add_argument("--mask_dir", default="mask")
    parser.add_argument("--depth_scale", type=float, default=1000.0)
    parser.add_argument("--depth_min", type=float, default=0.0)
    parser.add_argument("--depth_max", type=float, default=10.0)
    parser.add_argument("--depth_median_size", type=int, default=0)
    parser.add_argument("--mask_threshold", type=int, default=0)
    parser.add_argument("--mask_erode", type=int, default=0)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--voxel_size", type=float, default=0.003)
    parser.add_argument("--remove_outliers", type=int, default=1)
    parser.add_argument("--keep_largest_cluster", type=int, default=1)
    parser.add_argument("--dbscan_eps", type=float, default=0.015)
    parser.add_argument("--dbscan_min_points", type=int, default=20)
    parser.add_argument("--max_points", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=2023)
    return parser.parse_args()


def load_image(path):
    return np.asarray(Image.open(path))


def refine_depth_mask(depth, mask, depth_scale, depth_min, depth_max, depth_median_size, mask_threshold, mask_erode):
    depth_m = depth.astype(np.float64) / depth_scale
    valid_mask = mask > mask_threshold
    if mask_erode > 0:
        valid_mask = ndimage.binary_erosion(valid_mask, iterations=mask_erode)
    valid_depth = depth_m > depth_min
    if depth_max > 0:
        valid_depth &= depth_m < depth_max
    valid = valid_mask & valid_depth
    if depth_median_size and depth_median_size > 1:
        filtered = ndimage.median_filter(depth_m, size=depth_median_size)
        depth_m = np.where(valid, filtered, depth_m)
    return depth_m, valid


def depth_to_points(depth, mask, K, cam_in_ob, depth_scale, depth_min, depth_max, depth_median_size, mask_threshold, mask_erode, stride):
    if stride > 1:
        depth = depth[::stride, ::stride]
        mask = mask[::stride, ::stride]
        K = K.copy()
        K[0, :] /= stride
        K[1, :] /= stride

    depth_m, valid = refine_depth_mask(depth, mask, depth_scale, depth_min, depth_max, depth_median_size, mask_threshold, mask_erode)
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float64)

    v, u = np.nonzero(valid)
    z = depth_m[v, u]
    x = (u.astype(np.float64) - K[0, 2]) * z / K[0, 0]
    y = (v.astype(np.float64) - K[1, 2]) * z / K[1, 1]
    pts_cam = np.column_stack([x, y, z, np.ones_like(z)])
    pts_ob = (cam_in_ob @ pts_cam.T).T[:, :3]
    return pts_ob


def make_pcd(points):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    return pcd


def keep_largest_cluster(pcd, eps, min_points):
    labels = np.asarray(pcd.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False))
    valid = labels >= 0
    if not np.any(valid):
        return pcd
    counts = np.bincount(labels[valid])
    largest = int(np.argmax(counts))
    indices = np.flatnonzero(labels == largest)
    return pcd.select_by_index(indices)


def limit_points(points, max_points, seed):
    if max_points <= 0 or len(points) <= max_points:
        return points
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(points), size=max_points, replace=False)
    return points[indices]


def main():
    args = parse_args()
    object_dir = Path(args.object_dir)
    K = np.loadtxt(object_dir / "K.txt").reshape(3, 3)
    depth_dir = object_dir / args.depth_dir
    mask_dir = object_dir / args.mask_dir
    pose_dir = object_dir / "cam_in_ob"

    all_points = []
    for depth_path in sorted(depth_dir.glob("*.png")):
        stem = depth_path.stem
        mask_path = mask_dir / f"{stem}.png"
        pose_path = pose_dir / f"{stem}.txt"
        if not mask_path.exists() or not pose_path.exists():
            continue
        depth = load_image(depth_path)
        mask = load_image(mask_path)
        cam_in_ob = np.loadtxt(pose_path).reshape(4, 4)
        pts = depth_to_points(depth, mask, K, cam_in_ob, args.depth_scale, args.depth_min, args.depth_max, args.depth_median_size, args.mask_threshold, args.mask_erode, args.stride)
        if len(pts):
            all_points.append(pts)

    if not all_points:
        raise RuntimeError(f"No valid masked depth points found in {object_dir}")

    points = np.concatenate(all_points, axis=0)
    points = limit_points(points, args.max_points, args.seed)
    pcd = make_pcd(points)
    if args.voxel_size > 0:
        pcd = pcd.voxel_down_sample(args.voxel_size)
    if args.remove_outliers:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    if args.keep_largest_cluster:
        pcd = keep_largest_cluster(pcd, args.dbscan_eps, args.dbscan_min_points)

    path_out = Path(args.path_out)
    path_out.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(path_out), pcd)
    print(f"wrote {path_out}")
    print(f"points={len(pcd.points)}")


if __name__ == "__main__":
    main()
