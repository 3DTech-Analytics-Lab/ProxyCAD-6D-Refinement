#!/usr/bin/env python3
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


POLICIES = {
    "fp_scorer",
    "mask_iou",
    "mask_recall",
    "depth_mae",
    "depth_inlier",
    "depth_coverage",
    "combo_v1",
}


def parse_args():
    p = argparse.ArgumentParser(description="Export selected BOP CSVs from precomputed candidate geometry metrics.")
    p.add_argument("--candidates_csv", required=True)
    p.add_argument("--metrics_csv", required=True)
    p.add_argument("--targets_json", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--policies", default="mask_recall,combo_v1")
    p.add_argument("--dataset_suffix", default="ycbv-test", help="Suffix used in exported BOP filenames, e.g. ycbv-test or lmo-test.")
    return p.parse_args()


def key_from_row(row):
    return (int(row["scene_id"]), int(row["im_id"]), int(row["obj_id"]))


def load_targets(path):
    targets = []
    for item in json.loads(Path(path).read_text()):
        key = (int(item["scene_id"]), int(item["im_id"]), int(item["obj_id"]))
        targets.extend([key] * int(item.get("inst_count", 1)))
    return targets


def load_grouped_csv(path, cast_metrics=False):
    groups = defaultdict(list)
    fieldnames = None
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        for row in reader:
            key = key_from_row(row)
            if cast_metrics:
                parsed = {}
                for name, value in row.items():
                    if name in {"scene_id", "im_id", "obj_id", "cand_idx"}:
                        parsed[name] = int(value)
                    else:
                        parsed[name] = float(value) if value not in {"", "inf"} else math.inf
                row = parsed
            groups[key].append(row)
    return dict(groups), fieldnames


def choose_idx(rows, policy):
    if policy == "fp_scorer":
        vals = [r["fp_score"] for r in rows]
        return int(max(range(len(vals)), key=vals.__getitem__))
    if policy == "mask_iou":
        vals = [r["mask_iou"] for r in rows]
        return int(max(range(len(vals)), key=vals.__getitem__))
    if policy == "mask_recall":
        vals = [r["mask_recall"] for r in rows]
        return int(max(range(len(vals)), key=vals.__getitem__))
    if policy == "depth_mae":
        vals = [r["depth_mae"] if math.isfinite(r["depth_mae"]) else 1e9 for r in rows]
        return int(min(range(len(vals)), key=vals.__getitem__))
    if policy == "depth_inlier":
        vals = [r["depth_inlier_frac"] for r in rows]
        return int(max(range(len(vals)), key=vals.__getitem__))
    if policy == "depth_coverage":
        vals = [r["depth_coverage"] for r in rows]
        return int(max(range(len(vals)), key=vals.__getitem__))
    if policy == "combo_v1":
        vals = []
        for r in rows:
            mae = r["depth_mae"] if math.isfinite(r["depth_mae"]) else 0.2
            vals.append(
                2.0 * r["depth_inlier_frac"]
                + r["mask_iou"]
                + 0.5 * r["depth_coverage"]
                - 2.0 * mae
                + 0.01 * r["fp_score"]
            )
        return int(max(range(len(vals)), key=vals.__getitem__))
    raise ValueError(policy)


def write_csv(path, fieldnames, candidates_by_key, metrics_by_key, targets, policy):
    changed = 0
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for key in targets:
            idx = choose_idx(metrics_by_key[key], policy)
            changed += int(idx != 0)
            writer.writerow(candidates_by_key[key][idx])
    return changed


def main():
    args = parse_args()
    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    unknown = sorted(set(policies) - POLICIES)
    if unknown:
        raise ValueError(f"Unknown policies: {unknown}")

    targets = load_targets(args.targets_json)
    candidates_by_key, fieldnames = load_grouped_csv(args.candidates_csv)
    metrics_by_key, _ = load_grouped_csv(args.metrics_csv, cast_metrics=True)
    missing = [k for k in targets if k not in candidates_by_key or k not in metrics_by_key]
    if missing:
        raise RuntimeError(f"Missing candidate/metric groups for {len(missing)} targets; first={missing[0]}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for policy in policies:
        path = out_dir / f"{policy}_{args.dataset_suffix}.csv"
        changed = write_csv(path, fieldnames, candidates_by_key, metrics_by_key, targets, policy)
        summary[policy] = {"csv": str(path), "targets": len(targets), "changed_targets": changed}
        print(f"{policy}: wrote {len(targets)} rows, changed {changed}, path={path}")
    (out_dir / "geometry_policy_export_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
