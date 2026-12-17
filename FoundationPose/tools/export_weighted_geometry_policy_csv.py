#!/usr/bin/env python3
"""Export candidate CSVs using the fixed eight-feature linear selector."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


FEATURES = (
    "mask_iou",
    "mask_recall",
    "mask_precision",
    "depth_inlier_frac",
    "depth_coverage",
    "neg_depth_mae",
    "fp_score",
    "neg_area_log_abs",
)

WEIGHTS = {
    "wtransC": (-0.124870, 0.241000, 0.289090, -0.059660,
                0.011560, 0.048320, 0.041380, -0.089660),
    "wlc03": (-0.202374, 0.194251, 0.447360, -0.131668,
              0.056400, 0.104440, 0.022099, -0.021138),
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates_csv", required=True)
    parser.add_argument("--metrics_csv", required=True)
    parser.add_argument("--targets_json", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--dataset_suffix", default="ycbv-test")
    parser.add_argument("--policies", default="wtransC,wlc03")
    parser.add_argument("--margin", type=float, default=0.0)
    return parser.parse_args()


def key_from_row(row):
    return (int(row["scene_id"]), int(row["im_id"]), int(row["obj_id"]))


def load_targets(path):
    targets = []
    for item in json.loads(Path(path).read_text()):
        key = (int(item["scene_id"]), int(item["im_id"]), int(item["obj_id"]))
        targets.extend([key] * int(item.get("inst_count", 1)))
    return targets


def load_grouped(path, parse_values=False):
    groups = defaultdict(list)
    fieldnames = None
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        for raw in reader:
            row = raw
            if parse_values:
                row = {}
                for name, value in raw.items():
                    if name in {"scene_id", "im_id", "obj_id", "cand_idx"}:
                        row[name] = int(value)
                    else:
                        row[name] = float(value) if value not in {"", "inf"} else math.inf
            groups[key_from_row(row)].append(row)
    return dict(groups), fieldnames


def norm_high(values):
    arr = np.asarray(values, dtype=float)
    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros_like(arr)
    filled = arr.copy()
    filled[~finite] = np.nanmin(filled[finite])
    lo = np.nanmin(filled)
    hi = np.nanmax(filled)
    if hi <= lo:
        return np.zeros_like(arr)
    return (filled - lo) / (hi - lo)


def norm_low(values):
    arr = np.asarray(values, dtype=float)
    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros_like(arr)
    filled = arr.copy()
    filled[~finite] = np.nanmax(filled[finite])
    return norm_high(-filled)


def area_log_good(row):
    render_area = float(row["render_area"])
    mask_area = float(row["mask_area"])
    if render_area <= 0 or mask_area <= 0:
        return -math.inf
    return -abs(math.log(render_area / mask_area))


def feature_vectors(rows):
    raw = {
        "mask_iou": [r["mask_iou"] for r in rows],
        "mask_recall": [r["mask_recall"] for r in rows],
        "mask_precision": [r["mask_precision"] for r in rows],
        "depth_inlier_frac": [r["depth_inlier_frac"] for r in rows],
        "depth_coverage": [r["depth_coverage"] for r in rows],
        "neg_depth_mae": [r["depth_mae"] for r in rows],
        "fp_score": [r["fp_score"] for r in rows],
        "neg_area_log_abs": [area_log_good(r) for r in rows],
    }
    vectors = {}
    for name, values in raw.items():
        vectors[name] = norm_low(values) if name in {"neg_depth_mae"} else norm_high(values)
    return vectors


def choose(rows, weights, margin):
    vectors = feature_vectors(rows)
    score = np.zeros(len(rows), dtype=float)
    for name, weight in zip(FEATURES, weights):
        score += float(weight) * vectors[name]
    best_idx = int(np.argmax(score))
    selected_idx = best_idx if float(score[best_idx] - score[0]) >= margin else 0
    return selected_idx, best_idx, score


def write_policy(path, fields, candidates, targets, choices):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for key in targets:
            writer.writerow(candidates[key][choices[key]])


def main():
    args = parse_args()
    policies = [name.strip() for name in args.policies.split(",") if name.strip()]
    unknown = sorted(set(policies) - set(WEIGHTS))
    if unknown:
        raise ValueError(f"unknown policies: {unknown}")

    targets = load_targets(args.targets_json)
    candidates, candidate_fields = load_grouped(args.candidates_csv)
    metrics, _ = load_grouped(args.metrics_csv, parse_values=True)
    missing = [key for key in targets if key not in candidates or key not in metrics]
    if missing:
        raise RuntimeError(f"missing candidate/metric groups: {len(missing)}, first={missing[0]}")
    for key in targets:
        if len(candidates[key]) != len(metrics[key]):
            raise RuntimeError(f"candidate/metric count mismatch for {key}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for policy in policies:
        choices = {}
        diagnostics = []
        for key in targets:
            selected_idx, best_idx, scores = choose(metrics[key], WEIGHTS[policy], args.margin)
            choices[key] = selected_idx
            diagnostics.append({
                "scene_id": key[0],
                "im_id": key[1],
                "obj_id": key[2],
                "selected_idx": selected_idx,
                "best_idx": best_idx,
                "init_score": float(scores[0]),
                "best_score": float(scores[best_idx]),
                "score_margin": float(scores[best_idx] - scores[0]),
            })
        csv_path = out_dir / f"{policy}_{args.dataset_suffix}.csv"
        write_policy(csv_path, candidate_fields, candidates, targets, choices)
        selection_path = out_dir / f"{policy}_{args.dataset_suffix}_selection.csv"
        with open(selection_path, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(diagnostics[0]))
            writer.writeheader()
            writer.writerows(diagnostics)
        summary[policy] = {
            "csv": str(csv_path),
            "selection_csv": str(selection_path),
            "targets": len(targets),
            "changed_targets": int(sum(choices[key] != 0 for key in targets)),
            "margin": args.margin,
            "features": list(FEATURES),
            "weights": list(WEIGHTS[policy]),
        }
        print(json.dumps(summary[policy], sort_keys=True))

    (out_dir / "weighted_policy_export_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
