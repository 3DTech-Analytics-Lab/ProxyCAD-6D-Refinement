#!/usr/bin/env python3
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


VSD_THRESHOLDS = np.asarray([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50], dtype=float)
MSSD_THRESHOLDS = np.asarray([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50], dtype=float)
MSPD_THRESHOLDS = np.asarray([5, 10, 15, 20, 25, 30, 35, 40, 45, 50], dtype=float)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--candidates_csv", required=True)
    p.add_argument("--targets_json", required=True)
    p.add_argument("--models_info_json", required=True)
    p.add_argument("--mssd_errors_json", required=True)
    p.add_argument("--mspd_errors_json", required=True)
    p.add_argument("--vsd_errors_root", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--result_prefix", default="scheme5_full_bop19_oracle")
    p.add_argument("--baseline_prefix", default="scheme1_baseline")
    p.add_argument("--allow_missing_candidates", action="store_true")
    p.add_argument("--allow_incomplete_errors", action="store_true")
    return p.parse_args()


def key_from_row(row):
    return (int(row["scene_id"]), int(row["im_id"]), int(row["obj_id"]))


def load_targets(path):
    targets = []
    for item in json.loads(Path(path).read_text()):
        key = (int(item["scene_id"]), int(item["im_id"]), int(item["obj_id"]))
        targets.extend([key] * int(item.get("inst_count", 1)))
    return targets


def load_candidates(path):
    groups = defaultdict(list)
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        for row in reader:
            groups[key_from_row(row)].append(row)
    return dict(groups), fieldnames


def finite_min_error(err_entry):
    vals = []
    for gt_errors in err_entry.get("errors", {}).values():
        vals.extend(float(v) for v in gt_errors)
    vals = [v for v in vals if math.isfinite(v)]
    return min(vals) if vals else math.inf


def load_error_by_candidate(path, normalize_by_obj_diameter=None):
    errors = {}
    path = Path(path)
    scene_from_file = None
    stem = path.stem
    if stem.startswith("errors_"):
        scene_from_file = int(stem.split("_", 1)[1])
    for err in json.loads(path.read_text()):
        scene_id = int(err.get("scene_id", scene_from_file))
        key = (scene_id, int(err["im_id"]), int(err["obj_id"]))
        est_id = int(err["est_id"])
        value = finite_min_error(err)
        if normalize_by_obj_diameter is not None and math.isfinite(value):
            value /= float(normalize_by_obj_diameter[str(key[2])]["diameter"])
        errors[(key, est_id)] = value
    return errors


def threshold_score(error, thresholds):
    if not math.isfinite(error):
        return 0.0
    return float(np.mean(error <= thresholds))


def write_selected_csv(path, fieldnames, candidates_by_key, targets, choice):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for key in targets:
            if key not in candidates_by_key:
                continue
            rows = candidates_by_key[key]
            idx = choice.get(key, 0)
            if idx >= len(rows):
                idx = 0
            writer.writerow(rows[idx])


def summarize_choice(name, choice, per_candidate_scores, targets):
    rows = []
    missing_count = 0
    zero_score = {"vsd_score": 0.0, "mssd_score": 0.0, "mspd_score": 0.0, "bop19_score": 0.0}
    for key in targets:
        if key not in choice:
            missing_count += 1
            rows.append(zero_score)
            continue
        idx = choice.get(key, 0)
        rows.append(per_candidate_scores[(key, idx)])

    def mean_field(field, subset):
        return float(np.mean([r[field] for r in subset])) if subset else 0.0

    summary = {
        "name": name,
        "targets": len(targets),
        "missing_targets": missing_count,
        "changed_targets": int(sum(choice.get(k, 0) != 0 for k in targets)),
        "ar_vsd": mean_field("vsd_score", rows),
        "ar_mssd": mean_field("mssd_score", rows),
        "ar_mspd": mean_field("mspd_score", rows),
        "ar_bop19": mean_field("bop19_score", rows),
        "by_object": {},
    }
    for obj_id in sorted({k[2] for k in targets}):
        obj_targets = [k for k in targets if k[2] == obj_id]
        obj_rows = []
        obj_missing_count = 0
        for k in obj_targets:
            if k not in choice:
                obj_missing_count += 1
                obj_rows.append(zero_score)
                continue
            obj_rows.append(per_candidate_scores[(k, choice.get(k, 0))])
        summary["by_object"][str(obj_id)] = {
            "targets": len(obj_targets),
            "missing_targets": obj_missing_count,
            "changed_targets": int(sum(choice.get(k, 0) != 0 for k in obj_targets)),
            "ar_vsd": mean_field("vsd_score", obj_rows),
            "ar_mssd": mean_field("mssd_score", obj_rows),
            "ar_mspd": mean_field("mspd_score", obj_rows),
            "ar_bop19": mean_field("bop19_score", obj_rows),
        }
    return summary


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = load_targets(args.targets_json)
    scene_ids = sorted({k[0] for k in targets})
    if len(scene_ids) != 1:
        raise ValueError(f"Expected targets from exactly one scene, got {scene_ids}")
    scene_id = scene_ids[0]
    candidates_by_key, candidate_fields = load_candidates(args.candidates_csv)
    models_info = json.loads(Path(args.models_info_json).read_text())

    mssd_errors = load_error_by_candidate(args.mssd_errors_json, normalize_by_obj_diameter=models_info)
    mspd_errors = load_error_by_candidate(args.mspd_errors_json)

    vsd_errors_by_tau = {}
    vsd_root = Path(args.vsd_errors_root)
    for tau in VSD_THRESHOLDS:
        tau_dir = vsd_root / f"error=vsd_ntop=0_delta=15.000_tau={tau:.3f}"
        tau_path = tau_dir / f"errors_{scene_id:06d}.json"
        if not tau_path.is_file():
            raise FileNotFoundError(tau_path)
        vsd_errors_by_tau[float(tau)] = load_error_by_candidate(tau_path)

    missing = [k for k in targets if k not in candidates_by_key]
    if missing:
        if not args.allow_missing_candidates:
            raise RuntimeError(f"Missing candidate groups for {len(missing)} targets; first={missing[0]}")
        print(f"Allowing {len(missing)} targets with no candidate groups; first={missing[0]}")

    per_candidate_scores = {}
    candidate_count_hist = defaultdict(int)
    missing_errors = []
    for key in targets:
        if key not in candidates_by_key:
            continue
        rows = candidates_by_key[key]
        candidate_count_hist[len(rows)] += 1
        for est_id in range(len(rows)):
            missing_for_candidate = []
            if (key, est_id) not in mssd_errors:
                missing_for_candidate.append("mssd")
            if (key, est_id) not in mspd_errors:
                missing_for_candidate.append("mspd")
            mssd = mssd_errors.get((key, est_id), math.inf)
            mspd = mspd_errors.get((key, est_id), math.inf)
            vsd_hits = []
            vsd_values = {}
            for tau in VSD_THRESHOLDS:
                tau_errors = vsd_errors_by_tau[float(tau)]
                if (key, est_id) not in tau_errors:
                    missing_for_candidate.append(f"vsd_tau_{tau:.2f}")
                vsd = tau_errors.get((key, est_id), math.inf)
                vsd_values[f"vsd_tau_{tau:.2f}"] = vsd
                for correct_th in VSD_THRESHOLDS:
                    vsd_hits.append(float(math.isfinite(vsd) and vsd <= correct_th))
            if missing_for_candidate:
                missing_errors.append((key, est_id, missing_for_candidate))
            vsd_score = float(np.mean(vsd_hits))
            mssd_score = threshold_score(mssd, MSSD_THRESHOLDS)
            mspd_score = threshold_score(mspd, MSPD_THRESHOLDS)
            per_candidate_scores[(key, est_id)] = {
                "scene_id": key[0],
                "im_id": key[1],
                "obj_id": key[2],
                "est_id": est_id,
                "mssd_norm": mssd,
                "mspd": mspd,
                "vsd_score": vsd_score,
                "mssd_score": mssd_score,
                "mspd_score": mspd_score,
                "bop19_score": float(np.mean([vsd_score, mssd_score, mspd_score])),
                **vsd_values,
            }

    if missing_errors and not args.allow_incomplete_errors:
        first_key, first_est_id, first_missing = missing_errors[0]
        raise RuntimeError(
            "Incomplete all-candidate error cache: "
            f"{len(missing_errors)} candidate/error entries are missing; "
            f"first key={first_key}, est_id={first_est_id}, missing={first_missing}. "
            "Regenerate all-candidate errors with eval_calc_errors --n_top=0."
        )

    baseline_choice = {k: 0 for k in targets if k in candidates_by_key}
    oracle_choice = {}
    for key in targets:
        if key not in candidates_by_key:
            continue
        scores = [per_candidate_scores[(key, est_id)]["bop19_score"] for est_id in range(len(candidates_by_key[key]))]
        oracle_choice[key] = int(np.argmax(scores)) if scores else 0

    baseline_csv = out_dir / f"{args.baseline_prefix}_ycbv-test.csv"
    oracle_csv = out_dir / f"{args.result_prefix}_ycbv-test.csv"
    write_selected_csv(baseline_csv, candidate_fields, candidates_by_key, targets, baseline_choice)
    write_selected_csv(oracle_csv, candidate_fields, candidates_by_key, targets, oracle_choice)

    summary = {
        "targets_count": len(targets),
        "missing_candidate_targets_count": len(missing),
        "missing_candidate_targets_first": list(missing[0]) if missing else None,
        "candidate_count_hist": {str(k): v for k, v in sorted(candidate_count_hist.items())},
        "thresholds": {
            "vsd_tau_and_correct_th": VSD_THRESHOLDS.tolist(),
            "mssd_normalized_by_diameter": MSSD_THRESHOLDS.tolist(),
            "mspd_pixels": MSPD_THRESHOLDS.tolist(),
        },
        "schemes_from_candidate_errors": {
            "scheme1_baseline": summarize_choice("scheme1_baseline", baseline_choice, per_candidate_scores, targets),
            args.result_prefix: summarize_choice(args.result_prefix, oracle_choice, per_candidate_scores, targets),
        },
        "notes": [
            "This is a diagnostic oracle over the generated 44-candidate pool, not a deployable gate.",
            "VSD is included with the ten BOP19 tau values; MSSD is normalized by object diameter, matching eval_calc_scores.py.",
            "Rows are mapped back to the original candidate CSV by the BOP errors JSON est_id field.",
        ],
    }
    (out_dir / "full_bop19_oracle_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    diag_path = out_dir / "full_bop19_oracle_selection.csv"
    diag_fields = [
        "scene_id",
        "im_id",
        "obj_id",
        "selected_est_id",
        "baseline_bop19_score",
        "selected_bop19_score",
        "delta_bop19_score",
        "selected_vsd_score",
        "selected_mssd_score",
        "selected_mspd_score",
        "selected_mssd_norm",
        "selected_mspd",
    ]
    with open(diag_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=diag_fields)
        writer.writeheader()
        for key in targets:
            if key not in oracle_choice:
                continue
            idx = oracle_choice[key]
            base = per_candidate_scores[(key, 0)]
            sel = per_candidate_scores[(key, idx)]
            writer.writerow(
                {
                    "scene_id": key[0],
                    "im_id": key[1],
                    "obj_id": key[2],
                    "selected_est_id": idx,
                    "baseline_bop19_score": base["bop19_score"],
                    "selected_bop19_score": sel["bop19_score"],
                    "delta_bop19_score": sel["bop19_score"] - base["bop19_score"],
                    "selected_vsd_score": sel["vsd_score"],
                    "selected_mssd_score": sel["mssd_score"],
                    "selected_mspd_score": sel["mspd_score"],
                    "selected_mssd_norm": sel["mssd_norm"],
                    "selected_mspd": sel["mspd"],
                }
            )

    print(json.dumps(summary["schemes_from_candidate_errors"], indent=2))
    print(f"Wrote {baseline_csv}")
    print(f"Wrote {oracle_csv}")


if __name__ == "__main__":
    main()
