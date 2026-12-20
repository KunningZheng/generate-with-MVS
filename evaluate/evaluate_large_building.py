"""Evaluate non-facade GT lines of one large building in raw reconstruction coordinates."""

import csv
import json
import math
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Editable parameters
# ---------------------------------------------------------------------------
DATASET_DIR = Path(
    "/home/rylynn/Pictures/LinesDetection_Workspace/datasets/"
    "Dublin_with_down/train_T_315000_233500_finaltry"
)
GT_DIR = DATASET_DIR / "large_building_line_new"
GT_CSV_GLOB = "large_building_line_new.csv"
GEO_ALIGNED_DIR = DATASET_DIR / "geo_aligned"
MAIN_METHODS = (
    "ELSRPP_Ours_stage10_mode5",
    "ELSRPP_md_without_noisefilter",
    "Line3D++_md",
    "ELSRPP_DeepLSD_stage10_mode5",
    "ELSRPP_LSD_stage10_mode5"
)
METHODS = (
    'sup0_s10_5',
    'sup1_s10_5',
    'sup2_s10_5',
    'sup3_s10_5',
    'sup4_s10_5',
    'sup5_s10_5',
    'sup5_s10_3',
    'sup5_s10_0',
)
# GT and predictions use raw local coordinates; no center offset or registration.
EXCLUDE_VERTICAL_WITHIN_DEG = 5.0
DISTANCE_THRESHOLD_M = 0.3
ANGLE_THRESHOLD_DEG = 10.0
SAMPLE_STEP_M = 0.05
OUTPUT_CSV = Path(__file__).resolve().parent / "large_building_results/ablation_modes/large_building_summary_dublin.csv"
BY_BUILDING_CSV = (
    Path(__file__).resolve().parent
    / "large_building_results/ablation_modes/large_building_by_building_dublin.csv"
)

# Limits temporary arrays during exact point-to-segment distance computation.
SEGMENT_CHUNK_SIZE = 1024
# Squared-distance tolerance used only to identify genuinely tied nearest lines.
NEAREST_TIE_ATOL_M2 = 1e-12


def read_gt_lines(path, building_id, *, include_vertical=False):
    required = {"id", "name", "x1", "y1", "z1", "x2", "y2", "z2"}
    lines = []
    with path.open("r", encoding="utf-8-sig", newline="") as infile:
        reader = csv.DictReader(infile)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"GT CSV 缺少字段: {sorted(required)}")
        for line_number, row in enumerate(reader, start=2):
            try:
                start = np.array([row["x1"], row["y1"], row["z1"]], dtype=float)
                end = np.array([row["x2"], row["y2"], row["z2"]], dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"GT CSV 第 {line_number} 行坐标无效") from exc
            if not (np.isfinite(start).all() and np.isfinite(end).all()):
                raise ValueError(f"GT CSV 第 {line_number} 行包含非有限坐标")
            length = float(np.linalg.norm(end - start))
            if length == 0.0:
                raise ValueError(f"GT CSV 第 {line_number} 行是零长度线段")
            delta = end - start
            tilt = math.degrees(math.atan2(math.hypot(*delta[:2]), abs(delta[2])))
            if not include_vertical and tilt <= EXCLUDE_VERTICAL_WITHIN_DEG:
                continue
            lines.append(
                {"building_id": building_id, "id": row["id"],
                 "name": row["name"], "start": start, "end": end,
                 "length": length}
            )
    if not lines:
        raise ValueError(f"GT CSV 筛选后没有可评估的标注线: {path}")
    return lines


def read_all_buildings(directory, pattern, *, include_vertical=False):
    paths = list(directory.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"没有找到 GT CSV: {directory / pattern}")

    def sort_key(path):
        suffix = path.stem.rsplit("_", 1)[-1]
        return (0, int(suffix)) if suffix.isdigit() else (1, path.name)

    buildings = []
    seen_ids = set()
    for path in sorted(paths, key=sort_key):
        building_id = path.stem
        if building_id in seen_ids:
            raise ValueError(f"重复的 building_id: {building_id}")
        seen_ids.add(building_id)
        buildings.append(
            {"building_id": building_id, "path": path,
             "lines": read_gt_lines(path, building_id, include_vertical=include_vertical)}
        )
    return buildings


def gt_bounds(lines, padding):
    points = np.vstack(
        [point for line in lines for point in (line["start"], line["end"])]
    )
    return points.min(axis=0) - padding, points.max(axis=0) + padding


def read_raw_txt_candidates(folder, building_bounds):
    """Read every Line3D++ segment in the same local frame as the GT CSV."""
    paths = sorted(folder.glob("Line3D++*.txt"))
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one Line3D++ TXT in {folder}, got {paths}")
    starts, ends = [], []
    total_segments = 0
    with paths[0].open(encoding="utf-8") as source:
        for row_number, row in enumerate(source, 1):
            fields = row.split()
            if not fields:
                continue
            try:
                count = int(fields[0])
                support_start = 1 + count * 6
                supports = int(fields[support_start])
                if count < 1 or supports < 0 or len(fields) != support_start + 1 + supports * 6:
                    raise ValueError("Invalid segment/support count")
                geometry = np.asarray(fields[1:support_start], dtype=float).reshape(count, 2, 3)
                if not np.isfinite(geometry).all():
                    raise ValueError("Non-finite coordinates")
                if np.any(np.all(geometry[:, 0] == geometry[:, 1], axis=1)):
                    raise ValueError("Zero-length segment")
            except (ValueError, IndexError) as exc:
                raise ValueError(f"{paths[0]} 第 {row_number} 行格式无效") from exc
            total_segments += count
            low = geometry.min(axis=1)
            high = geometry.max(axis=1)
            mask = np.zeros(count, dtype=bool)
            for bounds_min, bounds_max in building_bounds:
                mask |= np.all(high >= bounds_min, axis=1) & np.all(low <= bounds_max, axis=1)
            starts.extend(geometry[mask, 0])
            ends.extend(geometry[mask, 1])
    if total_segments == 0:
        raise ValueError(f"TXT 中没有线段: {paths[0]}")
    return (np.asarray(starts, dtype=float).reshape(-1, 3),
            np.asarray(ends, dtype=float).reshape(-1, 3), total_segments, paths[0])


def segments_in_bounds(starts, ends, bounds_min, bounds_max):
    if len(starts) == 0:
        return starts, ends
    mask = np.all(np.maximum(starts, ends) >= bounds_min, axis=1) & np.all(
        np.minimum(starts, ends) <= bounds_max, axis=1
    )
    return starts[mask], ends[mask]


def sample_line_midpoints(line, step):
    count = max(1, math.ceil(line["length"] / step))
    fractions = (np.arange(count, dtype=float) + 0.5) / count
    points = line["start"] + fractions[:, None] * (
        line["end"] - line["start"]
    )
    return points, line["length"] / count


def nearest_distances_and_angles(points, gt_direction, starts, ends):
    point_count = len(points)
    best_distance2 = np.full(point_count, np.inf)
    best_angle = np.full(point_count, np.inf)
    if len(starts) == 0:
        return np.sqrt(best_distance2), best_angle

    for offset in range(0, len(starts), SEGMENT_CHUNK_SIZE):
        chunk_starts = starts[offset:offset + SEGMENT_CHUNK_SIZE]
        vectors = ends[offset:offset + SEGMENT_CHUNK_SIZE] - chunk_starts
        length2 = np.einsum("ij,ij->i", vectors, vectors)
        directions = vectors / np.sqrt(length2)[:, None]
        dots = np.clip(np.abs(directions @ gt_direction), 0.0, 1.0)
        angles = np.degrees(np.arccos(dots))

        relative = points[:, None, :] - chunk_starts[None, :, :]
        projection = np.einsum("pci,ci->pc", relative, vectors) / length2
        projection = np.clip(projection, 0.0, 1.0)
        closest = chunk_starts[None, :, :] + projection[:, :, None] * vectors
        residual = points[:, None, :] - closest
        distance2 = np.einsum("pci,pci->pc", residual, residual)

        chunk_min = distance2.min(axis=1)
        tied = np.isclose(
            distance2, chunk_min[:, None], rtol=0.0, atol=NEAREST_TIE_ATOL_M2
        )
        chunk_angle = np.where(tied, angles[None, :], np.inf).min(axis=1)

        closer = chunk_min < best_distance2 - NEAREST_TIE_ATOL_M2
        tied_with_best = np.isclose(
            chunk_min, best_distance2, rtol=0.0, atol=NEAREST_TIE_ATOL_M2
        )
        best_angle = np.where(
            closer, chunk_angle,
            np.where(tied_with_best, np.minimum(best_angle, chunk_angle), best_angle),
        )
        best_distance2 = np.where(closer, chunk_min, np.minimum(best_distance2, chunk_min))

    return np.sqrt(best_distance2), best_angle


def evaluate_method(lines, starts, ends):
    coverages = []
    covered_lengths = []
    total_samples = 0
    covered_samples = 0
    for line in lines:
        points, interval_length = sample_line_midpoints(line, SAMPLE_STEP_M)
        gt_direction = (line["end"] - line["start"]) / line["length"]
        # A segment outside this padded box cannot cover any sample.
        bounds = gt_bounds([line], DISTANCE_THRESHOLD_M + 1e-6)
        candidates = segments_in_bounds(starts, ends, *bounds)
        distances, angles = nearest_distances_and_angles(
            points, gt_direction, *candidates
        )
        covered = (distances <= DISTANCE_THRESHOLD_M) & (
            angles <= ANGLE_THRESHOLD_DEG
        )
        covered_length = float(covered.sum() * interval_length)
        covered_lengths.append(covered_length)
        coverages.append(covered_length / line["length"])
        total_samples += len(points)
        covered_samples += int(covered.sum())

    lengths = np.array([line["length"] for line in lines])
    coverage_array = np.array(coverages)
    total_length = float(lengths.sum())
    covered_length = float(np.sum(covered_lengths))
    metrics = {
        "total_gt_length_m": total_length,
        "covered_gt_length_m": covered_length,
        "length_recall_percent": 100.0 * covered_length / total_length,
        "mean_line_coverage_percent": 100.0 * float(coverage_array.mean()),
        "median_line_coverage_percent": 100.0 * float(np.median(coverage_array)),
        "rc50_percent": 100.0 * float(np.mean(coverage_array >= 0.50)),
        "rc80_percent": 100.0 * float(np.mean(coverage_array >= 0.80)),
        "rc95_percent": 100.0 * float(np.mean(coverage_array >= 0.95)),
        "gt_sample_count": total_samples,
        "covered_sample_count": covered_samples,
    }
    return metrics, coverage_array


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"没有可写入的数据: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as outfile:
        writer = csv.DictWriter(outfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows):
    print("\nWhole-building line evaluation (percent)")
    print(
        f"{'Method':42s} {'Recall':>8s} {'Mean':>8s} {'Median':>8s} "
        f"{'RC50':>8s} {'RC80':>8s} {'RC95':>8s}"
    )
    for row in rows:
        print(
            f"{row['method']:42s} "
            f"{row['overall_length_recall_percent']:8.2f} "
            f"{row['mean_line_coverage_percent']:8.2f} "
            f"{row['median_line_coverage_percent']:8.2f} "
            f"{row['rc50_percent']:8.2f} {row['rc80_percent']:8.2f} "
            f"{row['rc95_percent']:8.2f}"
        )


def main(*, include_vertical=False):
    if DISTANCE_THRESHOLD_M <= 0 or SAMPLE_STEP_M <= 0:
        raise ValueError("距离阈值和采样步长必须大于 0")
    if not 0 <= ANGLE_THRESHOLD_DEG <= 90:
        raise ValueError("无向夹角阈值必须在 [0, 90] 度内")

    buildings = read_all_buildings(GT_DIR, GT_CSV_GLOB, include_vertical=include_vertical)
    all_lines = [line for building in buildings for line in building["lines"]]
    building_bounds = [
        gt_bounds(building["lines"], DISTANCE_THRESHOLD_M)
        for building in buildings
    ]
    rows = []
    building_rows = []
    input_sources = {}
    for method in METHODS:
        print(f"Evaluating {method} ...", flush=True)
        starts, ends, total_segments, source_path = read_raw_txt_candidates(
            GEO_ALIGNED_DIR / method, building_bounds
        )
        input_sources[method] = {
            "source": str(source_path), "format": "Line3D++ TXT",
            "coordinate_frame": "raw_reconstruction",
            "center_offset_applied": False, "registration": None,
            "exclude_vertical_within_deg": None if include_vertical else EXCLUDE_VERTICAL_WITHIN_DEG,
            "gt_csv": [str(building["path"]) for building in buildings],
        }
        method_building_metrics = []
        all_coverages = []
        for building, (bounds_min, bounds_max) in zip(buildings, building_bounds):
            building_starts, building_ends = segments_in_bounds(
                starts, ends, bounds_min, bounds_max
            )
            metrics, coverages = evaluate_method(
                building["lines"], building_starts, building_ends
            )
            method_building_metrics.append(metrics)
            all_coverages.append(coverages)
            building_rows.append(
                {
                    "method": method,
                    "building_id": building["building_id"],
                    "gt_csv": building["path"].name,
                    "distance_threshold_m": DISTANCE_THRESHOLD_M,
                    "angle_threshold_deg": ANGLE_THRESHOLD_DEG,
                    "sample_step_m": SAMPLE_STEP_M,
                    "gt_line_count": len(building["lines"]),
                    "candidate_segment_count": len(building_starts),
                    **metrics,
                }
            )

        coverage_array = np.concatenate(all_coverages)
        total_gt_length = sum(
            metrics["total_gt_length_m"] for metrics in method_building_metrics
        )
        covered_gt_length = sum(
            metrics["covered_gt_length_m"] for metrics in method_building_metrics
        )
        building_recalls = np.array(
            [metrics["length_recall_percent"] for metrics in method_building_metrics]
        )
        rows.append(
            {
                "method": method,
                "distance_threshold_m": DISTANCE_THRESHOLD_M,
                "angle_threshold_deg": ANGLE_THRESHOLD_DEG,
                "sample_step_m": SAMPLE_STEP_M,
                "building_count": len(buildings),
                "gt_line_count": len(all_lines),
                "reconstructed_segment_count": total_segments,
                "candidate_segment_count": len(starts),
                "total_gt_length_m": total_gt_length,
                "covered_gt_length_m": covered_gt_length,
                "overall_length_recall_percent": (
                    100.0 * covered_gt_length / total_gt_length
                ),
                "macro_building_recall_percent": float(building_recalls.mean()),
                "median_building_recall_percent": float(
                    np.median(building_recalls)
                ),
                "mean_line_coverage_percent": 100.0 * float(
                    coverage_array.mean()
                ),
                "median_line_coverage_percent": 100.0 * float(
                    np.median(coverage_array)
                ),
                "rc50_percent": 100.0 * float(np.mean(coverage_array >= 0.50)),
                "rc80_percent": 100.0 * float(np.mean(coverage_array >= 0.80)),
                "rc95_percent": 100.0 * float(np.mean(coverage_array >= 0.95)),
                "gt_sample_count": sum(
                    metrics["gt_sample_count"] for metrics in method_building_metrics
                ),
                "covered_sample_count": sum(
                    metrics["covered_sample_count"]
                    for metrics in method_building_metrics
                ),
            }
        )
        print(
            f"  {total_segments:,} segments; {len(starts):,} exact-search candidates"
        )

    def result_path(path):
        if not include_vertical:
            return path
        root = Path(__file__).resolve().parent / "large_building_results"
        return root / GT_DIR.name / path.relative_to(root)

    summary = result_path(OUTPUT_CSV)
    detail = result_path(BY_BUILDING_CSV)
    write_csv(summary, rows)
    write_csv(detail, building_rows)
    summary.with_suffix(".inputs.json").write_text(
        json.dumps(input_sources, indent=2) + "\n", encoding="utf-8"
    )
    print_summary(rows)
    print(f"\nSaved: {summary}")
    print(f"Saved: {detail}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", action="store_true",
                        help="Evaluate the main comparison instead of ablation modes.")
    parser.add_argument("--include-vertical", action="store_true",
                        help="Evaluate all GT lines in a separate dataset subdirectory.")
    args = parser.parse_args()
    if args.main:
        METHODS = MAIN_METHODS
        OUTPUT_CSV = OUTPUT_CSV.parents[1] / OUTPUT_CSV.name
        BY_BUILDING_CSV = BY_BUILDING_CSV.parents[1] / BY_BUILDING_CSV.name
    main(include_vertical=args.include_vertical)
