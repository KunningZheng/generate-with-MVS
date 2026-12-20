"""Evaluate reconstructed 3D line segments against manually labelled ridges."""

from array import array
import csv
import json
import math
from pathlib import Path

import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


# ---------------------------------------------------------------------------
# Editable parameters
# ---------------------------------------------------------------------------
DATASET_DIR = Path(
    "/home/rylynn/Pictures/LinesDetection_Workspace/datasets/"
    "Dublin_with_down/train_T_315000_233500_finaltry"  # nanjing_dji_no2
)
GT_DIR = DATASET_DIR / "ridge_line"
GT_CSV_GLOB = "building_ridge_*.csv"
GEO_ALIGNED_DIR = DATASET_DIR / "geo_aligned"
METHODS = (
    'Line3D++_md',
    'ELSRPP_md_without_noisefilter',
    'sup5_s10_5'
)
DUBLIN_REGISTRATION_FILE = Path(__file__).resolve().parent / "dublin_registration.txt"
# These Dublin methods use raw TXT geometry and the same fixed registration
# as evaluate_dublin.py. Other methods can use their absolute-coordinate OBJ.
METHOD_REGISTRATION_FILES = {
    method: DUBLIN_REGISTRATION_FILE
    for method in (
        'sup0_s10_5',
        'sup1_s10_5',
        'sup2_s10_5',
        'sup3_s10_5',
        'sup4_s10_5',
        'sup5_s10_5',
        'sup5_s10_3',
        'sup5_s10_0',
        "ELSRPP_Ours_stage10_debug",
    )
}
DISTANCE_THRESHOLD_M = 0.3
ANGLE_THRESHOLD_DEG = 10.0
SAMPLE_STEP_M = 0.05
EXPORT_OBJ = True
RECOVERED_LINE_COVERAGE_THRESHOLD = 0.50
OUTPUT_DIR = Path(__file__).resolve().parent / "ridge_results/dublin"
OUTPUT_CSV = OUTPUT_DIR / "ridge_summary_dublin.csv"
BY_BUILDING_CSV = OUTPUT_DIR / "ridge_by_building_dublin.csv"

# Limits temporary arrays during exact point-to-segment distance computation.
SEGMENT_CHUNK_SIZE = 1024
# Squared-distance tolerance used only to identify genuinely tied nearest lines.
NEAREST_TIE_ATOL_M2 = 1e-12


def read_gt_ridges(path, building_id):
    required = {"id", "name", "x1", "y1", "z1", "x2", "y2", "z2"}
    ridges = []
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
            ridges.append(
                {"building_id": building_id, "id": row["id"],
                 "name": row["name"], "start": start, "end": end,
                 "length": length}
            )
    if not ridges:
        raise ValueError(f"GT CSV 中没有 ridge: {path}")
    return ridges


def read_all_buildings(directory, pattern):
    paths = list(directory.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"没有找到 GT CSV: {directory / pattern}")

    def sort_key(path):
        suffix = path.stem.rsplit("_", 1)[-1]
        return (0, int(suffix)) if suffix.isdigit() else (1, path.name)

    buildings = []
    seen_ids = set()
    for path in sorted(paths, key=sort_key):
        building_id = path.stem.removeprefix("building_ridge_")
        if building_id in seen_ids:
            raise ValueError(f"重复的 building_id: {building_id}")
        seen_ids.add(building_id)
        buildings.append(
            {"building_id": building_id, "path": path,
             "ridges": read_gt_ridges(path, building_id)}
        )
    return buildings


def gt_bounds(ridges, padding):
    points = np.vstack(
        [point for ridge in ridges for point in (ridge["start"], ridge["end"])]
    )
    return points.min(axis=0) - padding, points.max(axis=0) + padding


def read_candidate_obj_segments(path, building_bounds):
    """Read OBJ lines, retaining every segment whose AABB meets the GT AABB.

    Pass None for building_bounds to read all segments for export.
    The filter is exact for the requested threshold: a segment within the
    threshold of any GT point must overlap at least one padded building box.
    """
    vertices = array("d")
    starts, ends = [], []
    total_segments = 0

    def vertex(index, line_number):
        vertex_count = len(vertices) // 3
        resolved = index - 1 if index > 0 else vertex_count + index
        if resolved < 0 or resolved >= vertex_count:
            raise ValueError(
                f"{path} 第 {line_number} 行引用无效顶点索引 {index}"
            )
        offset = 3 * resolved
        return np.array(vertices[offset:offset + 3], dtype=float)

    with path.open("r", encoding="utf-8", errors="strict") as infile:
        for line_number, raw_line in enumerate(infile, start=1):
            parts = raw_line.split()
            if not parts or parts[0].startswith("#"):
                continue
            if parts[0] == "v":
                if len(parts) < 4:
                    raise ValueError(f"{path} 第 {line_number} 行顶点格式无效")
                try:
                    coords = tuple(float(value) for value in parts[1:4])
                except ValueError as exc:
                    raise ValueError(f"{path} 第 {line_number} 行顶点坐标无效") from exc
                if not all(math.isfinite(value) for value in coords):
                    raise ValueError(f"{path} 第 {line_number} 行包含非有限坐标")
                vertices.extend(coords)
            elif parts[0] == "l":
                if len(parts) < 3:
                    raise ValueError(f"{path} 第 {line_number} 行线段格式无效")
                try:
                    indices = [int(token.split("/", 1)[0]) for token in parts[1:]]
                except ValueError as exc:
                    raise ValueError(f"{path} 第 {line_number} 行顶点索引无效") from exc
                for first, second in zip(indices, indices[1:]):
                    start = vertex(first, line_number)
                    end = vertex(second, line_number)
                    total_segments += 1
                    if np.array_equal(start, end):
                        raise ValueError(f"{path} 第 {line_number} 行是零长度线段")
                    if building_bounds is not None:
                        segment_max = np.maximum(start, end)
                        segment_min = np.minimum(start, end)
                        if not any(
                            np.all(segment_max >= bounds_min)
                            and np.all(segment_min <= bounds_max)
                            for bounds_min, bounds_max in building_bounds
                        ):
                            continue
                    starts.append(start)
                    ends.append(end)

    if total_segments == 0:
        raise ValueError(f"OBJ 中没有线段: {path}")
    if starts:
        return np.vstack(starts), np.vstack(ends), total_segments
    return np.empty((0, 3)), np.empty((0, 3)), total_segments


def read_registered_txt_candidates(folder, center_path, registration_path, building_bounds):
    """Apply the complete common similarity transform before the GT AABB filter."""
    from evaluate.evaluate_dublin import (
        load_your_lines, read_optimized_registration, transform_lines,
    )
    registration = read_optimized_registration(registration_path)
    lines = load_your_lines(str(folder), center_path, registration['initial_translation'])
    lines = transform_lines(lines, registration['translation_delta'], registration['scale'],
                            registration['pivot'], registration['rotation_deg'])
    geometry = np.asarray([line['geometry'] for line in lines], dtype=float)
    if building_bounds is None:
        return geometry[:, 0], geometry[:, 1], len(geometry)
    mask = candidate_mask(geometry[:, 0], geometry[:, 1], building_bounds)
    return geometry[mask, 0], geometry[mask, 1], len(geometry)


def candidate_mask(starts, ends, building_bounds):
    minimum, maximum = np.minimum(starts, ends), np.maximum(starts, ends)
    mask = np.zeros(len(starts), dtype=bool)
    for low, high in building_bounds:
        mask |= np.all(maximum >= low, axis=1) & np.all(minimum <= high, axis=1)
    return mask


def segments_in_bounds(starts, ends, bounds_min, bounds_max):
    if len(starts) == 0:
        return starts, ends
    mask = np.all(np.maximum(starts, ends) >= bounds_min, axis=1) & np.all(
        np.minimum(starts, ends) <= bounds_max, axis=1
    )
    return starts[mask], ends[mask]


def sample_ridge_midpoints(ridge, step):
    count = max(1, math.ceil(ridge["length"] / step))
    fractions = (np.arange(count, dtype=float) + 0.5) / count
    points = ridge["start"] + fractions[:, None] * (
        ridge["end"] - ridge["start"]
    )
    return points, ridge["length"] / count


def recovered_line_and_gt_masks(geometry, gt_geometry):
    gt_starts, gt_ends = gt_geometry[:, 0], gt_geometry[:, 1]
    gt_vectors = gt_ends - gt_starts
    gt_directions = gt_vectors / np.linalg.norm(gt_vectors, axis=1)[:, None]
    gt_min = np.minimum(gt_starts, gt_ends) - DISTANCE_THRESHOLD_M
    gt_max = np.maximum(gt_starts, gt_ends) + DISTANCE_THRESHOLD_M
    longest_line_indices = np.full(len(gt_geometry), -1, dtype=int)
    longest_lengths = np.zeros(len(gt_geometry))

    for index, (start, end) in enumerate(geometry):
        vector = end - start
        length = float(np.linalg.norm(vector))
        if length == 0.0:
            continue
        direction = vector / length
        angles = np.degrees(np.arccos(np.clip(np.abs(gt_directions @ direction), 0, 1)))
        eligible = (
            (angles <= ANGLE_THRESHOLD_DEG)
            & np.all(gt_min <= np.maximum(start, end), axis=1)
            & np.all(gt_max >= np.minimum(start, end), axis=1)
        )
        if not eligible.any():
            continue
        points, _ = sample_ridge_midpoints(
            {"start": start, "end": end, "length": length}, SAMPLE_STEP_M
        )
        distances, _ = nearest_distances_and_angles(
            points, direction, gt_starts[eligible], gt_ends[eligible]
        )
        if np.mean(distances <= DISTANCE_THRESHOLD_M) < RECOVERED_LINE_COVERAGE_THRESHOLD:
            continue
        for gt_index in np.flatnonzero(eligible & (length > longest_lengths)):
            gt_distances, _ = nearest_distances_and_angles(
                points, direction,
                gt_starts[gt_index:gt_index + 1], gt_ends[gt_index:gt_index + 1],
            )
            if np.any(gt_distances <= DISTANCE_THRESHOLD_M):
                longest_line_indices[gt_index] = index
                longest_lengths[gt_index] = length

    matched_gt = longest_line_indices >= 0
    recovered = np.zeros(len(geometry), dtype=bool)
    recovered[longest_line_indices[matched_gt]] = True
    return recovered, matched_gt


def write_line_obj(path, geometry):
    with path.open("w", encoding="utf-8") as output:
        output.write("# Wavefront OBJ line segments\n")
        for index, (start, end) in enumerate(geometry):
            output.write("v {:.17g} {:.17g} {:.17g}\n".format(*start))
            output.write("v {:.17g} {:.17g} {:.17g}\n".format(*end))
            output.write(f"l {2 * index + 1} {2 * index + 2}\n")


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


def evaluate_method(ridges, starts, ends):
    coverages = []
    covered_lengths = []
    total_samples = 0
    covered_samples = 0
    for ridge in ridges:
        points, interval_length = sample_ridge_midpoints(ridge, SAMPLE_STEP_M)
        gt_direction = (ridge["end"] - ridge["start"]) / ridge["length"]
        distances, angles = nearest_distances_and_angles(
            points, gt_direction, starts, ends
        )
        covered = (distances <= DISTANCE_THRESHOLD_M) & (
            angles <= ANGLE_THRESHOLD_DEG
        )
        covered_length = float(covered.sum() * interval_length)
        covered_lengths.append(covered_length)
        coverages.append(covered_length / ridge["length"])
        total_samples += len(points)
        covered_samples += int(covered.sum())

    lengths = np.array([ridge["length"] for ridge in ridges])
    coverage_array = np.array(coverages)
    total_length = float(lengths.sum())
    covered_length = float(np.sum(covered_lengths))
    metrics = {
        "total_gt_length_m": total_length,
        "covered_gt_length_m": covered_length,
        "length_recall_percent": 100.0 * covered_length / total_length,
        "mean_ridge_coverage_percent": 100.0 * float(coverage_array.mean()),
        "median_ridge_coverage_percent": 100.0 * float(np.median(coverage_array)),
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
    print("\nRidge evaluation (percent)")
    print(
        f"{'Method':42s} {'Recall':>8s} {'Mean':>8s} {'Median':>8s} "
        f"{'RC50':>8s} {'RC80':>8s} {'RC95':>8s}"
    )
    for row in rows:
        print(
            f"{row['method']:42s} "
            f"{row['overall_length_recall_percent']:8.2f} "
            f"{row['mean_ridge_coverage_percent']:8.2f} "
            f"{row['median_ridge_coverage_percent']:8.2f} "
            f"{row['rc50_percent']:8.2f} {row['rc80_percent']:8.2f} "
            f"{row['rc95_percent']:8.2f}"
        )


def main():
    if DISTANCE_THRESHOLD_M <= 0 or SAMPLE_STEP_M <= 0:
        raise ValueError("距离阈值和采样步长必须大于 0")
    if not 0 <= ANGLE_THRESHOLD_DEG <= 90:
        raise ValueError("无向夹角阈值必须在 [0, 90] 度内")

    buildings = read_all_buildings(GT_DIR, GT_CSV_GLOB)
    all_ridges = [ridge for building in buildings for ridge in building["ridges"]]
    if EXPORT_OBJ:
        gt_geometry = np.array([(ridge["start"], ridge["end"]) for ridge in all_ridges])
    building_bounds = [
        gt_bounds(building["ridges"], DISTANCE_THRESHOLD_M)
        for building in buildings
    ]
    input_bounds = None if EXPORT_OBJ else building_bounds
    rows = []
    building_rows = []
    input_sources = {}
    for method in METHODS:
        obj_path = GEO_ALIGNED_DIR / method / "lines_absolute.obj"
        print(f"Evaluating {method} ...", flush=True)
        if method in METHOD_REGISTRATION_FILES:
            registration_path = METHOD_REGISTRATION_FILES[method]
            starts, ends, total_segments = read_registered_txt_candidates(
                GEO_ALIGNED_DIR / method, GEO_ALIGNED_DIR / "center_coords.txt",
                registration_path, input_bounds,
            )
            input_sources[method] = {
                "source": str(GEO_ALIGNED_DIR / method), "format": "Line3D++ TXT",
                "registration": str(registration_path),
            }
            print(f"  Common registration: {registration_path}", flush=True)
        else:
            starts, ends, total_segments = read_candidate_obj_segments(
                obj_path, input_bounds
            )
            input_sources[method] = {"source": str(obj_path), "format": "absolute-coordinate OBJ"}
        if EXPORT_OBJ:
            geometry = np.stack((starts, ends), axis=1)
            candidates = candidate_mask(starts, ends, building_bounds)
            starts, ends = starts[candidates], ends[candidates]
        method_building_metrics = []
        all_coverages = []
        for building, (bounds_min, bounds_max) in zip(buildings, building_bounds):
            building_starts, building_ends = segments_in_bounds(
                starts, ends, bounds_min, bounds_max
            )
            metrics, coverages = evaluate_method(
                building["ridges"], building_starts, building_ends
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
                    "gt_ridge_count": len(building["ridges"]),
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
                "gt_ridge_count": len(all_ridges),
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
                "mean_ridge_coverage_percent": 100.0 * float(
                    coverage_array.mean()
                ),
                "median_ridge_coverage_percent": 100.0 * float(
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

        if EXPORT_OBJ:
            recovered = np.zeros(total_segments, dtype=bool)
            recovered_candidates, matched_gt = recovered_line_and_gt_masks(
                geometry[candidates], gt_geometry
            )
            recovered[candidates] = recovered_candidates
            obj_dir = OUTPUT_DIR / method
            obj_dir.mkdir(parents=True, exist_ok=True)
            write_line_obj(obj_dir / "recovered_lines.obj", geometry[recovered])
            write_line_obj(obj_dir / "missing_gt.obj", gt_geometry[~matched_gt])
            write_line_obj(obj_dir / "other_lines.obj", geometry[~recovered])
            print(f"  Saved OBJ files: {obj_dir}", flush=True)

    write_csv(OUTPUT_CSV, rows)
    write_csv(BY_BUILDING_CSV, building_rows)
    OUTPUT_CSV.with_suffix(".inputs.json").write_text(
        json.dumps(input_sources, indent=2) + "\n", encoding="utf-8"
    )
    print_summary(rows)
    print(f"\nSaved: {OUTPUT_CSV}")
    print(f"Saved: {BY_BUILDING_CSV}")


if __name__ == "__main__":
    main()
