"""Dublin evaluation with one fixed ELSRPP registration and a 50 m XY inset."""
from array import array
import csv
import json
from pathlib import Path
import os

import numpy as np
import open3d as o3d
from tqdm import tqdm

if __package__:
    from .registration import read_vector, read_optimized_registration, transform_lines
else:
    from registration import read_vector, read_optimized_registration, transform_lines

DEFAULT_WORKSPACE = Path('/home/rylynn/Pictures/LinesDetection_Workspace/datasets/Dublin_with_down/train_T_315000_233500_finaltry/geo_aligned')
DEFAULT_REGISTRATION = Path(__file__).with_name('dublin_registration.txt')
DEFAULT_OUTPUT = Path(__file__).parent / 'results' / 'dublin'
PRED_LINE_NAMES = (
    'sup0_s10_5',
    'sup1_s10_5',
    'sup2_s10_5',
    'sup3_s10_5',
    'sup4_s10_5',
    'sup5_s10_5',
    'sup5_s10_3',
    'sup5_s10_0',
)
DISTANCE_BATCH_POINTS = 250000

class LineEvaluator:
    def __init__(self, gt_mesh_path):
        """
        初始化评估器，加载真值 Mesh 并构建 RaycastingScene
        """
        print(f"Loading GT mesh from {gt_mesh_path}...")
        # OBJ import through Assimp can quantize absolute coordinates BEFORE
        # exposing float64 vertices. Parse the numeric text directly instead.
        vertices, triangles = array('d'), array('i')
        with open(gt_mesh_path, encoding='utf-8') as mesh_file:
            for row in mesh_file:
                fields = row.split()
                if not fields:
                    continue
                if fields[0] == 'v':
                    vertices.extend(float(value) for value in fields[1:4])
                elif fields[0] == 'f':
                    count = len(vertices) // 3
                    face = []
                    for token in fields[1:]:
                        if token.startswith('#'):
                            break
                        index = int(token.split('/')[0])
                        if index == 0:
                            raise ValueError("OBJ vertex indices cannot be zero")
                        face.append(index - 1 if index > 0 else count + index)
                    if len(face) != 3:
                        raise ValueError("Expected triangulated OBJ mesh")
                    triangles.extend(face)
        positions = np.frombuffer(vertices, dtype=np.float64).reshape(-1, 3)
        indices = np.frombuffer(triangles, dtype=np.int32).reshape(-1, 3)
        if not len(positions) or not len(indices):
            raise ValueError(f"Empty triangle mesh: {gt_mesh_path}")
        if indices.min() < 0 or indices.max() >= len(positions):
            raise ValueError("OBJ face references missing vertex")
        self.mesh_min_bound = positions.min(axis=0).copy()
        self.mesh_max_bound = positions.max(axis=0).copy()
        self.query_origin = (self.mesh_min_bound + self.mesh_max_bound) / 2
        positions -= self.query_origin
        print(f"Mesh BBox Min: {self.mesh_min_bound}")
        print(f"Mesh BBox Max: {self.mesh_max_bound}")
        print(f"Float64-to-local query origin: {self.query_origin}")
        print("Building Raycasting Scene for exact surface distance queries...", flush=True)
        self.mesh = o3d.t.geometry.TriangleMesh(
            o3d.core.Tensor(positions.astype(np.float32)),
            o3d.core.Tensor(indices.copy()))
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(self.mesh)
        print("Raycasting Scene built.")

    def distances(self, points):
        """Accept absolute float64 coordinates; cast only after recentering."""
        points = np.asarray(points, dtype=np.float64)
        local = (points - self.query_origin).reshape(-1, 3).astype(np.float32)
        return self.scene.compute_distance(o3d.core.Tensor(local)).numpy().reshape(
            points.shape[:-1])

    def filter_lines_out_of_bounds(self, lines, margin=1.0):
        """
        ---> 新增：通过 AABB 过滤完全在 Mesh 范围外的线段 <---
        """
        filtered_lines = []
        # 将 Mesh 的包围盒向外扩张一个容差值（margin）
        # 确保不会误删刚好在边缘、但还在阈值计算范围内的线段
        min_b = self.mesh_min_bound - margin
        max_b = self.mesh_max_bound + margin

        for line_data in lines:
            p_start = line_data['geometry'][0]
            p_end = line_data['geometry'][1]

            # 计算单条线段的包围盒
            line_min = np.minimum(p_start, p_end)
            line_max = np.maximum(p_start, p_end)

            # AABB 碰撞检测：判断线段的包围盒是否与 Mesh 的包围盒相交
            # 如果在所有维度上 (线段最小值 <= 边界最大值) 且 (线段最大值 >= 边界最小值)，则视为相交
            if np.all(line_min <= max_b) and np.all(line_max >= min_b):
                filtered_lines.append(line_data)

        print(f"BBox Filter: {len(lines)} -> {len(filtered_lines)} (Removed {len(lines) - len(filtered_lines)} out-of-bounds lines)")
        return filtered_lines


    def sample_points_on_line(self, line_start, line_end, sample_step=0.01):
        """
        在线段上均匀采样点
        line_start, line_end: (3,) numpy array
        sample_step: 采样步长（单位：米），建议 0.01 (1cm) 或 0.001 (1mm)
        """
        vec = line_end - line_start
        length = np.linalg.norm(vec)

        if length < 1e-6:
            return np.array([line_start]), length

        # 计算采样点数量
        n_samples = int(np.ceil(length / sample_step)) + 1

        # 生成 t 值 [0, 1]
        t = np.linspace(0, 1, n_samples)

        # 插值生成点: P = A + t * (B - A)
        sampled_points = line_start[None, :] + t[:, None] * vec[None, :]
        return sampled_points, length

    @staticmethod
    def trimmed_mean(values, trim_fraction=0.05):
        """Compute a two-sided trimmed mean without requiring SciPy."""
        values = np.sort(np.asarray(values, dtype=float))
        trim_count = int(np.floor(len(values) * trim_fraction))
        if trim_count == 0 or 2 * trim_count >= len(values):
            return np.mean(values)
        return np.mean(values[trim_count:-trim_count])

    @staticmethod
    def compute_fragmentation_stats(lengths, lines):
        """Summarize filtered line lengths and their support relationship."""
        lengths = np.asarray(lengths, dtype=float)
        num_lines = len(lengths)
        total_length = np.sum(lengths)
        image_supports = np.asarray(
            [line.get('n_img_supports', 0) for line in lines], dtype=float
        )
        line_supports = np.asarray(
            [line.get('n_line_supports', 0) for line in lines], dtype=float
        )

        def length_summary(mask):
            selected = lengths[mask]
            if len(selected) == 0:
                return {
                    'count': 0,
                    'average': 0.0,
                    'median': 0.0,
                    'total': 0.0,
                }
            return {
                'count': len(selected),
                'average': np.mean(selected),
                'median': np.median(selected),
                'total': np.sum(selected),
            }

        return {
            'num_lines': num_lines,
            'total_length': total_length,
            'average_length': np.mean(lengths) if num_lines else 0.0,
            'median_length': np.median(lengths) if num_lines else 0.0,
            'percentiles': (
                np.percentile(lengths, [25, 75, 90, 95])
                if num_lines else np.zeros(4)
            ),
            'long_line_counts': {
                threshold: int(np.sum(lengths > threshold))
                for threshold in (5, 10, 20)
            },
            'fragmentation_density': (
                num_lines / total_length if total_length > 0 else 0.0
            ),
            'lines_per_100m': (
                num_lines / total_length * 100 if total_length > 0 else 0.0
            ),
            'short_lines': {
                threshold: {
                    'count': int(np.sum(lengths < threshold)),
                    'ratio': (
                        100 * np.sum(lengths < threshold) / num_lines
                        if num_lines else 0.0
                    ),
                }
                for threshold in (1, 2, 5)
            },
            'length_weighted_img_support': (
                np.sum(lengths * image_supports) / total_length
                if total_length > 0 else 0.0
            ),
            'length_weighted_line_support': (
                np.sum(lengths * line_supports) / total_length
                if total_length > 0 else 0.0
            ),
            'support_groups': {
                '2-4': length_summary((image_supports >= 2) & (image_supports <= 4)),
                '5-9': length_summary((image_supports >= 5) & (image_supports <= 9)),
                '>=10': length_summary(image_supports >= 10),
            },
        }


    def compute_metrics(self, lines, thresholds_m=[0.1, 0.3, 0.6, 0.9], sample_step=0.01, long_line_th=10.0):
        """
        计算主要指标
        注意：统一使用 thresholds_m (单位：米)
        long_line_th: 长线定义阈值（单位：米），默认 >10m
        """
        # 1. 过滤不在 Mesh 范围内的线段
        # 容差 margin 设为最大距离阈值
        max_th = max(thresholds_m)
        lines = self.filter_lines_out_of_bounds(lines, margin=max_th)

        if len(lines) == 0:
            print("Warning: No lines left after filtering!")
            self.fragmentation_stats = self.compute_fragmentation_stats([], [])
            self.per_line_endpoint_distances = np.empty((0, 2))
            self.surface_distance_stats = {}
            self.endpoint_distance_stats = {
                'median_min_endpoint_dist_m': float('nan')}
            return {}, (0, 0, 0, 0, 0, 0), (0.0,) * 17

        list_ratios = {th: [] for th in thresholds_m}
        list_lengths = []

        # ---> 新增：用于存储每条长线的平均距离 <---
        long_line_dists = []
        endpoint_dists = []
        per_line_endpoint_distances = []
        min_endpoint_dists = []
        long_line_endpoint_dists = []
        # Per-line surface-distance statistics. These are more robust than
        # endpoint-only errors because 2D line endpoints may be truncated.
        line_mean_dists = []
        line_median_dists = []
        line_p90_dists = []

        # --- 1. 遍历每一条线进行距离计算 ---
        print("Evaluating lines against mesh surface...")
        for line_data, length, dists, endpoint_query_dists in iter_line_distances(
                lines, self, sample_step):
            list_lengths.append(length)

            line_mean_dists.append(float(np.mean(dists)))
            line_median_dists.append(float(np.median(dists)))
            line_p90_dists.append(float(np.percentile(dists, 90)))
            endpoint_distance = np.mean(endpoint_query_dists)
            endpoint_dists.append(endpoint_distance)
            per_line_endpoint_distances.append(endpoint_query_dists.copy())
            min_endpoint_dists.append(float(np.min(endpoint_query_dists)))

            # ---> 新增：如果线段长度大于阈值（10m），则计算该线段上所有采样点距离的平均值并记录 <---
            if length > long_line_th:
                long_line_dists.append(np.mean(dists))
                long_line_endpoint_dists.append(endpoint_distance)

            # 步骤 C: 针对不同阈值计算 Inlier Ratio
            for th in thresholds_m:
                # 统计距离小于阈值的采样点比例
                inlier_ratio = np.sum(dists <= th) / len(dists)
                list_ratios[th].append(inlier_ratio)

        list_lengths = np.array(list_lengths)
        self.fragmentation_stats = self.compute_fragmentation_stats(list_lengths, lines)

        # --- 3. 汇总指标 ---
        results = {}
        for th in thresholds_m:
            ratios = np.array(list_ratios[th])
            length_recall = (list_lengths * ratios).sum()
            support_weighted_recall = (
                list_lengths * ratios * np.asarray([
                    l.get('n_img_supports', 0) for l in lines
                ])
            ).sum()
            # NOTE: (ratios > 0) is not a strict line precision; it only means
            # that at least one sampled point on a reconstructed line is within
            # tau of the mesh. Keep it for backward compatibility but expose it
            # with a more precise name.
            surface_hit_ratio = 100 * (ratios > 0).astype(float).sum() / len(lines)

            # Strict line precision: a reconstructed line is counted as valid
            # only if at least alpha of its sampled points are within tau.
            line_precision_50 = 100 * (ratios >= 0.50).sum() / len(lines)
            line_precision_80 = 100 * (ratios >= 0.80).sum() / len(lines)
            line_precision_95 = 100 * (ratios >= 0.95).sum() / len(lines)

            total_reconstructed_length = float(np.sum(list_lengths))
            mesh_consistent_length_ratio = (
                100.0 * length_recall / total_reconstructed_length
                if total_reconstructed_length > 0 else 0.0
            )

            results[th] = {
                # Backward-compatible names
                "R_tau_meters": length_recall,
                "P_tau_percent": surface_hit_ratio,
                "Complete_Line_Ratio_percent": line_precision_95,
                "Support_Weighted_Recall": support_weighted_recall,
                # Paper-facing names
                "Mesh_Consistent_Length_m": length_recall,
                "Mesh_Consistent_Length_Ratio_percent": mesh_consistent_length_ratio,
                "Surface_Hit_Ratio_percent": surface_hit_ratio,
                "Line_Precision_50_percent": line_precision_50,
                "Line_Precision_80_percent": line_precision_80,
                "Line_Precision_95_percent": line_precision_95,
            }

        # --- 4. 计算 Average Supports ---
        avg_img_supports = np.mean([l.get('n_img_supports', 0) for l in lines])
        avg_line_supports = np.mean([l.get('n_line_supports', 0) for l in lines])
        img_supports = np.asarray([l.get('n_img_supports', 0) for l in lines])
        line_supports = np.asarray([l.get('n_line_supports', 0) for l in lines])

        # ---> 新增：计算长线平均距离 <---
        num_long_lines = len(long_line_dists)
        avg_long_line_dist = np.mean(long_line_dists) if num_long_lines > 0 else 0.0
        avg_endpoint_dist = np.mean(endpoint_dists)
        self.per_line_endpoint_distances = np.asarray(per_line_endpoint_distances)
        median_endpoint_dist = np.median(endpoint_dists)
        self.endpoint_distance_stats = {
            'median_min_endpoint_dist_m': float(np.median(min_endpoint_dists))
        }
        max_endpoint_dist = np.max(endpoint_dists)
        endpoint_percentiles = np.percentile(endpoint_dists, [75, 90, 95, 99])
        trimmed_endpoint_dist = self.trimmed_mean(endpoint_dists)
        avg_long_endpoint_dist = (
            np.mean(long_line_endpoint_dists) if num_long_lines > 0 else 0.0
        )
        median_long_endpoint_dist = (
            np.median(long_line_endpoint_dists) if num_long_lines > 0 else 0.0
        )
        long_endpoint_percentiles = (
            np.percentile(long_line_endpoint_dists, [75, 90, 95, 99])
            if num_long_lines > 0 else np.zeros(4)
        )
        trimmed_long_endpoint_dist = (
            self.trimmed_mean(long_line_endpoint_dists)
            if num_long_lines > 0 else 0.0
        )

        # Robust whole-line surface-distance summary. First summarize each line,
        # then summarize across lines so that very long lines do not dominate.
        line_mean_dists = np.asarray(line_mean_dists, dtype=float)
        line_median_dists = np.asarray(line_median_dists, dtype=float)
        line_p90_dists = np.asarray(line_p90_dists, dtype=float)
        self.surface_distance_stats = {
            'mean_of_line_mean_dist': float(np.mean(line_mean_dists)),
            'median_of_line_mean_dist': float(np.median(line_mean_dists)),
            'p90_of_line_mean_dist': float(np.percentile(line_mean_dists, 90)),
            'mean_of_line_median_dist': float(np.mean(line_median_dists)),
            'median_of_line_median_dist': float(np.median(line_median_dists)),
            'p90_of_line_median_dist': float(np.percentile(line_median_dists, 90)),
            'median_of_line_p90_dist': float(np.median(line_p90_dists)),
            'p90_of_line_p90_dist': float(np.percentile(line_p90_dists, 90)),
        }

        # ---> 修改：增加长线统计返回项 <---
        return (
            results,
            (
                avg_img_supports,
                avg_line_supports,
                np.median(img_supports),
                np.median(line_supports),
                np.max(img_supports),
                np.max(line_supports),
            ),
            (
                avg_long_line_dist,
                num_long_lines,
                avg_long_endpoint_dist,
                median_long_endpoint_dist,
                avg_endpoint_dist,
                median_endpoint_dist,
                max_endpoint_dist,
                *endpoint_percentiles,
                trimmed_endpoint_dist,
                *long_endpoint_percentiles,
                trimmed_long_endpoint_dist,
            ),
        )


def load_your_lines(folder_path, lines_center_path, manual_trans_path):
    """Stream geometry and support counts; do not materialize 2-D observations."""
    paths = sorted(
        os.path.join(folder_path, name) for name in os.listdir(folder_path)
        if name.startswith('Line3D++') and name.endswith('.txt')
    )
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one Line3D++ txt in {folder_path}, got {paths}")
    translation = (read_vector(manual_trans_path)
                   if isinstance(manual_trans_path, (str, os.PathLike))
                   else np.asarray(manual_trans_path, dtype=float))
    if translation.shape != (3,) or not np.isfinite(translation).all():
        raise ValueError('Expected finite initial translation vector')
    offset = read_vector(lines_center_path) + translation
    lines = []
    with open(paths[0], encoding='utf-8') as source:
        for row_number, row in enumerate(source, 1):
            fields = row.split()
            if not fields:
                continue
            count = int(fields[0])
            support_start = 1 + count * 6
            supports = int(fields[support_start])
            if count < 1 or supports < 0 or len(fields) != support_start + 1 + supports * 6:
                raise ValueError(f"Invalid reconstruction row {row_number} in {paths[0]}")
            cameras = {int(fields[support_start + 1 + i * 6]) for i in range(supports)}
            geometry = np.asarray(fields[1:support_start], dtype=float).reshape(count, 2, 3)
            for segment in geometry:
                if not np.isfinite(segment).all():
                    raise ValueError(f"Non-finite geometry at row {row_number}")
                lines.append({'geometry': segment + offset,
                              'n_img_supports': len(cameras),
                              'n_line_supports': supports})
    print(f"Loaded {len(lines)} lines (geometry and support counts only)")
    return lines


def iter_line_distances(lines, evaluator, sample_step=0.01,
                        batch_points=DISTANCE_BATCH_POINTS):
    """Batch exact queries while preserving each line's samples and endpoints."""
    if sample_step <= 0 or batch_points < 3:
        raise ValueError("sample_step must be positive and batch_points >= 3")
    pending, blocks, size = [], [], 0

    def flush():
        distances = evaluator.distances(np.concatenate(blocks))
        start = 0
        for line, length, count in pending:
            values = distances[start:start + count]
            yield line, length, values[:-2], values[-2:]
            start += count

    for line in tqdm(lines, desc='Evaluating lines'):
        first, last = line['geometry']
        length = float(np.linalg.norm(last - first))
        count = 1 if length < 1e-6 else int(np.ceil(length / sample_step)) + 1
        if size and size + count + 2 > batch_points:
            yield from flush()
            pending, blocks, size = [], [], 0
        if count + 2 > batch_points:
            # Exceptionally long lines are generated/queried in bounded chunks.
            chunks = []
            for start in range(0, count, batch_points):
                indices = np.arange(start, min(start + batch_points, count))
                t = indices / max(count - 1, 1)
                points = first + t[:, None] * (last - first)
                chunks.append(evaluator.distances(points))
            endpoint_distances = evaluator.distances([first, last])
            yield line, length, np.concatenate(chunks), endpoint_distances
            continue
        t = np.linspace(0, 1, count)
        samples = first + t[:, None] * (last - first)
        blocks.append(np.concatenate([samples, [first, last]]))
        pending.append((line, length, count + 2))
        size += count + 2
    if pending:
        yield from flush()


def flatten_results(metrics, supports, fragmentation, long_line_stats, surface_distance_stats=None, endpoint_distance_stats=None):
    """Convert the evaluation output into a flat CSV row."""
    row = {
        'average_img_supports': supports[0],
        'average_line_supports': supports[1],
        'median_img_supports': supports[2],
        'median_line_supports': supports[3],
        'max_img_supports': supports[4],
        'max_line_supports': supports[5],
    }

    def add_nested(prefix, value):
        if isinstance(value, dict):
            for key, nested_value in value.items():
                add_nested(f'{prefix}_{key}', nested_value)
        else:
            row[prefix] = value

    for threshold, threshold_metrics in metrics.items():
        threshold_name = str(threshold).replace('.', '_')
        add_nested(f'threshold_{threshold_name}', threshold_metrics)
    add_nested('fragmentation', fragmentation)

    long_names = (
        'avg_long_line_dist', 'num_long_lines', 'avg_long_endpoint_dist',
        'median_long_endpoint_dist', 'avg_endpoint_dist',
        'median_endpoint_dist', 'max_endpoint_dist', 'endpoint_p75',
        'endpoint_p90', 'endpoint_p95', 'endpoint_p99',
        'trimmed_endpoint_dist', 'long_endpoint_p75', 'long_endpoint_p90',
        'long_endpoint_p95', 'long_endpoint_p99',
        'trimmed_long_endpoint_dist',
    )
    row.update(dict(zip(long_names, long_line_stats)))
    if surface_distance_stats:
        add_nested('surface_distance', surface_distance_stats)
    if endpoint_distance_stats:
        add_nested('endpoint_distance', endpoint_distance_stats)
    return row



def roi_line_mask(geometry, mesh_min, mesh_max, inset=50.0):
    """Both endpoints inside XY inset; preserve the original 1m AABB/Z rule."""
    geometry = np.asarray(geometry, dtype=float)
    low, high = np.asarray(mesh_min), np.asarray(mesh_max)
    if inset < 0 or np.any(low[:2] + inset >= high[:2] - inset):
        raise ValueError('Invalid or empty XY inset')
    in_bbox = (np.all(geometry.min(axis=1) <= high + 1, axis=1)
               & np.all(geometry.max(axis=1) >= low - 1, axis=1))
    in_xy = np.all((geometry[:, :, :2] >= low[:2] + inset)
                   & (geometry[:, :, :2] <= high[:2] - inset), axis=(1, 2))
    return in_bbox & in_xy


def evaluate(workspace, names, registration_path, mesh, output, sample_step):
    """Evaluate lines against the mesh, applying registration from the fixed transform."""
    mesh = workspace / mesh
    output.mkdir(parents=True, exist_ok=True)
    registration = read_optimized_registration(registration_path)
    registration_path = str(registration_path.resolve())
    center_path = workspace / 'center_coords.txt'
    initial_translation = registration['initial_translation']
    evaluator = LineEvaluator(str(mesh))
    samples, rows, line_lengths = [], [], {}
    for name in names:
        # Recover the initial manual translation from the persisted transform,
        # avoiding changes to manual_translation.txt silently affecting evaluation.
        lines = load_your_lines(str(workspace / name), center_path, initial_translation)
        n_loaded = len(lines)
        lines = transform_lines(lines, registration['translation_delta'], registration['scale'],
                                registration['pivot'], registration['rotation_deg'])
        geometry = np.asarray([line['geometry'] for line in lines])
        mask = roi_line_mask(geometry, evaluator.mesh_min_bound, evaluator.mesh_max_bound)
        ids = np.flatnonzero(mask)
        if not len(ids):
            raise ValueError(f'No lines in the 50m XY ROI: {name}')
        selected = [lines[i] for i in ids]
        metrics, supports, endpoint_stats = evaluator.compute_metrics(
            selected, thresholds_m=[.06, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.],
            sample_step=sample_step, long_line_th=10.)
        distances = evaluator.per_line_endpoint_distances.copy()
        assert len(distances) == len(ids)
        np.savez(output / f'{name}_endpoint_errors.npz', line_ids=ids,
                 geometry_absolute=geometry[ids], endpoint_distances_m=distances)
        row = {'label': name, 'n_loaded': n_loaded, 'roi_inset_xy_m': 50.,
               'registration': registration_path, 'mesh': str(mesh),
               **flatten_results(metrics, supports, evaluator.fragmentation_stats, endpoint_stats,
                                 evaluator.surface_distance_stats, evaluator.endpoint_distance_stats)}
        rows.append(row)
        samples.append((name, distances))
        line_lengths[name] = np.linalg.norm(geometry[ids, 1] - geometry[ids, 0], axis=1)
        print(f"\n=== {name}: XY inset 50m, {len(ids)} / {n_loaded} lines ===")
        for key, value in row.items():
            print(f'{key}: {value}')
        (output / f'{name}_metrics.json').write_text(json.dumps(
            row, indent=2, default=lambda value: value.tolist()) + '\n')
    with open(output / 'metrics.csv', 'w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if __package__:
        from . import plot_dublin_error_boxplots as plots
    else:
        import plot_dublin_error_boxplots as plots
    region_label = 'XY boundary inset 50 m'
    plots.plot_error_boxplots(samples, output, region_label=region_label)
    plots.plot_error_distribution(samples, output, region_label=region_label)
    plots.plot_error_distribution(samples, output, region_label=region_label, line_lengths=line_lengths)
    plots.plot_threshold_curves(rows, output, region_label=region_label)
    metadata = {'registration': registration_path, 'mesh': str(mesh),
                'roi_inset_xy_m': 50., 'roi_min_xy': (evaluator.mesh_min_bound[:2] + 50).tolist(),
                'roi_max_xy': (evaluator.mesh_max_bound[:2] - 50).tolist(),
                'roi_rule': 'Both endpoints inside XY inset; no Z inset; original 1m AABB overlap rule',
                'sample_step_m': sample_step, 'methods': names,
                'registration_refitted': False,
                'coordinate_frame': 'registered_absolute',
                'center_offset_applied': True}
    (output / 'evaluation.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'CSV, per-line endpoints and boxplots saved to {output}')


def main():
    evaluate(
        workspace=DEFAULT_WORKSPACE,
        names=PRED_LINE_NAMES,
        registration_path=DEFAULT_REGISTRATION,
        mesh='lidar_mesh_1101_level11_filtered.obj',
        output=DEFAULT_OUTPUT,
        sample_step=.01,
    )


if __name__ == '__main__':
    main()
