import csv
import json
from pathlib import Path
import numpy as np
import os
import open3d as o3d
import sys
from tqdm import tqdm
from shapely.geometry import LineString, MultiPoint

# Direct execution adds evaluate/ to sys.path; local datasets lives one level up.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from datasets.line3dpp_loader import parse_lines3dpp


DEFAULT_WORKSPACE = Path('/home/rylynn/Pictures/LinesDetection_Workspace/datasets/nanjing_dji_no2/geo_aligned')
DEFAULT_OUTPUT = Path(__file__).parent / 'results' / 'nanjing'
DEFAULT_FOOTPRINT_BUFFER_M = -20.0
PRED_LINE_NAMES = (
    'Line3D++_md',
    'ELSRPP_md_without_noisefilter',
    'sup0_s10_5',
    'sup1_s10_5',
    'sup2_s10_5',
    'sup3_s10_5',
    'sup4_s10_5',
    'sup5_s10_0',
    'sup5_s10_3',
    'sup5_s10_5',
)


class LineEvaluator:
    def __init__(self, gt_mesh_path):
        """
        初始化评估器，加载真值 Mesh 并构建 RaycastingScene
        """
        print(f"Loading GT mesh from {gt_mesh_path}...")
        self.mesh = o3d.t.io.read_triangle_mesh(gt_mesh_path)

        # 提取 Mesh 顶点。AABB 仅保留作诊断信息；真正的二维有效测区由
        # Mesh 顶点在 XY 平面的 Convex Hull 决定。
        positions = self.mesh.vertex.positions.cpu().numpy()
        self.mesh_min_bound = positions.min(axis=0)
        self.mesh_max_bound = positions.max(axis=0)
        print(f"Mesh BBox Min: {self.mesh_min_bound}")
        print(f"Mesh BBox Max: {self.mesh_max_bound}")

        mesh_xy = positions[:, :2]
        self.mesh_footprint = MultiPoint(mesh_xy).convex_hull
        if self.mesh_footprint.geom_type != 'Polygon':
            raise ValueError(
                f"Mesh XY convex hull is {self.mesh_footprint.geom_type}, "
                "expected a Polygon. Please check the mesh geometry."
            )
        print(
            f"Mesh XY Convex Hull: area={self.mesh_footprint.area:.3f} m^2, "
            f"perimeter={self.mesh_footprint.length:.3f} m"
        )

        print("Building Raycasting Scene for exact surface distance queries...")
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(self.mesh)
        print("Raycasting Scene built.")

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


    def filter_lines_by_mesh_footprint(self, lines, buffer_m=DEFAULT_FOOTPRINT_BUFFER_M):
        """
        Filter reconstructed 3-D line segments using the buffered XY convex
        hull of the reference mesh.

        No line clipping is performed. A line is kept only when its entire XY
        projection lies inside or on the boundary of the buffered footprint.
        If any part of the line extends outside the valid footprint, the whole
        3-D line segment is discarded and its original geometry is unchanged.

        Because the footprint is a convex polygon, checking that the complete
        projected LineString is covered by the polygon is a strict and robust
        whole-line containment test.
        """
        footprint = self.mesh_footprint.buffer(buffer_m, join_style=2)
        if footprint.is_empty:
            raise ValueError(f'Mesh XY convex hull is empty after a {buffer_m:+g} m buffer')
        filtered_lines = []
        removed = 0

        for line_data in lines:
            p_start = np.asarray(line_data['geometry'][0], dtype=float)
            p_end = np.asarray(line_data['geometry'][1], dtype=float)

            line_xy = LineString([
                (float(p_start[0]), float(p_start[1])),
                (float(p_end[0]), float(p_end[1])),
            ])

            # covers() includes points/segments lying exactly on the boundary.
            # Crucially, no intersection geometry is used to shorten the line:
            # partially out-of-bounds lines are discarded as a whole.
            if footprint.covers(line_xy):
                filtered_lines.append(line_data)
            else:
                removed += 1

        print(
            f"Convex-hull Whole-Line Filter ({buffer_m:+.2f} m): "
            f"{len(lines)} -> {len(filtered_lines)} lines "
            f"(Removed {removed} partially/completely out-of-bounds lines)"
        )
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


    def compute_metrics(
        self,
        lines,
        thresholds_m=[0.1, 0.3, 0.6, 0.9],
        sample_step=0.01,
        long_line_th=10.0,
        footprint_buffer_m=DEFAULT_FOOTPRINT_BUFFER_M,
        valid_dist_th=None,
    ):
        """
        计算主要指标
        注意：统一使用 thresholds_m (单位：米)
        long_line_th: 长线定义阈值（单位：米），默认 >10m
        footprint_buffer_m: Mesh XY 凸包的有符号缓冲距离，默认向内收 20m。
            仅保留 XY 投影完全位于该 footprint 内的完整线段，不对线段做裁剪。
        valid_dist_th: 可选的旧式距离过滤阈值。默认 None（关闭）。不建议在
            正式定量评价中开启，因为它会删除测区内但重建错误的线段。
        """
        self.per_line_endpoint_distances = np.empty((0, 2))
        self.evaluated_lines = []
        self.endpoint_distance_stats = {
            'median_min_endpoint_dist_m': float('nan')}

        # 1. 使用 Mesh XY Convex Hull + buffer 确定有效测区。
        # 仅保留完整位于 footprint 内的线段；部分越界也整条剔除，不做裁剪。
        # AABB 不再作为最终边界判据。
        lines = self.filter_lines_by_mesh_footprint(
            lines, buffer_m=footprint_buffer_m
        )

        if len(lines) == 0:
            print("Warning: No lines left after filtering!")
            self.fragmentation_stats = self.compute_fragmentation_stats([], [])
            self.surface_distance_stats = {}
            return {}, (0, 0, 0, 0, 0, 0), (0.0,) * 17

        list_ratios = {th: [] for th in thresholds_m}
        list_lengths = []

        # ---> 新增：用于存储每条长线的平均距离 <---
        long_line_dists = []
        endpoint_dists = []
        per_line_endpoint_distances = []
        long_line_endpoint_dists = []
        # Per-line surface-distance statistics. These are more robust than
        # endpoint-only errors because 2D line endpoints may be truncated.
        line_mean_dists = []
        line_median_dists = []
        line_p90_dists = []
        valid_lines = []

        # --- 1. 遍历每一条线进行距离计算 ---
        print("Evaluating lines against mesh surface...")
        for line_data in tqdm(lines):
            p_start = line_data['geometry'][0]
            p_end = line_data['geometry'][1]

            # 步骤 A: 采样
            samples, length = self.sample_points_on_line(p_start, p_end, sample_step)

            # 步骤 B: 查询 RaycastingScene 计算到 Mesh 表面的最短距离
            # 注意：Open3D 张量模块通常需要 Float32 类型数据
            # Query samples and endpoints together through the shared scene.
            query_points = o3d.core.Tensor(
                np.concatenate([samples, np.asarray([p_start, p_end])]),
                dtype=o3d.core.Dtype.Float32
            )
            query_dists = self.scene.compute_distance(query_points).numpy()
            dists = query_dists[:-2]
            endpoint_query_dists = query_dists[-2:]

            # 可选的旧式 surface-distance validity filter。Convex-hull
            # whole-line filtering 已经负责空间范围过滤，因此正式评价默认关闭此项。
            if valid_dist_th is not None and np.min(dists) > valid_dist_th:
                continue

            valid_lines.append(line_data)
            list_lengths.append(length)

            line_mean_dists.append(float(np.mean(dists)))
            line_median_dists.append(float(np.median(dists)))
            line_p90_dists.append(float(np.percentile(dists, 90)))
            endpoint_distance = np.mean(endpoint_query_dists)
            endpoint_dists.append(endpoint_distance)
            per_line_endpoint_distances.append(endpoint_query_dists.copy())

            # ---> 新增：如果线段长度大于阈值（10m），则计算该线段上所有采样点距离的平均值并记录 <---
            if length > long_line_th:
                long_line_dists.append(np.mean(dists))
                long_line_endpoint_dists.append(endpoint_distance)

            # 步骤 C: 针对不同阈值计算 Inlier Ratio
            for th in thresholds_m:
                # 统计距离小于阈值的采样点比例
                inlier_ratio = np.sum(dists <= th) / len(dists)
                list_ratios[th].append(inlier_ratio)

        lines = valid_lines
        self.evaluated_lines = lines
        self.per_line_endpoint_distances = np.asarray(
            per_line_endpoint_distances).reshape(-1, 2)
        if lines:
            self.endpoint_distance_stats = {
                'median_min_endpoint_dist_m': float(np.median(
                    self.per_line_endpoint_distances.min(axis=1)))}
        list_lengths = np.array(list_lengths)
        self.fragmentation_stats = self.compute_fragmentation_stats(list_lengths, lines)

        if len(lines) == 0:
            if valid_dist_th is None:
                print("Warning: No lines left after convex-hull whole-line filtering!")
            else:
                print(f"Warning: No lines left within {valid_dist_th}m of the Mesh!")
            self.surface_distance_stats = {}
            return {}, (0, 0, 0, 0, 0, 0), (0.0,) * 17

        if valid_dist_th is not None:
            print(
                f"Optional Distance Filter: {len(lines)} lines kept within "
                f"{valid_dist_th}m of Mesh."
            )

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
        median_endpoint_dist = np.median(endpoint_dists)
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


def read_vector(path):
    """Read one whitespace-separated 3-vector from the first line."""
    with open(path, 'r', encoding='utf-8') as vector_file:
        values = np.asarray(
            list(map(float, vector_file.readline().strip().split())), dtype=float
        )
    if values.shape != (3,):
        raise ValueError(f"Expected three values in {path}, got {values}")
    return values


def load_your_lines(folder_path):
    """Load predicted segments in the shared fused mesh coordinate frame."""
    raw_lines3d, lines3d_to_lines2d, _ = parse_lines3dpp(folder_path)

    formatted_lines = []
    num_lines = raw_lines3d.shape[0]

    print(f"Adapting {num_lines} lines for evaluation...")

    for i in range(num_lines):
        geometry = np.asarray(raw_lines3d[i], dtype=float).reshape(2, 3)

        supports_list = lines3d_to_lines2d.get(i, [])
        unique_cams = set([item[0] for item in supports_list])

        formatted_lines.append({
            'geometry': geometry,
            'n_img_supports': len(unique_cams),
            'n_line_supports': len(supports_list)
        })

    return formatted_lines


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


def evaluate(workspace, names, mesh, output, sample_step,
             footprint_buffer_m=DEFAULT_FOOTPRINT_BUFFER_M, valid_dist_th=None):
    """Evaluate Nanjing lines inside the buffered mesh XY convex hull."""
    workspace, output = Path(workspace), Path(output)
    names = list(names)
    if not names or len(set(names)) != len(names):
        raise ValueError('Expected a nonempty list of unique method names')
    mesh = workspace / mesh
    center_offset = read_vector(workspace / 'center_coords.txt')
    evaluator = LineEvaluator(str(mesh))
    output.mkdir(parents=True, exist_ok=True)
    thresholds = [.06, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.]
    rows, samples, line_lengths = [], [], {}
    for name in names:
        lines = load_your_lines(str(workspace / name))
        # Preserve IDs from the input reconstruction through all filters.
        original_ids = {id(line): index for index, line in enumerate(lines)}
        metrics, supports, long_stats = evaluator.compute_metrics(
            lines, thresholds_m=thresholds, sample_step=sample_step,
            long_line_th=10., footprint_buffer_m=footprint_buffer_m,
            valid_dist_th=valid_dist_th)
        if not evaluator.evaluated_lines:
            raise ValueError(f'No lines left after Nanjing evaluation filters: {name}')
        selected = evaluator.evaluated_lines
        ids = np.asarray([original_ids[id(line)] for line in selected], dtype=np.int64)
        geometry = np.asarray([line['geometry'] for line in selected])
        distances = evaluator.per_line_endpoint_distances.copy()
        np.savez(output / f'{name}_endpoint_errors.npz', line_ids=ids,
                 geometry_mesh=geometry, geometry_absolute=geometry + center_offset,
                 endpoint_distances_m=distances)
        row = {'label': name, 'n_loaded': len(lines),
               'footprint_buffer_m': footprint_buffer_m,
               'mesh': str(mesh),
               **flatten_results(metrics, supports, evaluator.fragmentation_stats,
                                 long_stats, evaluator.surface_distance_stats,
                                 evaluator.endpoint_distance_stats)}
        rows.append(row)
        samples.append((name, distances))
        line_lengths[name] = np.linalg.norm(geometry[:, 1] - geometry[:, 0], axis=1)
        print(f'\n=== {name}: {len(ids)} / {len(lines)} lines ===')
        for key, value in row.items():
            print(f'{key}: {value}')
        (output / f'{name}_metrics.json').write_text(json.dumps(
            row, indent=2, default=lambda value: value.tolist()) + '\n', encoding='utf-8')
    with open(output / 'metrics.csv', 'w', newline='', encoding='utf-8') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        'mesh': str(mesh),
        'footprint_buffer_m': footprint_buffer_m, 'valid_dist_th': valid_dist_th,
        'roi_rule': 'Complete XY projection covered by buffered mesh convex hull; boundaries included; no segment clipping',
        'sample_step_m': sample_step, 'long_line_threshold_m': 10.,
        'thresholds_m': thresholds, 'methods': names,
        'coordinate_frame': 'fused_mesh_local',
        'center_offset_applied': False,
        'absolute_export_center_offset': center_offset.tolist(),
    }
    (output / 'evaluation.json').write_text(
        json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    if __package__:
        from . import plot_dublin_error_boxplots as plots
    else:
        import plot_dublin_error_boxplots as plots
    region_label = f'Nanjing mesh XY convex hull ({footprint_buffer_m:+g} m buffer)'
    labels = dict(city='Nanjing', frame='shared fused mesh frame')
    plots.plot_error_boxplots(samples, output, region_label=region_label, **labels)
    plots.plot_error_distribution(samples, output, region_label=region_label)
    plots.plot_error_distribution(samples, output, region_label=region_label, line_lengths=line_lengths)
    plots.plot_threshold_curves(rows, output, region_label=region_label, **labels)
    print(f'CSV, per-line endpoints and plots saved to {output}')


def main():
    evaluate(
        workspace=DEFAULT_WORKSPACE,
        names=PRED_LINE_NAMES,
        mesh='fused_geo.obj',
        output=DEFAULT_OUTPUT,
        sample_step=.01,
    )


if __name__ == '__main__':
    main()
