import csv
import numpy as np
import os
import open3d as o3d
import subprocess
import sys
from tqdm import tqdm
from shapely.geometry import LineString, MultiPoint, Point

# Direct execution adds evaluate/ to sys.path; local datasets lives one level up.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from datasets.line3dpp_loader import parse_lines3dpp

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


    def filter_lines_by_mesh_footprint(self, lines, buffer_m=1.0):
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
            f"Convex-hull Whole-Line Filter (+{buffer_m:.2f} m): "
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
        footprint_buffer_m=1.0,
        valid_dist_th=None,
    ):
        """
        计算主要指标
        注意：统一使用 thresholds_m (单位：米)
        long_line_th: 长线定义阈值（单位：米），默认 >10m
        footprint_buffer_m: Mesh XY 凸包向外扩张距离，默认 1.0m。仅保留
            XY 投影完全位于该 footprint 内的完整线段，不对线段做裁剪。
        valid_dist_th: 可选的旧式距离过滤阈值。默认 None（关闭）。不建议在
            正式定量评价中开启，因为它会删除测区内但重建错误的线段。
        """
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


def read_optimized_registration(path):
    """Read the registration format written by search_nanjing_manual.py."""
    with open(path, 'r', encoding='utf-8') as result_file:
        lines = [line.strip() for line in result_file if line.strip()]

    optimized_translation = np.asarray(
        list(map(float, lines[0].split())), dtype=float
    )
    fields = {}
    for index, line in enumerate(lines[1:], start=1):
        if line.startswith('#') and index + 1 < len(lines):
            fields[line[1:].strip()] = lines[index + 1]

    try:
        delta = np.asarray(
            list(map(float, fields['translation_delta_x y z'].split())),
            dtype=float,
        )
        scale = float(fields['scale'])
        rotation_deg = np.asarray(
            list(map(float, fields['rotation_xyz_degrees'].split())),
            dtype=float,
        )
        pivot = np.asarray(
            list(map(float, fields['scale_pivot_x y z'].split())), dtype=float
        )
    except (KeyError, ValueError) as error:
        raise ValueError(
            f"Invalid optimized registration file {path}: {error}"
        ) from error

    vectors = (optimized_translation, delta, rotation_deg, pivot)
    if any(vector.shape != (3,) for vector in vectors):
        raise ValueError(f"Expected 3-vectors in optimized registration file {path}")

    return {
        'initial_translation': optimized_translation - delta,
        'optimized_translation': optimized_translation,
        'translation_delta': delta,
        'scale': scale,
        'rotation_deg': rotation_deg,
        'pivot': pivot,
    }


def load_your_lines(folder_path, lines_center_path, translation):
    """
    加载预测的 3D 线段，并去中心化
    """
    raw_lines3d, lines3d_to_lines2d, _ = parse_lines3dpp(folder_path)

    # ---> 读取偏移量中心坐标 <---
    center_offset = read_vector(lines_center_path)
    translation = np.asarray(translation, dtype=float)
    if translation.shape != (3,):
        raise ValueError(f"Expected a 3-vector translation, got {translation}")
    offset = center_offset + translation
    
    formatted_lines = []
    num_lines = raw_lines3d.shape[0]
    
    print(f"Adapting {num_lines} lines for evaluation...")
    
    for i in range(num_lines):
        seg = raw_lines3d[i]
        geometry = np.array([
            [seg[0] + offset[0], seg[1] + offset[1], seg[2] + offset[2]],
            [seg[3] + offset[0], seg[4] + offset[1], seg[5] + offset[2]]
        ])
        
        supports_list = lines3d_to_lines2d.get(i, [])
        unique_cams = set([item[0] for item in supports_list])
        
        formatted_lines.append({
            'geometry': geometry,
            'n_img_supports': len(unique_cams),
            'n_line_supports': len(supports_list)
        })
        
    return formatted_lines


def rotation_matrix_xyz(rotation_deg):
    """Return Rz @ Ry @ Rx for XYZ Euler angles expressed in degrees."""
    rx, ry, rz = np.deg2rad(np.asarray(rotation_deg, dtype=float))
    sx, cx = np.sin(rx), np.cos(rx)
    sy, cy = np.sin(ry), np.cos(ry)
    sz, cz = np.sin(rz), np.cos(rz)
    rotation_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    rotation_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rotation_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rotation_z @ rotation_y @ rotation_x


def transform_lines(lines, translation_delta, scale=1.0, pivot=None,
                    rotation_deg=None):
    """Apply the similarity transform used by search_nanjing_manual.py."""
    translation_delta = np.asarray(translation_delta, dtype=float)
    pivot = np.zeros(3) if pivot is None else np.asarray(pivot, dtype=float)
    rotation_deg = np.zeros(3) if rotation_deg is None else rotation_deg
    rotation = rotation_matrix_xyz(rotation_deg)
    return [
        {
            **line,
            'geometry': (
                pivot + scale * (line['geometry'] - pivot) @ rotation.T
                + translation_delta
            ),
        }
        for line in lines
    ]


def flatten_results(metrics, supports, fragmentation, long_line_stats, surface_distance_stats=None):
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
    return row


def append_results_to_csv(csv_path, label, row):
    """Append one evaluation row, creating the CSV header when needed."""
    row = {'label': label, **row}
    fieldnames = list(row)
    file_exists = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0
    with open(csv_path, 'a', newline='', encoding='utf-8') as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({
            key: value.item() if isinstance(value, np.generic) else value
            for key, value in row.items()
        })


if __name__ == "__main__":
    workspace = '/home/rylynn/Pictures/LinesDetection_Workspace/datasets/nanjing_dji_no2/geo_aligned/'
    pred_line_names = (
        'Line3D++_md',
        'ELSRPP_DeepLSD_ridge_enhance_noisefilter',
        'ELSRPP_LSD_ridge_enhance_noisefilter',
        'ELSRPP_md',
        'ELSRPP_Ours_ridge_enhance_noisefilter',
        "ELSRPP_Ours_stage10_debug",
        "ELSRPP_md_without_noisefilter"
    )

    # 只需要在这里修改评估对象：
    # PRED_LINES_PATH = 'all'  # 评估全部五个目录
    # PRED_LINES_PATH = f'{workspace}Line3D++_md'  # 只评估一个目录
    PRED_LINES_PATH = f'{workspace}ELSRPP_Ours_stage10_debug'

    # all 模式使用子进程重用下面的单路径评估流程。
    selected_path = os.environ.get(
        '_EVALUATE_NANJING_PRED_LINES_PATH', PRED_LINES_PATH
    )
    selected_name = (
        selected_path if selected_path == 'all'
        else os.path.basename(os.path.normpath(selected_path))
    )
    if selected_name != 'all' and selected_name not in pred_line_names:
        raise ValueError(
            f"Unknown PRED_LINES_PATH: {selected_path}. Expected 'all' or one of "
            f"{pred_line_names}"
        )

    if selected_name == 'all':
        for pred_line_name in pred_line_names:
            print(
                f"\n{'#' * 80}\nEvaluating {pred_line_name}\n{'#' * 80}",
                flush=True,
            )
            child_env = os.environ.copy()
            child_env['_EVALUATE_NANJING_PRED_LINES_PATH'] = pred_line_name
            subprocess.run(
                [sys.executable, os.path.abspath(__file__)],
                check=True,
                env=child_env,
            )
        sys.exit(0)

    GT_MESH_PATH = f'{workspace}lidar_mesh.obj'
    PRED_LINES_PATH = (
        selected_path if os.path.isabs(selected_path)
        else os.path.join(workspace, selected_name)
    )
    LINES_CENTER_PATH = f'{workspace}center_coords.txt'
    OPTIMIZED_TRANS_PATH = f'{workspace}optimized_translation.txt'

    registration = read_optimized_registration(OPTIMIZED_TRANS_PATH)
    lines = load_your_lines(
        PRED_LINES_PATH,
        LINES_CENTER_PATH,
        registration['initial_translation'],
    )
    lines = transform_lines(
        lines,
        registration['translation_delta'],
        scale=registration['scale'],
        pivot=registration['pivot'],
        rotation_deg=registration['rotation_deg'],
    )
    print(f"Loaded optimized registration from {OPTIMIZED_TRANS_PATH}")
    print(f"Optimized translation: {registration['optimized_translation']}")
    print(f"Optimized scale: {registration['scale']:.9f}")
    print(f"Optimized XYZ rotation (degrees): {registration['rotation_deg']}")

    evaluator = LineEvaluator(GT_MESH_PATH)
    
    # 阈值单位已经是米
    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    
    metrics, supports, long_line_stats = evaluator.compute_metrics(
        lines,
        thresholds_m=thresholds,
        long_line_th=10.0,
        footprint_buffer_m=1.0,
        valid_dist_th=None,  # footprint clipping 后正式评价建议关闭距离剔除
    )

    print("\n========= Mesh Evaluation Report =========")
    # 此处取过滤后的线段数量（通过遍历 metrics 判定，或者 evaluator 可以将过滤后的线段数存为类属性）
    print(f"Average Image Supports: {supports[0]:.2f}")
    print(f"Average 2D Line Supports: {supports[1]:.2f}")
    print(f"Median Image Supports: {supports[2]:.2f}")
    print(f"Median Line Supports: {supports[3]:.2f}")
    print(f"Maximum Image Supports: {supports[4]:.2f}")
    print(f"Maximum Line Supports: {supports[5]:.2f}")

    fragmentation = evaluator.fragmentation_stats
    p25, p75, p90, p95 = fragmentation['percentiles']
    print("\n========= Line Fragmentation Statistics =========")
    print(f"Number of 3D Lines: {fragmentation['num_lines']}")
    print(f"Total 3D Line Length: {fragmentation['total_length']:.4f} meters")
    print(f"Average 3D Line Length: {fragmentation['average_length']:.4f} meters")
    print(f"Median 3D Line Length: {fragmentation['median_length']:.4f} meters")
    print(f"P25 3D Line Length: {p25:.4f} meters")
    print(f"P75 3D Line Length: {p75:.4f} meters")
    print(f"P90 3D Line Length: {p90:.4f} meters")
    print(f"P95 3D Line Length: {p95:.4f} meters")
    print(f"Lines > 5m: {fragmentation['long_line_counts'][5]}")
    print(f"Lines > 10m: {fragmentation['long_line_counts'][10]}")
    print(f"Lines > 20m: {fragmentation['long_line_counts'][20]}")
    print(f"Fragmentation Density: {fragmentation['fragmentation_density']:.6f} lines/m")
    print(f"Lines per 100m: {fragmentation['lines_per_100m']:.4f}")
    for threshold in (1, 2, 5):
        short = fragmentation['short_lines'][threshold]
        print(f"Short Lines (<{threshold}m): {short['count']} ({short['ratio']:.2f}%)")
    print(f"Length-weighted Average Image Supports: {fragmentation['length_weighted_img_support']:.4f}")
    print(f"Length-weighted Average 2D Line Supports: {fragmentation['length_weighted_line_support']:.4f}")

    for group_name, group in fragmentation['support_groups'].items():
        print(f"\nSupport Group [{group_name} images]:")
        print(f"    Number of Lines: {group['count']}")
        print(f"    Average Length: {group['average']:.4f} meters")
        print(f"    Median Length: {group['median']:.4f} meters")
        print(f"    Total Length: {group['total']:.4f} meters")

    print("\nEndpoint Distance Statistics")
    print(f"  Average Endpoint Distance: {long_line_stats[4]:.4f} meters")
    print(f"  Median Endpoint Distance: {long_line_stats[5]:.4f} meters")
    print(f"  P75 Endpoint Distance: {long_line_stats[7]:.4f} meters")
    print(f"  P90 Endpoint Distance: {long_line_stats[8]:.4f} meters")
    print(f"  P95 Endpoint Distance: {long_line_stats[9]:.4f} meters")
    print(f"  P99 Endpoint Distance: {long_line_stats[10]:.4f} meters")
    print(f"  Trimmed Mean Endpoint Distance (5%): {long_line_stats[11]:.4f} meters")
    print(f"  Maximum Endpoint Distance: {long_line_stats[6]:.4f} meters")

    # ---> 新增：打印长线（>10m）的统计数据 <---
    avg_long_line_dist = long_line_stats[0]
    num_long_lines = long_line_stats[1]
    print(f"Long Lines (> 10m) Count: {num_long_lines}")
    if num_long_lines > 0:
        print(f"Average Distance to Mesh for Long Lines: {avg_long_line_dist:.4f} meters")
    
    print("-" * 30)
    for th in thresholds:
        print(f"Threshold {th} m:")
        print(f"  Mesh-consistent Length: {metrics[th]['Mesh_Consistent_Length_m']:.4f} meters")
        print(f"  Mesh-consistent Length Ratio: {metrics[th]['Mesh_Consistent_Length_Ratio_percent']:.2f} %")
        print(f"  Surface-hit Ratio: {metrics[th]['Surface_Hit_Ratio_percent']:.2f} %")
        print(f"  Line Precision@50%: {metrics[th]['Line_Precision_50_percent']:.2f} %")
        print(f"  Line Precision@80%: {metrics[th]['Line_Precision_80_percent']:.2f} %")
        print(f"  Line Precision@95%: {metrics[th]['Line_Precision_95_percent']:.2f} %")
        print(f"  Support-weighted Recall: {metrics[th]['Support_Weighted_Recall']:.4f}")
    print("\nRobust Whole-Line Surface Distance Statistics")
    for key, value in evaluator.surface_distance_stats.items():
        print(f"  {key}: {value:.4f} meters")

    print("\nLong Line Endpoint Statistics")
    print(f"  Long Line Average Endpoint Distance: {long_line_stats[2]:.4f} meters")
    print(f"  Long Line Median Endpoint Distance: {long_line_stats[3]:.4f} meters")
    print(f"  Long Line P75 Endpoint Distance: {long_line_stats[12]:.4f} meters")
    print(f"  Long Line P90 Endpoint Distance: {long_line_stats[13]:.4f} meters")
    print(f"  Long Line P95 Endpoint Distance: {long_line_stats[14]:.4f} meters")
    print(f"  Long Line P99 Endpoint Distance: {long_line_stats[15]:.4f} meters")
    print(f"  Trimmed Mean Long Line Endpoint Distance (5%): {long_line_stats[16]:.4f} meters")
    print("==========================================")

    results_csv_path = os.path.join(workspace, 'evaluation_results_v2.csv')
    results_row = flatten_results(metrics, supports, fragmentation, long_line_stats, evaluator.surface_distance_stats)
    result_label = os.path.basename(os.path.normpath(PRED_LINES_PATH))
    append_results_to_csv(results_csv_path, result_label, results_row)
    print(f"Evaluation results appended to {results_csv_path}")
