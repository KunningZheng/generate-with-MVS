import csv
import numpy as np
import os
import open3d as o3d
from tqdm import tqdm

from datasets.line3dpp_loader import parse_lines3dpp


# The optimizer uses a fixed subset. Re-filtering after every transform could
# incorrectly improve the score by moving difficult lines outside the mesh.
OPTIMIZATION_MAX_LINES = 2500
OPTIMIZATION_POINTS_PER_LINE = 7
TRANSLATION_STEPS_M = (0.5, 0.25, 0.1, 0.05, 0.02, 0.01)
SCALE_STEPS = (0.002, 0.001, 0.0005, 0.0002, 0.0001)
ROTATION_STEPS_DEG = (0.2, 0.1, 0.05, 0.02, 0.01)
MAX_TRANSLATION_DELTA_M = 2.0
MAX_ABS_ROTATION_DEG = 2.0
MIN_SCALE = 0.995
MAX_SCALE = 1.005
SCALE_MODEL_MIN_IMPROVEMENT = 0.02
ROTATION_MODEL_MIN_IMPROVEMENT = 0.005
TARGET_MEDIAN_ENDPOINT_M = 0.2

class LineEvaluator:
    def __init__(self, gt_mesh_path):
        """
        初始化评估器，加载真值 Mesh 并构建 RaycastingScene
        """
        print(f"Loading GT mesh from {gt_mesh_path}...")
        self.mesh = o3d.t.io.read_triangle_mesh(gt_mesh_path)
        
        # ---> 新增：提取 Mesh 的顶点坐标并计算 AABB 包围盒 <---
        positions = self.mesh.vertex.positions.cpu().numpy()
        self.mesh_min_bound = positions.min(axis=0)
        self.mesh_max_bound = positions.max(axis=0)
        print(f"Mesh BBox Min: {self.mesh_min_bound}")
        print(f"Mesh BBox Max: {self.mesh_max_bound}")
        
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
        
        # --- 1. 遍历每一条线进行距离计算 ---
        print("Evaluating lines against mesh surface...")
        for line_data in tqdm(lines):
            p_start = line_data['geometry'][0]
            p_end = line_data['geometry'][1]
            
            # 步骤 A: 采样
            samples, length = self.sample_points_on_line(p_start, p_end, sample_step)
            list_lengths.append(length)
            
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
    """Read one whitespace-separated 3-vector."""
    with open(path, 'r') as vector_file:
        values = np.asarray(
            list(map(float, vector_file.readline().strip().split())), dtype=float
        )
    if values.shape != (3,):
        raise ValueError(f"Expected three values in {path}, got {values}")
    return values


def load_your_lines(folder_path, lines_center_path, manual_trans_path):
    """
    加载预测的 3D 线段，并去中心化
    """
    raw_lines3d, lines3d_to_lines2d, _ = parse_lines3dpp(folder_path)

    # ---> 读取偏移量中心坐标 <---
    center_offset = read_vector(lines_center_path)
    # 读取手动调整的平移量
    manual_trans = read_vector(manual_trans_path)
    # 合并偏移量和手动调整的平移量
    offset = center_offset + manual_trans
    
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
    """Apply a similarity transform without changing support metadata."""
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


def select_registration_lines(lines, evaluator, max_lines, grid_size=25.0):
    """Select a deterministic, spatially distributed, high-support subset."""
    cells = {}
    min_bound = evaluator.mesh_min_bound - 2.0
    max_bound = evaluator.mesh_max_bound + 2.0
    for index, line in enumerate(lines):
        geometry = np.asarray(line['geometry'])
        if not (np.all(geometry.min(axis=0) <= max_bound)
                and np.all(geometry.max(axis=0) >= min_bound)):
            continue
        cell = tuple(np.floor(geometry.mean(axis=0) / grid_size).astype(np.int64))
        support = (line.get('n_img_supports', 0),
                   line.get('n_line_supports', 0))
        cells.setdefault(cell, []).append((support, index))
    for entries in cells.values():
        entries.sort(key=lambda item: (-item[0][0], -item[0][1], item[1]))

    selected_indices = []
    depth = 0
    ordered_cells = sorted(cells)
    while len(selected_indices) < max_lines:
        added = False
        for cell in ordered_cells:
            if depth < len(cells[cell]):
                selected_indices.append(cells[cell][depth][1])
                added = True
                if len(selected_indices) == max_lines:
                    break
        if not added:
            break
        depth += 1
    print(f"Registration subset: {len(selected_indices)} / {len(lines)} lines "
          f"from {len(cells)} spatial cells")
    return [lines[index] for index in selected_indices]


class RegistrationObjective:
    """Robust fixed-sample objective for translation and optional scale."""

    def __init__(self, lines, evaluator, points_per_line=7):
        geometries = np.asarray([line['geometry'] for line in lines], dtype=float)
        if len(geometries) == 0:
            raise ValueError("No lines overlap the mesh bounding box")
        interpolation = np.linspace(0.0, 1.0, points_per_line)
        self.interior_points = (
            geometries[:, :1, :] * (1.0 - interpolation[None, :, None])
            + geometries[:, 1:, :] * interpolation[None, :, None]
        )
        self.endpoints = geometries
        self.scene = evaluator.scene
        self.min_bound = evaluator.mesh_min_bound
        self.max_bound = evaluator.mesh_max_bound
        self.pivot = np.median(geometries.reshape(-1, 3), axis=0)
        self.evaluations = 0

    def _distances(self, points):
        tensor = o3d.core.Tensor(
            points.reshape(-1, 3).astype(np.float32),
            dtype=o3d.core.Dtype.Float32,
        )
        return self.scene.compute_distance(tensor).numpy().reshape(points.shape[:-1])

    def evaluate(self, translation_delta, scale=1.0, rotation_deg=None):
        translation_delta = np.asarray(translation_delta, dtype=float)
        rotation_deg = (
            np.zeros(3) if rotation_deg is None
            else np.asarray(rotation_deg, dtype=float)
        )
        rotation = rotation_matrix_xyz(rotation_deg)
        interior = (self.pivot
                    + scale * (self.interior_points - self.pivot) @ rotation.T
                    + translation_delta)
        endpoints = (self.pivot
                     + scale * (self.endpoints - self.pivot) @ rotation.T
                     + translation_delta)
        interior_dists = self._distances(interior)
        endpoint_dists = self._distances(endpoints).mean(axis=1)
        line_surface = np.median(np.minimum(interior_dists, 2.0), axis=1)
        median_surface = float(np.median(line_surface))
        median_endpoint = float(np.median(np.minimum(endpoint_dists, 2.0)))
        endpoint_p75 = float(np.percentile(np.minimum(endpoint_dists, 2.0), 75))

        below = np.maximum(self.min_bound - interior, 0.0)
        above = np.maximum(interior - self.max_bound, 0.0)
        outside_distance = np.linalg.norm(below + above, axis=2)
        out_of_bounds_penalty = float(np.mean(np.minimum(outside_distance, 2.0)))
        scale_penalty = 100.0 * (scale - 1.0) ** 2
        rotation_penalty = 1e-4 * float(np.sum(rotation_deg ** 2))
        loss = (0.45 * median_surface + 0.30 * median_endpoint
                + 0.15 * endpoint_p75 + 0.10 * out_of_bounds_penalty
                + scale_penalty + rotation_penalty)
        self.evaluations += 1
        return {
            'loss': loss,
            'median_surface': median_surface,
            'median_endpoint': median_endpoint,
            'endpoint_p75': endpoint_p75,
            'out_of_bounds_penalty': out_of_bounds_penalty,
        }


def pattern_search(objective, initial_translation, initial_scale,
                   translation_steps, scale_steps=(), initial_rotation=None,
                   rotation_steps=()):
    """Derivative-free coordinate search for non-smooth mesh distance."""
    translation = np.asarray(initial_translation, dtype=float).copy()
    scale = float(initial_scale)
    rotation = (np.zeros(3) if initial_rotation is None
                else np.asarray(initial_rotation, dtype=float).copy())
    best = objective.evaluate(translation, scale, rotation)
    stages = max(len(translation_steps), len(scale_steps), len(rotation_steps))
    for stage in range(stages):
        translation_step = (
            translation_steps[stage] if stage < len(translation_steps) else None
        )
        scale_step = scale_steps[stage] if stage < len(scale_steps) else None
        rotation_step = (
            rotation_steps[stage] if stage < len(rotation_steps) else None
        )
        improved = True
        while improved:
            improved = False
            proposals = []
            if translation_step is not None:
                for axis in range(3):
                    for direction in (-1.0, 1.0):
                        candidate = translation.copy()
                        candidate[axis] += direction * translation_step
                        if np.all(np.abs(candidate) <= MAX_TRANSLATION_DELTA_M):
                            proposals.append((candidate, scale, rotation.copy()))
            if scale_step is not None:
                for direction in (-1.0, 1.0):
                    candidate_scale = scale + direction * scale_step
                    if MIN_SCALE <= candidate_scale <= MAX_SCALE:
                        proposals.append(
                            (translation.copy(), candidate_scale, rotation.copy())
                        )
            if rotation_step is not None:
                for axis in range(3):
                    for direction in (-1.0, 1.0):
                        candidate_rotation = rotation.copy()
                        candidate_rotation[axis] += direction * rotation_step
                        if np.all(np.abs(candidate_rotation)
                                  <= MAX_ABS_ROTATION_DEG):
                            proposals.append(
                                (translation.copy(), scale, candidate_rotation)
                            )
            for candidate_translation, candidate_scale, candidate_rotation in proposals:
                result = objective.evaluate(
                    candidate_translation, candidate_scale, candidate_rotation
                )
                if result['loss'] < best['loss'] - 1e-9:
                    best = result
                    translation = candidate_translation
                    scale = candidate_scale
                    rotation = candidate_rotation
                    improved = True
            print(f"  stage {stage + 1}/{stages}: loss={best['loss']:.6f}, "
                  f"endpoint median={best['median_endpoint']:.4f} m, "
                  f"delta={translation}, scale={scale:.7f}, "
                  f"rotation_deg={rotation}")
    return translation, scale, rotation, best


def optimize_registration(lines, evaluator):
    """Fit translation first, retaining scale only when it adds value."""
    subset = select_registration_lines(
        lines, evaluator, max_lines=OPTIMIZATION_MAX_LINES
    )
    objective = RegistrationObjective(
        subset, evaluator, points_per_line=OPTIMIZATION_POINTS_PER_LINE
    )
    initial = objective.evaluate(np.zeros(3), 1.0)
    print("\nOptimizing translation from manual initial value...")
    trans_delta, _, _, trans_result = pattern_search(
        objective, np.zeros(3), 1.0, TRANSLATION_STEPS_M
    )
    print("\nTesting uniform scale + translation...")
    scaled_delta, scaled_scale, _, scaled_result = pattern_search(
        objective, trans_delta, 1.0, TRANSLATION_STEPS_M[2:], SCALE_STEPS
    )
    relative_gain = ((trans_result['loss'] - scaled_result['loss'])
                     / max(trans_result['loss'], 1e-12))
    use_scale = (
        relative_gain >= SCALE_MODEL_MIN_IMPROVEMENT
        and scaled_result['median_endpoint'] <= trans_result['median_endpoint']
        and MIN_SCALE < scaled_scale < MAX_SCALE
    )
    if use_scale:
        chosen_delta, chosen_scale, chosen = scaled_delta, scaled_scale, scaled_result
    else:
        chosen_delta, chosen_scale, chosen = trans_delta, 1.0, trans_result
    print("\nTesting small-angle rotation + translation...")
    rotated_delta, rotated_scale, rotated_angles, rotated_result = pattern_search(
        objective,
        chosen_delta,
        chosen_scale,
        TRANSLATION_STEPS_M[2:],
        SCALE_STEPS if use_scale else (),
        initial_rotation=np.zeros(3),
        rotation_steps=ROTATION_STEPS_DEG,
    )
    rotation_gain = ((chosen['loss'] - rotated_result['loss'])
                     / max(chosen['loss'], 1e-12))
    use_rotation = (
        rotation_gain >= ROTATION_MODEL_MIN_IMPROVEMENT
        and rotated_result['median_endpoint'] <= chosen['median_endpoint']
        and np.all(np.abs(rotated_angles) < MAX_ABS_ROTATION_DEG)
    )
    if use_rotation:
        chosen_delta = rotated_delta
        chosen_scale = rotated_scale
        chosen_rotation = rotated_angles
        chosen = rotated_result
    else:
        chosen_rotation = np.zeros(3)
    model_parts = ['translation']
    if use_scale:
        model_parts.insert(0, 'scale')
    if use_rotation:
        model_parts.insert(0, 'rotation')
    print(f"\nRegistration model: {' + '.join(model_parts)}")
    print(f"Objective evaluations: {objective.evaluations}")
    print(f"Subset endpoint median: {initial['median_endpoint']:.4f} -> "
          f"{chosen['median_endpoint']:.4f} m")
    if chosen['median_endpoint'] > TARGET_MEDIAN_ENDPOINT_M:
        print(
            f"WARNING: optimized subset median endpoint distance is still "
            f"above {TARGET_MEDIAN_ENDPOINT_M:.3f} m. A global translation/"
            "scale/rotation model may be insufficient; inspect local drift."
        )
    return (chosen_delta, chosen_scale, chosen_rotation, objective.pivot,
            initial, chosen)


def write_registration_result(path, initial_translation, delta, scale,
                              rotation_deg, pivot, initial_stats, final_stats):
    """Persist a reproducible result while keeping the manual input intact."""
    optimized_translation = initial_translation + delta
    with open(path, 'w', encoding='utf-8') as result_file:
        result_file.write(
            # Keep the first line compatible with read_vector/load_your_lines.
            ' '.join(f'{value:.9f}' for value in optimized_translation) + '\n'
            + '# translation_delta_x y z\n'
            + ' '.join(f'{value:.9f}' for value in delta) + '\n'
            + f'# scale\n{scale:.9f}\n'
            + '# rotation_xyz_degrees\n'
            + ' '.join(f'{value:.9f}' for value in rotation_deg) + '\n'
            + '# scale_pivot_x y z\n'
            + ' '.join(f'{value:.9f}' for value in pivot) + '\n'
            + f"# objective_before\n{initial_stats['loss']:.9f}\n"
            + f"# objective_after\n{final_stats['loss']:.9f}\n"
            + '# subset_median_endpoint_before_after\n'
            + f"{initial_stats['median_endpoint']:.9f} "
              f"{final_stats['median_endpoint']:.9f}\n"
        )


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
    workspace = '/home/rylynn/Pictures/LinesDetection_Workspace/datasets/Dublin_with_down/train_T_315000_233500_finaltry/geo_aligned/'
    GT_MESH_PATH = f'{workspace}lidar_mesh.obj'
    PRED_LINES_PATH = f'{workspace}Line3D++_md'
    LINES_CENTER_PATH = f'{workspace}center_coords.txt'
    MANUAL_TRANS_PATH = f'{workspace}manual_translation.txt'
    OPTIMIZED_TRANS_PATH = f'{workspace}optimized_translation.txt'
    
    lines = load_your_lines(PRED_LINES_PATH, LINES_CENTER_PATH, MANUAL_TRANS_PATH)

    evaluator = LineEvaluator(GT_MESH_PATH)

    initial_translation = read_vector(MANUAL_TRANS_PATH)
    delta, scale, rotation_deg, pivot, initial_fit, final_fit = optimize_registration(
        lines, evaluator
    )
    write_registration_result(
        OPTIMIZED_TRANS_PATH, initial_translation, delta, scale, rotation_deg, pivot,
        initial_fit, final_fit,
    )
    lines = transform_lines(
        lines, delta, scale=scale, pivot=pivot, rotation_deg=rotation_deg
    )
    print(f"Optimized translation: {initial_translation + delta}")
    print(f"Optimized scale: {scale:.9f}")
    print(f"Optimized XYZ rotation (degrees): {rotation_deg}")
    print(f"Registration result written to {OPTIMIZED_TRANS_PATH}")
    
    # 阈值单位已经是米
    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    
    metrics, supports, long_line_stats = evaluator.compute_metrics(lines, thresholds_m=thresholds, long_line_th=10.0)

    print("\nEndpoint Distance Statistics")
    print(f"  Average Endpoint Distance: {long_line_stats[4]:.4f} meters")
    print(f"  Median Endpoint Distance: {long_line_stats[5]:.4f} meters")
    print(f"  P75 Endpoint Distance: {long_line_stats[7]:.4f} meters")
    print(f"  P90 Endpoint Distance: {long_line_stats[8]:.4f} meters")
    print(f"  P95 Endpoint Distance: {long_line_stats[9]:.4f} meters")
    print(f"  P99 Endpoint Distance: {long_line_stats[10]:.4f} meters")
    print(f"  Trimmed Mean Endpoint Distance (5%): {long_line_stats[11]:.4f} meters")
    print(f"  Maximum Endpoint Distance: {long_line_stats[6]:.4f} meters")
