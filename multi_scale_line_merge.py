import os
import numpy as np
import cv2
from tqdm import tqdm
import xml.etree.ElementTree as ET
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN

# 请确保你的环境中这些工具函数可正常调用
from utils.visualize import viz_lines2D2
from datasets.line3dpp_loader import save_segments_l3dpp
from deeplsd.geometry.line_utils import clip_line_to_boundaries

def parse_line_segments(filepath, width, height):
    """解析XML文件中的线段数据，并转换为(N, 4)格式的numpy数组"""
    tree = ET.parse(filepath)
    root = tree.getroot()
    items = root.findall(".//item")

    segments = []
    for item in items:
        x = float(item.find("x").text)
        y = float(item.find("y").text)
        z = float(item.find("z").text)
        w = float(item.find("w").text)
        segments.append([y, x, w, z])
    
    segments = np.array(segments, dtype=np.float32) 
    segments[:, 0] = np.clip(segments[:, 0], 0, height - 1)
    segments[:, 1] = np.clip(segments[:, 1], 0, width - 1)
    segments[:, 2] = np.clip(segments[:, 2], 0, height - 1)
    segments[:, 3] = np.clip(segments[:, 3], 0, width - 1)

    return segments 

def compute_distance_matrix(lines, w_theta=1.0, w_v=0.01, w_p=0.01):
    """
    计算线段之间的综合相似性距离矩阵。
    包含: 角度距离(theta), 垂直距离(dv, Lehmer均值), 平行距离(dp)。
    
    参数:
    - lines: (N, 2, 2) 形状的线段数组
    - w_theta, w_v, w_p: 距离组件的缩放权重，用以适配 DBSCAN 的 eps 阈值
    """
    N = len(lines)
    A = lines[:, 0, :]  # 起点 (N, 2)
    B = lines[:, 1, :]  # 终点 (N, 2)
    
    # 方向向量与法向量
    v = B - A
    lengths = np.linalg.norm(v, axis=1) + 1e-8
    v_dir = v / lengths[:, None]
    n_dir = np.stack([-v_dir[:, 1], v_dir[:, 0]], axis=-1)

    # 1. 计算角度距离 (Angle distance)
    dot_prod = np.clip(np.abs(np.dot(v_dir, v_dir.T)), 0.0, 1.0)
    d_theta = np.arccos(dot_prod)  # (N, N)

    # 2. 计算垂直距离 (Perpendicular distance - d_v)
    # 利用张量广播计算端点到直线距离
    A_diff = A[:, None, :] - A[None, :, :]
    B_diff = B[:, None, :] - A[None, :, :]
    B_minus_A_i = B[None, :, :] - A[:, None, :]

    d1 = np.abs(np.einsum('ijk,jk->ij', A_diff, n_dir))        # A_i 到 L_j
    d2 = np.abs(np.einsum('ijk,jk->ij', B_diff, n_dir))        # B_i 到 L_j
    d3 = np.abs(np.einsum('ijk,ik->ij', -A_diff, n_dir))       # A_j 到 L_i
    d4 = np.abs(np.einsum('ijk,ik->ij', B_minus_A_i, n_dir))   # B_j 到 L_i

    # Lehmer 均值 (p=2)
    num = d1**2 + d2**2 + d3**2 + d4**2
    den = d1 + d2 + d3 + d4 + 1e-8
    d_v = num / den

    # 3. 计算平行距离 (Parallel distance - d_p)
    # 将端点投影到线段 i 的方向上，计算间隙(Gap)
    p1 = np.einsum('ijk,ik->ij', A[:, None, :], v_dir)
    p2 = np.einsum('ijk,ik->ij', B[:, None, :], v_dir)
    p3 = np.einsum('ijk,ik->ij', A[None, :, :], v_dir)
    p4 = np.einsum('ijk,ik->ij', B[None, :, :], v_dir)

    min_1, max_1 = np.minimum(p1, p2), np.maximum(p1, p2)
    min_2, max_2 = np.minimum(p3, p4), np.maximum(p3, p4)

    # 重叠为 0，不重叠则为区间差距
    d_p = np.maximum(0.0, np.maximum(min_1, min_2) - np.minimum(max_1, max_2))

    # 4. 综合距离矩阵
    dist_matrix = w_theta * d_theta + w_v * d_v + w_p * d_p
    return dist_matrix

def merge_line_cluster(cluster_lines):
    """
    给定同一个聚类簇内的所有线段，提取几何中心和平均方向进行合并。
    参数:
    - cluster_lines: (K, 2, 2) 聚类内的线段集合
    返回:
    - merged_line: (2, 2) 最终合并线段的端点
    """
    # 提取所有端点 (2K, 2)
    endpoints = cluster_lines.reshape(-1, 2)
    
    # 1. 计算几何中心 o
    center = endpoints.mean(axis=0)
    
    # 2. 计算平均方向 v (通过端点的协方差矩阵 PCA 获取最主要的方向)
    centered = endpoints - center
    cov_matrix = np.dot(centered.T, centered)
    evals, evecs = np.linalg.eigh(cov_matrix)
    v = evecs[:, np.argmax(evals)]  # 最大特征值对应的特征向量即为主要方向
    
    # 3. 将所有端点投影到该直线上寻找起点和终点
    projections = np.dot(centered, v)
    t_min = np.min(projections)
    t_max = np.max(projections)
    
    # 反推回二维坐标作为新的端点 (s 和 e)
    s = center + t_min * v
    e = center + t_max * v
    
    return np.array([s, e])

def process_multiscale_lines():
    workspace = '/home/rylynn/Pictures/LinesDetection_Workspace/'
    # 路径配置 (可根据你当前的绝对路径进行调整)
    original_lines_path = f'{workspace}/output/train_T_315000_233500_md_normal/L3D++_data/'
    resize_lines_path = f'{workspace}/output/train_T_315000_233500_md_resize4/L3D++_data/'
    images_path = f'{workspace}/datasets/Dublin_with_down/train_T_315000_233500/test/'
    visualize_path = f'{workspace}/tmp/train_T_315000_233500_multiscale_merge'
    output_path = f'{workspace}/tmp/train_T_315000_233500_multiscale_output'
    
    os.makedirs(visualize_path, exist_ok=True)
    os.makedirs(output_path, exist_ok=True)

    original_filenames = sorted([f for f in os.listdir(original_lines_path) if f.endswith('.bin')])
    resize_filenames = sorted([f for f in os.listdir(resize_lines_path) if f.endswith('.bin')])

    for (original_filename, resize_filename) in tqdm(zip(original_filenames, resize_filenames), total=len(original_filenames)):
        
        # 解析文件信息
        parts = original_filename.split('_')
        width_height = parts[-1].split('.')[0]
        original_width, original_height = map(int, width_height.split('x'))
        image_name = '_'.join(parts[2:-1])

        parts_res = resize_filename.split('_')
        width_height_res = parts_res[-1].split('.')[0]
        resize_width, resize_height = map(int, width_height_res.split('x'))

        # 检查图像是否存在
        # 确定图像是jpg还是tif
        if os.path.exists(os.path.join(images_path, image_name + '.jpg')):
            img_path = os.path.join(images_path, image_name + '.jpg')
        else:
            img_path = os.path.join(images_path, image_name + '.tif')
        # if not os.path.exists(img_path):
        #     continue
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        # 1. 提取多尺度线段并统一坐标系
        original_file_path = os.path.join(original_lines_path, original_filename)
        resize_file_path = os.path.join(resize_lines_path, resize_filename)

        lines_scale1 = parse_line_segments(original_file_path, original_width, original_height).reshape(-1, 2, 2)
        lines_scale025 = parse_line_segments(resize_file_path, resize_width, resize_height).reshape(-1, 2, 2)

        # 将低分辨率提取的线段放缩回原图尺寸
        scale_x = original_width / resize_width
        scale_y = original_height / resize_height
        lines_scale025[:, :, 0] *= scale_y
        lines_scale025[:, :, 1] *= scale_x

        # 组合所有尺度的线段
        all_lines = np.vstack((lines_scale1, lines_scale025))


        # 2. 计算综合相似距离矩阵并进行聚类 (DBSCAN)
        # 注意：此处权重 (w_v, w_p) 需要根据具体图像像素大小做微调，以匹配 eps=0.6
        # 推荐的高分辨率保守测试参数：
        dist_matrix = compute_distance_matrix(all_lines, w_theta=1.2, w_v=0.05, w_p=0.05)
        clustering = DBSCAN(eps=0.4, min_samples=3, metric='precomputed').fit(dist_matrix)
        labels = clustering.labels_

        # 3. 线段合并 (Merging Line Segments)
        merged_lines = []
        unique_labels = set(labels)

        for label in unique_labels:
            if label == -1:
                # 标签为 -1 代表被视为噪声的孤立线段，我们直接保留它
                noise_lines = all_lines[labels == -1]
                merged_lines.extend(noise_lines)
                continue
                
            cluster_indices = np.where(labels == label)[0]
            cluster_lines = all_lines[cluster_indices]
            
            # 使用 PCA 提取中心和投影点进行合并
            new_merged_line = merge_line_cluster(cluster_lines)
            merged_lines.append(new_merged_line)

        merged_lines = np.array(merged_lines)
        merged_lines, valid = clip_line_to_boundaries(merged_lines, [original_height, original_width], min_len=0)
        merged_lines = merged_lines[valid]

        # 4. 可视化与保存
        viz_lines2D2(img, merged_lines, visualize_path, f"{image_name}_merged")
        plt.close()

        # Reshape为 (N, 4) 格式进行保存
        final_lines_flat = merged_lines.reshape(-1, 4)[:, [1,0,3,2]]
        save_segments_l3dpp(final_lines_flat, output_path, image_name, original_width, original_height)

if __name__ == "__main__":
    process_multiscale_lines()