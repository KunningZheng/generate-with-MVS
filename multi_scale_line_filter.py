import os
import numpy as np
import cv2
from tqdm import tqdm
import xml.etree.ElementTree as ET
from utils.line_tools import establish_line_correspondences_reverse_ultra,establish_line_correspondences_reverse_ultra_all
from utils.visualize import viz_lines2D2
import matplotlib.pyplot as plt
from deeplsd.geometry.line_utils import filter_outlier_lines_v2
from deeplsd.utils.tensor import preprocess_angle
from deeplsd.geometry.line_utils import get_line_orientation,clip_line_to_boundaries
from line_refinement import line_optim
from pytlsd import lsd
from datasets.line3dpp_loader import save_segments_l3dpp


def parse_line_segments(filepath, width, height):
    """
    解析XML文件中的线段数据，并转换为指定格式的numpy数组。

    参数:
        filepath: bin文件的路径
        width: 图像宽度
        height: 图像高度

    返回:
        segments: 包含线段信息的numpy数组，形状为(N, 4)，其中N为线段数量。(y1,x1,y2,x2)
    """
    # 解析XML文件
    tree = ET.parse(filepath)
    root = tree.getroot()

    # 找到所有 <item> 元素
    items = root.findall(".//item")

    segments = []
    for item in items:
        x = float(item.find("x").text)
        y = float(item.find("y").text)
        z = float(item.find("z").text)
        w = float(item.find("w").text)
        segments.append([y, x, w, z])
    
    # 将列表转换为numpy数组
    segments = np.array(segments, dtype=np.float32) 
    # 端点坐标调整到范围内
    segments[:, 0] = np.clip(segments[:, 0], 0, height - 1)
    segments[:, 1] = np.clip(segments[:, 1], 0, width - 1)
    segments[:, 2] = np.clip(segments[:, 2], 0, height - 1)
    segments[:, 3] = np.clip(segments[:, 3], 0, width - 1)

    return segments  # (N, 4)


def filter_false_deeplsd_lines_original(unmatched_lines, lsd_lines, dist_thresh=15.0, coverage_thresh=0.5, ratio_thresh=0.98):
    """
    根据 LSD 提取的线段，过滤掉 DeepLSD 错误连接的折线。
    
    参数:
    - unmatched_lines: [N, 2, 2] 待检验的 DeepLSD 线段 (y, x)
    - lsd_lines: [M, 2, 2] LSD 提取的所有线段 (y, x)
    - dist_thresh: LSD 线段端点到 DeepLSD 线段的法向最大距离阈值 (像素，基于原图尺寸)
    - coverage_thresh: LSD 线段投影在 DeepLSD 线段上的覆盖率阈值，越大保留的线段越多
    - ratio_thresh: 向量和比例阈值。越接近1要求越严格的共线。越小保留的线段越多
    
    返回:
    - kept_lines: 剔除虚假折线后保留的真实线段 (numpy array)
    - kept_indices: 保留的线段在原 unmatched_lines 中的索引列表 (list)
    """
    if len(unmatched_lines) == 0:
        return unmatched_lines, []
    if len(lsd_lines) == 0:
        return unmatched_lines, list(range(len(unmatched_lines)))
        
    kept_lines = []
    kept_indices = []  # 新增：用于记录保留的序号
    
    for idx, u_line in enumerate(unmatched_lines):
        p1, p2 = u_line[0], u_line[1] # [y, x]
        u_vec = p2 - p1
        u_len = np.linalg.norm(u_vec)
        
        if u_len < 1e-3:
            continue
            
        u_dir = u_vec / u_len
        u_norm = np.array([-u_dir[1], u_dir[0]]) # 法向量
        
        candidates_vecs = []
        intervals = []
        
        # 1. 寻找匹配的 LSD 候选线段
        for lsd_line in lsd_lines:
            q1, q2 = lsd_line[0], lsd_line[1]
            v = q2 - q1
            v_len = np.linalg.norm(v)
            if v_len < 1e-3: 
                continue
                
            # 保证向量方向与 u_vec 呈锐角（同向）
            if np.dot(v, u_vec) < 0:
                q1, q2 = q2, q1
                v = -v
                
            # 计算端点到直线 U 的法向距离
            d1 = abs(np.dot(q1 - p1, u_norm))
            d2 = abs(np.dot(q2 - p1, u_norm))
            
            if max(d1, d2) > dist_thresh:
                continue
                
            # 计算在直线 U 上的投影参数 t 
            t1 = np.dot(q1 - p1, u_dir) / u_len
            t2 = np.dot(q2 - p1, u_dir) / u_len
            t_min, t_max = min(t1, t2), max(t1, t2)
            
            if t_max < 0 or t_min > 1:
                continue
                
            candidates_vecs.append(v)
            intervals.append([max(0.0, t_min), min(1.0, t_max)])
            
        # 如果没有找到对应的 LSD 线段支持，默认保留
        if not candidates_vecs:
            kept_lines.append(u_line)
            kept_indices.append(idx)
            continue
            
        # 2. 计算覆盖率
        intervals.sort(key=lambda x: x[0])
        merged = []
        for interval in intervals:
            if not merged:
                merged.append(interval)
            else:
                last = merged[-1]
                if interval[0] <= last[1]:
                    last[1] = max(last[1], interval[1])
                else:
                    merged.append(interval)
                    
        coverage = sum(inter[1] - inter[0] for inter in merged)
        
        if coverage < coverage_thresh:
            kept_lines.append(u_line)
            kept_indices.append(idx)
            continue
            
        # 3. 向量和与模长之和的判定
        v_sum = np.sum(candidates_vecs, axis=0)      
        v_sum_len = np.linalg.norm(v_sum)  # 向量和的模长             
        sum_lens = sum(np.linalg.norm(v) for v in candidates_vecs)  # 向量模长之和
        
        ratio = v_sum_len / sum_lens  # ratio 越接近 1 表示这些向量越趋于同一方向（共线），如果 ratio 较小则说明这些向量分散在不同方向（折线）
        
        if ratio >= ratio_thresh:
            # 共线情况
            kept_lines.append(u_line)
            kept_indices.append(idx)
        else:
            # 折线情况，剔除 (不添加到 kept_lines 和 kept_indices)
            pass

    return np.array(kept_lines), kept_indices


def filter_false_deeplsd_lines(unmatched_lines, lsd_lines, dist_thresh=15.0, coverage_thresh=0.5, ratio_thresh=0.98):
    if len(unmatched_lines) == 0:
        return unmatched_lines, []
    if len(lsd_lines) == 0:
        return unmatched_lines, list(range(len(unmatched_lines)))
        
    kept_lines = []
    kept_indices = []
    
    # ==========================================
    # 预处理阶段：向量化提取 LSD 线段特征，避免在循环中重复计算
    # ==========================================
    q1_all = lsd_lines[:, 0, :]  # [M, 2]
    q2_all = lsd_lines[:, 1, :]  # [M, 2]
    v_all = q2_all - q1_all      # [M, 2]
    v_len_all = np.linalg.norm(v_all, axis=1)  # [M]
    
    # 过滤掉长度极短的 LSD 噪声线段
    valid_lsd = v_len_all >= 1e-3
    q1_all, q2_all, v_all, v_len_all = q1_all[valid_lsd], q2_all[valid_lsd], v_all[valid_lsd], v_len_all[valid_lsd]
    
    # 预计算所有 LSD 线段的外接矩形 (用于 AABB 空间粗筛)
    lsd_min_coords = np.minimum(q1_all, q2_all)
    lsd_max_coords = np.maximum(q1_all, q2_all)

    # ==========================================
    # 主循环
    # ==========================================
    for idx, u_line in enumerate(unmatched_lines):
        p1, p2 = u_line[0], u_line[1]
        u_vec = p2 - p1
        u_len = np.linalg.norm(u_vec)
        
        if u_len < 1e-3:
            continue
            
        u_dir = u_vec / u_len
        u_norm = np.array([-u_dir[1], u_dir[0]])
        
        # --------------------------------------
        # 1. 空间粗筛 (Bounding Box Pre-filtering)
        # --------------------------------------
        u_min = np.minimum(p1, p2) - dist_thresh
        u_max = np.maximum(p1, p2) + dist_thresh
        
        # 快速判断 Bounding Box 是否相交
        bbox_mask = (lsd_max_coords[:, 0] >= u_min[0]) & (lsd_min_coords[:, 0] <= u_max[0]) & \
                    (lsd_max_coords[:, 1] >= u_min[1]) & (lsd_min_coords[:, 1] <= u_max[1])
        
        # 提取落在空间范围内的候选线段
        q1_c = q1_all[bbox_mask]
        q2_c = q2_all[bbox_mask]
        v_c = v_all[bbox_mask]
        v_len_c = v_len_all[bbox_mask]
        
        if len(v_c) == 0:
            kept_lines.append(u_line)
            kept_indices.append(idx)
            continue
            
        # --------------------------------------
        # 2. 向量化精密匹配 (完全替换内层 for 循环)
        # --------------------------------------
        # 保证向量方向与 u_vec 呈锐角（同向）
        dot_v_u = np.dot(v_c, u_vec)  # [K]
        flip_mask = dot_v_u < 0
        
        v_c = np.where(flip_mask[:, None], -v_c, v_c)
        q1_aligned = np.where(flip_mask[:, None], q2_c, q1_c)
        q2_aligned = np.where(flip_mask[:, None], q1_c, q2_c)
        
        # 计算端点到直线 U 的法向距离
        q1_to_p1 = q1_aligned - p1
        q2_to_p1 = q2_aligned - p1
        
        d1 = np.abs(np.dot(q1_to_p1, u_norm))
        d2 = np.abs(np.dot(q2_to_p1, u_norm))
        max_d = np.maximum(d1, d2)
        
        # 距离过滤掩码
        dist_mask = max_d <= dist_thresh
        q1_to_p1 = q1_to_p1[dist_mask]
        q2_to_p1 = q2_to_p1[dist_mask]
        v_final = v_c[dist_mask]
        v_len_final = v_len_c[dist_mask]
        
        if len(v_final) == 0:
            kept_lines.append(u_line)
            kept_indices.append(idx)
            continue
            
        # 计算在直线 U 上的投影参数 t
        t1 = np.dot(q1_to_p1, u_dir) / u_len
        t2 = np.dot(q2_to_p1, u_dir) / u_len
        
        t_min = np.minimum(t1, t2)
        t_max = np.maximum(t1, t2)
        
        # 投影重合过滤 (t_max >= 0 且 t_min <= 1)
        overlap_mask = (t_max >= 0) & (t_min <= 1)
        
        t_min = t_min[overlap_mask]
        t_max = t_max[overlap_mask]
        v_final = v_final[overlap_mask]
        v_len_final = v_len_final[overlap_mask]
        
        if len(v_final) == 0:
            kept_lines.append(u_line)
            kept_indices.append(idx)
            continue
            
        # --------------------------------------
        # 3. 计算覆盖率 (Coverage)
        # --------------------------------------
        # 将区间限制在 [0, 1] 之间并转为列表排序
        t_min_clipped = np.clip(t_min, 0.0, 1.0)
        t_max_clipped = np.clip(t_max, 0.0, 1.0)
        
        intervals = np.column_stack((t_min_clipped, t_max_clipped)).tolist()
        intervals.sort(key=lambda x: x[0])
        
        merged = []
        for interval in intervals:
            if not merged:
                merged.append(interval)
            else:
                last = merged[-1]
                if interval[0] <= last[1]:
                    last[1] = max(last[1], interval[1])
                else:
                    merged.append(interval)
                    
        coverage = sum(inter[1] - inter[0] for inter in merged)
        
        if coverage < coverage_thresh:
            kept_lines.append(u_line)
            kept_indices.append(idx)
            continue
            
        # --------------------------------------
        # 4. 向量和与模长之和的判定
        # --------------------------------------
        v_sum = np.sum(v_final, axis=0)      
        v_sum_len = np.linalg.norm(v_sum)            
        sum_lens = np.sum(v_len_final) 
        
        ratio = v_sum_len / sum_lens  
        
        if ratio >= ratio_thresh:
            kept_lines.append(u_line)
            kept_indices.append(idx)

    return np.array(kept_lines) if kept_lines else np.empty((0, 2, 2)), kept_indices


original_lines_path = '/home/rylynn/Pictures/LinesDetection_Workspace/output/train_T_315000_233500_md_normal/L3D++_data/'
resize_lines_path = '/home/rylynn/Pictures/LinesDetection_Workspace/output/train_T_315000_233500_md_resize4/L3D++_data/'
images_path = '/home/rylynn/Pictures/LinesDetection_Workspace/datasets/Dublin_with_down/train_T_315000_233500/test/'
visualize_path = '/home/rylynn/Pictures/LinesDetection_Workspace/tmp/train_T_315000_233500_vector_filter'
output_path = '/home/rylynn/Pictures/LinesDetection_Workspace/tmp/train_T_315000_233500_vector_filter_output'
os.makedirs(visualize_path, exist_ok=True)
os.makedirs(output_path, exist_ok=True)

# 获取原始线段文件列表并排序
original_filenames = [f for f in os.listdir(original_lines_path) if f.endswith('.bin')]
original_filenames.sort()  # 确保文件顺序一致
resize_filenames = [f for f in os.listdir(resize_lines_path) if f.endswith('.bin')]
resize_filenames.sort()  # 确保文件顺序一致

for (original_filename, resize_filename) in tqdm(zip(original_filenames, resize_filenames), 
                                                  total=len(original_filenames)):
    original_file_path = os.path.join(original_lines_path, original_filename)
    # filename的格式是segments_L3D++_SLR1_443_20150326_115408_C_A_3489_DUBLIN_AREA_2KM2_FL_300_1231045_1867x1236.bin，从中提取width和height
    parts = original_filename.split('_')
    width_height = parts[-1].split('.')[0]  # '1867x1236'
    original_width, original_height = map(int, width_height.split('x'))
    # 提取image_name SLR1_443_20150326_115408_C_A_3489_DUBLIN_AREA_2KM2_FL_300_1231045
    image_name = '_'.join(parts[2:-1])

    resize_file_path = os.path.join(resize_lines_path, resize_filename)
    parts = resize_filename.split('_')
    width_height = parts[-1].split('.')[0]
    resize_width, resize_height = map(int, width_height.split('x'))

    # 读取原始相片
    if os.path.exists(os.path.join(images_path, image_name+'.tif')):
        img_path = os.path.join(images_path, image_name+'.tif')
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    else:
        # 暂时不处理正射的jpg影像
        continue
    # 缩小4倍图片，LSD提取线段
    img_resized = cv2.resize(img, (resize_width, resize_height), interpolation=cv2.INTER_AREA)
    lsd_resized_lines = lsd(img_resized)[:,[1,0,3,2]].reshape(-1, 2, 2)
    lsd_resized_lines, valid = clip_line_to_boundaries(lsd_resized_lines, [resize_height, resize_width], min_len=0)
    lsd_resized_lines = lsd_resized_lines[valid]
    

    # 解析原始线段数据
    original_lines = parse_line_segments(original_file_path, original_width, original_height).reshape(-1, 2, 2)
    resize_lines = parse_line_segments(resize_file_path, resize_width, resize_height).reshape(-1, 2, 2)
    
    # resize_lines的坐标需要调整回原始图像的坐标系
    scale_x = original_width / resize_width
    scale_y = original_height / resize_height
    resize_lines[:, :, 0] *= scale_y  # 调整y坐标
    resize_lines[:, :, 1] *= scale_x  # 调整x坐标
    lsd_resized_lines[:, :, 0] *= scale_y
    lsd_resized_lines[:, :, 1] *= scale_x

    # --- 1. 匹配阶段 (Matching) ---
    matches = establish_line_correspondences_reverse_ultra(
        resize_lines, original_lines
    )

    # 记录未匹配的线段索引
    unmatched_resize_indices = set(range(len(resize_lines)))
    for idx_resized, idx_original, _ in matches:
        if idx_original is not None:
            unmatched_resize_indices.discard(idx_resized)

    # 可视化未匹配线段
    unmatched_resize_lines = resize_lines[list(unmatched_resize_indices)]
    # --- 2. 过滤虚假线段阶段 ---
    # 这里 dist_thresh 设为 15~20 比较合适，因为你经过了 4 倍缩放还原到原图尺寸
    filtered_unmatched_resize_lines, kept_indices = filter_false_deeplsd_lines(
        unmatched_resize_lines, 
        lsd_resized_lines, 
        dist_thresh=15.0,        # 搜索范围，抓取偏离的折线段
        coverage_thresh=0.5,    # 只要有 50% 的 LSD 证据就进行检验
        ratio_thresh=0.998      # 这个参数可以调整，越接近1要求越严格的共线，共线就会被保留，折线就会被剔除
    )


    # --- 3. 提取被剔除的虚假线段用于可视化 ---
    total_indices = set(range(len(unmatched_resize_lines)))
    false_indices = list(total_indices - set(kept_indices))
    false_lines = unmatched_resize_lines[false_indices]
    # viz_lines2D2(img, filtered_unmatched_resize_lines, visualize_path, f"{image_name}_unmatched_filtered")
    # viz_lines2D2(img, false_lines, visualize_path, f"{image_name}_false_lines")
    # plt.close()

    # 将过滤后的线段和原始线段合并，并保存为新的bin文件
    final_lines = np.vstack((original_lines, filtered_unmatched_resize_lines)).reshape(-1, 4)
    viz_lines2D2(img, final_lines.reshape(-1, 2, 2), visualize_path, f"{image_name}_final_lines")
    plt.close()
    # 保存为新的bin文件
    save_segments_l3dpp(final_lines[:, [1,0,3,2]], output_path, image_name, original_width, original_height)
    