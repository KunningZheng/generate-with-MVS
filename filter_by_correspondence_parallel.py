import os
import json
import numpy as np
from tqdm import tqdm
from collections import Counter
import cv2
from pytlsd import lsd
import concurrent.futures
import numba
from concurrent.futures import ProcessPoolExecutor, as_completed

from datasets.dataset_reader import (
    load_sparse_model,
    read_depth
)

from datasets.line3dpp_loader import save_segments_l3dpp, parse_line_segments
from deeplsd.geometry.line_utils import clip_line_to_boundaries
from transformation.views_transform_fang import views_transform_reverse_fast
from utils.line_tools import establish_line_correspondences_reverse_ultra, lsd_opencv
from utils.visualize import viz_lines2D2


def process_single_image(args):
    """
    独立的工作进程函数：处理单个视角的投影、匹配和过滤。
    """
    # 为了避免与外层多进程发生严重的 CPU 线程争抢，限制 Numba 内部的并行线程数为 1
    numba.set_num_threads(1) 
    
    # 增加 line_dir_name 参数用于接收文件夹名称
    img_id, nimg_ids, camerasInfo, images_path, depth_path, output_path, match_count, t_angle, t_dist, t_overlap, line_dir_name = args
    img_id = int(img_id)
    
    cam_dict = camerasInfo[img_id]
    img_name = cam_dict['img_name'].split('/')[-1]
    width = int(cam_dict['width'])
    height = int(cam_dict['height'])

    # 1. 读取当前视角的图像与深度图
    if os.path.exists(os.path.join(images_path, cam_dict['img_name']+'.png')):
        img = cv2.imread(os.path.join(images_path, cam_dict['img_name']+'.png'), 0)
        depth = read_depth(os.path.join(depth_path, cam_dict['img_name']+'.png.geometric.bin'))
    elif os.path.exists(os.path.join(images_path, cam_dict['img_name']+'.jpg')):
        img = cv2.imread(os.path.join(images_path, cam_dict['img_name']+'.jpg'), 0)
        depth = read_depth(os.path.join(depth_path, cam_dict['img_name']+'.jpg.geometric.bin'))
    else:
        img = cv2.imread(os.path.join(images_path, cam_dict['img_name']+'.tif'), 0)
        depth = read_depth(os.path.join(depth_path, cam_dict['img_name']+'.tif.geometric.bin'))
    
    # 2. 提取当前视角 lines (根据 line_dir_name 动态读取文件夹)
    lines = parse_line_segments(os.path.join(output_path, line_dir_name), img_id+1, width, height).reshape(-1, 2, 2)
    #viz_lines2D2(img, lines, os.path.join(output_path, 'visualize'), f"{os.path.splitext(img_name)[0]}")
    
    valid_idx_all_local = []

    # 3. 邻近视角循环：寻找匹配
    for nimg_id in nimg_ids:
        if int(nimg_id) == int(img_id): continue
        
        ncam_dict = camerasInfo[nimg_id]
        nwidth = int(ncam_dict['width'])
        nheight = int(ncam_dict['height'])
        
        # 读取邻近图像
        if os.path.exists(os.path.join(images_path, ncam_dict['img_name']+'.png')):
            nimg = cv2.imread(os.path.join(images_path, ncam_dict['img_name']+'.png'), 0)
        elif os.path.exists(os.path.join(images_path, ncam_dict['img_name']+'.jpg')):
            nimg = cv2.imread(os.path.join(images_path, ncam_dict['img_name']+'.jpg'), 0)
        else:
            nimg = cv2.imread(os.path.join(images_path, ncam_dict['img_name']+'.tif'), 0)
        
        # 读取邻近视角 lines (根据 line_dir_name 动态读取文件夹)
        nlines = parse_line_segments(os.path.join(output_path, line_dir_name), int(nimg_id)+1, nwidth, nheight).reshape(-1, 2, 2)

        # --- 1. 投影阶段 (Projection) ---
        lines_proj, line_indices = views_transform_reverse_fast(nimg, lines, ncam_dict, img, depth, cam_dict)

        # --- 2. 匹配阶段 (Matching) ---
        matches = establish_line_correspondences_reverse_ultra(
            lines_proj, nlines, 
            t_angle, 
            t_dist, 
            t_overlap
        )

        # 记录成功匹配的线段原始索引
        valid_idx = set()
        for l_idx_proj, _, _ in matches:
            original_idx = line_indices[l_idx_proj]
            valid_idx.add(original_idx)
        valid_idx_all_local.append(sorted(list(valid_idx)))

    # 4. 统计匹配次数
    all_indices = [idx for sublist in valid_idx_all_local for idx in sublist]
    index_counts_counter = Counter(all_indices)
    
    # 筛选至少匹配 match_count 次的线段
    final_valid_indices = [idx for idx, count in index_counts_counter.items() if count >= match_count]
    
    # 5. 可视化与保存匹配后的线段
    lines_matched = lines[final_valid_indices]
    #viz_lines2D2(img, lines_matched, os.path.join(output_path, 'visualize'), f"{os.path.splitext(img_name)[0]}_matched")
    
    lines_matched_l3dpp = lines_matched.reshape(-1,4)[:,[1,0,3,2]]
    save_segments_l3dpp(lines_matched_l3dpp, os.path.join(output_path, 'matched_lines'), img_id+1, width, height)
    
    # 返回构建字典所需的数据和打印信息
    return img_id, final_valid_indices, len(final_valid_indices), len(lines), img_name


def project_and_establish_correspondences(camerasInfo, overlap_images, images_path, depth_path, output_path, line_dir_name, near_num=20, match_count=4, t_angle=10, t_dist=10, t_overlap=0.3, max_workers=None):
    """
    提取线段、寻找邻近视角匹配并过滤 (多进程并行版)。
    """
    os.makedirs(os.path.join(output_path, 'matched_lines'), exist_ok=True)
    os.makedirs(os.path.join(output_path, 'visualize'), exist_ok=True)
    
    valid_idx_images_all = {}

    # 1. 将数据打包为任务列表，加入 line_dir_name
    tasks = []
    for img_id, nimg_ids in overlap_images.items():
        nimg_ids = nimg_ids[:near_num]  # 只考虑前 near_num 个邻近视角
        tasks.append((
            img_id, nimg_ids, camerasInfo, images_path, depth_path, 
            output_path, match_count, t_angle, t_dist, t_overlap, line_dir_name
        ))

    # 默认使用系统物理核心数（避免过度分配）
    if max_workers is None:
        max_workers = max(1, os.cpu_count() - 2) 

    print(f"[INFO] Starting parallel processing with {max_workers} processes...")

    # 2. 创建进程池执行任务
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        futures = {executor.submit(process_single_image, task): task for task in tasks}
        
        # 使用 tqdm 包装 as_completed 以显示进度条
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Processing images"):
            try:
                img_id, final_valid_indices, matched_count, total_count, img_name = future.result()
                
                # 记录结果字典
                valid_idx_images_all[img_id] = final_valid_indices
                
                # 使用 tqdm.write 避免多进程刷新时破坏进度条排版
                tqdm.write(f"Image {img_name}: Total matched lines from neighbors: {matched_count} / {total_count}")
                
            except Exception as exc:
                failed_task = futures[future]
                failed_img_id = failed_task[0]
                tqdm.write(f"[ERROR] Image ID {failed_img_id} generated an exception: {exc}")

    return valid_idx_images_all


def extract_lines(img_id, cam_dict, images_path, output_path):
    """
    单张图像处理函数，供进程池调用
    """
    img_name_raw = cam_dict['img_name']
    width = int(cam_dict['width'])
    height = int(cam_dict['height'])
    
    # 检查文件是否已存在
    save_dir = os.path.join(output_path, 'lsd_lines')
    target_file = os.path.join(save_dir, 'L3D++_data', f'segments_L3D++_{img_id+1}_{width}x{height}.bin')
    if os.path.exists(target_file):
        return True

    # 读取图像逻辑
    img = None
    for ext in ['.png', '.jpg', '.tif']:
        full_path = os.path.join(images_path, img_name_raw + ext)
        if os.path.exists(full_path):
            img = cv2.imread(full_path, 0)
            break
    
    if img is None:
        return False # 或者抛出错误

    # 提取并保存线段
    # 注意：确保 lsd, clip_line_to_boundaries, save_segments_l3dpp 已在全局定义
    lines = lsd(img)[:, [1, 0, 3, 2]].reshape(-1, 2, 2)
    lines, valid = clip_line_to_boundaries(lines, img.shape, min_len=0)
    lines = lines[valid]
    
    save_segments_l3dpp(
        lines.reshape(-1, 4)[:, [1, 0, 3, 2]], 
        save_dir, 
        img_id + 1, 
        width, 
        height
    )
    return True


if __name__ == "__main__":
    ####################################### 运行模式配置 #######################################
    # 选择模式: 
    # "lsd" = 使用 LSD 提取线段，并进行匹配
    # "md"  = 跳过提取步骤，直接从 md_lines 文件夹读取线段并匹配
    LINE_MODE = "md"  
    ##########################################################################################

    ####################################### 参数 #######################################
    dataset_path = r"/home/rylynn/Pictures/LinesDetection_Workspace/datasets/"
    dataset_name = "Dublin_with_down/train_T_315000_233500_finaltry"
    workspace = os.path.join(dataset_path, dataset_name)

    ####################################### 路径 #######################################
    sparse_model_path = os.path.join(workspace, 'sparse')
    output_path = os.path.join(workspace, 'intermediate_results')
    images_path = os.path.join(workspace, 'images')
    depth_path = os.path.join(workspace, 'depth_maps')

    # 1. 数据准备：读取稀疏模型
    camerasInfo, points_in_images = load_sparse_model(sparse_model_path, image_scale=1)
    print(f"[INFO] Loaded {len(camerasInfo)} images.")

    # 2. 读取所有航片的邻近视角和不重叠航片序号
    json_files = [f for f in os.listdir(output_path) if f.startswith("near_image_ids_") and f.endswith(".json")]
    with open(os.path.join(output_path, json_files[0]), "r") as f:
        near_image_ids = json.load(f)
    near_image_ids = {int(k):v for k,v in near_image_ids.items()}
    
    # txt_files = [f for f in os.listdir(output_path) if f.startswith("nonoverlap_image_ids_") and f.endswith(".txt")]
    # nonoverlap_ids = []
    # with open(os.path.join(output_path, txt_files[0]), "r") as f:
    #     for line in f:
    #         nonoverlap_ids.append(int(line.strip()))

    # 3. 提取线段阶段：根据 LINE_MODE 决定是否运行提取任务
    if LINE_MODE == "lsd":
        print("[INFO] Mode: LSD. Starting line extraction...")
        output_lsd_path = os.path.join(output_path, 'lsd_lines')
        os.makedirs(output_lsd_path, exist_ok=True)
        max_workers = os.cpu_count() 
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(extract_lines, i, camerasInfo[i], images_path, output_path)
                for i in range(len(camerasInfo))
            ]
            for future in tqdm(as_completed(futures), total=len(futures), desc="Extracting lines (Parallel)"):
                try:
                    future.result()
                except Exception as e:
                    print(f"Task failed: {e}")
        # 设置后续读取的文件夹
        line_dir_name = 'lsd_lines'

    elif LINE_MODE == "md":
        print("[INFO] Mode: MD. Skipping extraction, reading existing lines from 'md_lines'...")
        # 确保该文件夹存在以防报错
        if not os.path.exists(os.path.join(output_path, 'md_lines')):
            print(f"[WARNING] Directory '{os.path.join(output_path, 'md_lines')}' does not exist!")
        # 设置后续读取的文件夹
        line_dir_name = 'md_lines'
        
    else:
        raise ValueError("Unsupported LINE_MODE. Please choose 'lsd' or 'md'.")

    # 4. 根据邻近视角，顺序寻找有匹配的线段
    print(f"[INFO] Starting filtering with correspondence (Reading from {line_dir_name})...")
    project_and_establish_correspondences(
        camerasInfo, 
        near_image_ids,
        images_path,
        depth_path,        
        output_path=output_path,
        line_dir_name=line_dir_name, # 将动态的文件夹名称传入
        near_num=20,
        match_count=4
    )
    print("[INFO] filtering finished.")