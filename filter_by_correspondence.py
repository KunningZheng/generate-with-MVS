import os
import json
import numpy as np
from tqdm import tqdm
from collections import Counter
import cv2
from pytlsd import lsd
import time

from datasets.dataset_reader import (
    load_sparse_model,
    read_depth
)

from datasets.line3dpp_loader import save_segments_l3dpp, parse_line_segments
from deeplsd.geometry.line_utils import clip_line_to_boundaries
from transformation.views_transform_fang import views_transform_reverse_fast
from utils.line_tools import establish_line_correspondences_reverse_ultra, lsd_opencv
from utils.visualize import viz_lines2D2


def project_and_establish_correspondences(camerasInfo, overlap_images, images_path, depth_path, output_path, match_count=4, t_angle=10, t_dist=10, t_overlap=0.3):
    """
    提取线段、寻找邻近视角匹配并过滤。
    """
    os.makedirs(os.path.join(output_path, 'matched_lines'), exist_ok=True)
    os.makedirs(os.path.join(output_path, 'visualize'), exist_ok=True)
    
    valid_idx_images_all = {}

    # 使用 tqdm 包装外层循环以显示进度条
    for img_id, nimg_ids in tqdm(overlap_images.items(), desc="Processing images with correspondence filtering"):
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
        
        # 2. 提取当前视角 lines
        lines = parse_line_segments(os.path.join(output_path, 'lsd_lines'), img_id+1, width, height).reshape(-1, 2, 2)
        viz_lines2D2(img, lines, os.path.join(output_path, 'visualize'), f"{os.path.splitext(img_name)[0]}")
        
        valid_idx_all_local = []

        # 3. 邻近视角循环：寻找匹配
        for nimg_id in tqdm(nimg_ids, leave=False):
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
            
            nlines = parse_line_segments(os.path.join(output_path, 'lsd_lines'), nimg_id+1, nwidth, nheight).reshape(-1, 2, 2)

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
        
        # 打印当前图像的统计信息（如果你觉得 tqdm 刷新时 print 会干扰排版，也可以把这行注释掉）
        tqdm.write(f"Image {img_name}: Total matched lines from neighbors: {len(final_valid_indices)} / {len(lines)}")
        
        # 5. 可视化与保存匹配后的线段
        lines_matched = lines[final_valid_indices]
        viz_lines2D2(img, lines_matched, os.path.join(output_path, 'visualize'), f"{os.path.splitext(img_name)[0]}_matched")
        
        lines_matched_l3dpp = lines_matched.reshape(-1,4)[:,[1,0,3,2]]
        save_segments_l3dpp(lines_matched_l3dpp, os.path.join(output_path, 'matched_lines'), img_id+1, width, height)
        
        valid_idx_images_all[img_id] = final_valid_indices

    return valid_idx_images_all


if __name__ == "__main__":
    ####################################### 参数 #######################################
    dataset_path = r"/home/rylynn/Pictures/LinesDetection_Workspace/datasets/"
    dataset_name = "Dublin_with_down/block2"
    workspace = os.path.join(dataset_path, dataset_name)

    ####################################### 路径 #######################################
    sparse_model_path = os.path.join(workspace, 'sparse')
    output_path = os.path.join(workspace, 'intermediate_results')
    images_path=os.path.join(workspace, 'images')
    depth_path=os.path.join(workspace, 'depth_maps')

    # 1. 数据准备：读取稀疏模型
    camerasInfo, points_in_images = load_sparse_model(sparse_model_path, image_scale=1)
    print(f"[INFO] Loaded {len(camerasInfo)} images.")

    # 2. 读取所有航片的邻近视角和不重叠航片序号
    # 读取near_image_ids
    json_files = [f for f in os.listdir(output_path) if f.startswith("near_image_ids_") and f.endswith(".json")]
    with open(os.path.join(output_path, json_files[0]), "r") as f:
        near_image_ids = json.load(f)
    near_image_ids = {int(k):v for k,v in near_image_ids.items()}
    
    # 读取nonoverlap_ids
    txt_files = [f for f in os.listdir(output_path) if f.startswith("nonoverlap_image_ids_") and f.endswith(".txt")]
    nonoverlap_ids = []
    with open(os.path.join(output_path, txt_files[0]), "r") as f:
        for line in f:
            nonoverlap_ids.append(int(line.strip()))

    # 3. 提取线段
    os.makedirs(os.path.join(output_path, 'lsd_lines'), exist_ok=True)
    for img_id in tqdm(range(len(camerasInfo)), desc="Extracting lines with LSD"):
        cam_dict = camerasInfo[img_id]
        img_name = cam_dict['img_name'].split('/')[-1]
        width = int(cam_dict['width'])
        height = int(cam_dict['height'])
        if os.path.exists(os.path.join(output_path, 'lsd_lines', 'L3D++_data', f'segments_L3D++_{img_id+1}_{width}x{height}.bin')):
            continue

        # 读取图像
        if os.path.exists(os.path.join(images_path, cam_dict['img_name']+'.png')):
            img = cv2.imread(os.path.join(images_path, cam_dict['img_name']+'.png'), 0)
        else:
            img = cv2.imread(os.path.join(images_path, cam_dict['img_name']+'.JPG'), 0)

        # 提取lines
        lines = lsd(img)[:, [1, 0, 3, 2]].reshape(-1, 2, 2)
        lines, valid = clip_line_to_boundaries(lines, img.shape, min_len=0)
        lines = lines[valid]
        save_segments_l3dpp(lines.reshape(-1,4)[:,[1,0,3,2]], os.path.join(output_path, 'lsd_lines'), img_id+1, width, height)


    # 4. 根据邻近视角，顺序寻找有匹配的线段
    print("[INFO] Starting filtering with correspondence...")
    project_and_establish_correspondences(
        camerasInfo, near_image_ids,
        images_path,
        depth_path,
        output_path=output_path,
    )
    print("[INFO] filtering finished.")