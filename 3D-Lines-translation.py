from pathlib import Path

import numpy as np


def read_registration_result(filepath):
    """读取 optimize_translation_* 生成的完整配准结果。"""
    with open(filepath, 'r', encoding='utf-8') as infile:
        lines = [line.strip() for line in infile if line.strip()]

    optimized_translation = np.asarray(
        list(map(float, lines[0].split())), dtype=float
    )
    values_by_label = {}
    for index, line in enumerate(lines):
        if line.startswith('#') and index + 1 < len(lines):
            values_by_label[line[1:].strip()] = lines[index + 1]

    def read_values(label, expected_size):
        values = np.asarray(
            list(map(float, values_by_label[label].split())), dtype=float
        )
        if values.size != expected_size:
            raise ValueError(
                f"{filepath} 中的 {label} 应包含 {expected_size} 个数值"
            )
        return values

    if optimized_translation.size != 3:
        raise ValueError(f"{filepath} 第一行应包含三个平移量")

    return {
        'optimized_translation': optimized_translation,
        'translation_delta': read_values('translation_delta_x y z', 3),
        'scale': float(read_values('scale', 1)[0]),
        'rotation_deg': read_values('rotation_xyz_degrees', 3),
        'pivot': read_values('scale_pivot_x y z', 3),
    }


def rotation_matrix_xyz(rotation_deg):
    """与优化脚本一致：返回 Rz @ Ry @ Rx。"""
    rx, ry, rz = np.deg2rad(rotation_deg)
    sx, cx = np.sin(rx), np.cos(rx)
    sy, cy = np.sin(ry), np.cos(ry)
    sz, cz = np.sin(rz), np.cos(rz)
    rotation_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    rotation_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rotation_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rotation_z @ rotation_y @ rotation_x


def transform_obj_lines(input_filepath, output_filepath, center_offset,
                        registration):
    """
    读取包含三维线段的 OBJ 文件，应用完整配准变换后输出。
    
    参数:
    input_filepath (str): 输入的 OBJ 文件路径。
    output_filepath (str): 输出的 OBJ 文件路径。
    center_offset (tuple): 去中心化所需的中心坐标。
    registration (dict): optimized_translation.txt 中的配准参数。
    """
    delta = registration['translation_delta']
    initial_translation = registration['optimized_translation'] - delta
    initial_offset = np.asarray(center_offset, dtype=float) + initial_translation
    scale = registration['scale']
    pivot = registration['pivot']
    rotation = rotation_matrix_xyz(registration['rotation_deg'])
    
    try:
        with open(input_filepath, 'r') as infile, open(output_filepath, 'w') as outfile:
            # 在新文件头部添加注释
            outfile.write(
                "# Transformed using optimized_translation.txt: "
                f"scale={scale}, rotation_xyz_degrees="
                f"{registration['rotation_deg'].tolist()}\n"
            )
            
            for line in infile:
                # 检查是否为顶点数据行
                if line.startswith('v '):
                    parts = line.split()
                    # 确保数据格式正确 (v x y z)
                    if len(parts) >= 4:
                        point = np.asarray(parts[1:4], dtype=float) + initial_offset
                        point = pivot + scale * (rotation @ (point - pivot)) + delta
                        # 格式化输出，保留原本的精度习惯（这里保留6位小数，可按需调整）
                        outfile.write(
                            f"v {point[0]:.6f} {point[1]:.6f} "
                            f"{point[2]:.6f}\n"
                        )
                    else:
                        outfile.write(line)
                else:
                    # 对于线段 'l'，组名 'g'，或者其他非顶点数据，直接原样写入
                    outfile.write(line)
                    
        print(f"成功：文件已应用完整配准变换并保存至 {output_filepath}")
        
    except FileNotFoundError:
        print(f"错误：找不到输入文件 {input_filepath}")
    except Exception as e:
        print(f"发生错误：{e}")

# ================= 使用示例 =================
if __name__ == "__main__":
    geo_aligned_path = Path("/home/rylynn/Pictures/LinesDetection_Workspace/datasets/Dublin_with_down/train_T_315000_233500_finaltry/geo_aligned/")
    lines_center_path = geo_aligned_path / "center_coords.txt"
    optimized_translation_path = geo_aligned_path / "optimized_translation.txt"
    line_folders = [
        "ELSRPP_md_without_noisefilter",
    ]
    
    with open(lines_center_path, 'r') as f:
        line = f.readline().strip()
        center_offset = list(map(float, line.split()))
    registration = read_registration_result(optimized_translation_path)
    
    for folder_name in line_folders:
        folder_path = geo_aligned_path / folder_name
        output_file = folder_path / "lines_absolute.obj"
        obj_files = sorted(
            path for path in folder_path.glob("*.obj")
            if path != output_file
        )

        if not obj_files:
            print(f"警告：文件夹中没有找到 OBJ 文件 {folder_path}")
            continue

        input_file = obj_files[0]
        transform_obj_lines(
            input_file, output_file, center_offset, registration
        )
