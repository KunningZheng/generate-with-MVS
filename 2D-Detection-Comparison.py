#!/usr/bin/env python3
"""Visualize 2-D line detections from DeepLSD-R, LSD, and Ours."""

from __future__ import annotations

import re
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

from utils.visualize import viz_lines2D2


# ============================== 参数配置 ==============================
# 直接在这里修改输入、输出路径，无需命令行参数。
ROOT = Path(
    "/home/rylynn/Pictures/viz/2D-Detection-Comparison/Jianye"
)
BUILDING_PATTERN = "Building*"
OUTPUT_DIRNAME = "Output"
# =====================================================================

METHODS = ("DeepLSD-R", "LSD", "Ours")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
L3DPP_NAME = re.compile(r"^segments_L3D\+\+_(.+)_([0-9]+)x([0-9]+)\.bin$")


def read_l3dpp_xml(path: Path) -> np.ndarray:
    """Read an L3D++ XML file and return lines as (x1, y1, x2, y2)."""
    root = ET.parse(path).getroot()
    lines = []
    for item in root.findall(".//item"):
        values = [item.findtext(tag) for tag in ("x", "y", "z", "w")]
        if any(value is None for value in values):
            raise ValueError(f"Incomplete line item in {path}")
        lines.append([float(value) for value in values])
    return np.asarray(lines, dtype=np.float32).reshape(-1, 4)


def read_lsd_bin(path: Path) -> np.ndarray:
    """Read an OpenCV matrix dump: int32 header + rows of float32 values."""
    with path.open("rb") as stream:
        header = stream.read(12)
        if len(header) != 12:
            raise ValueError(f"Invalid LSD header: {path}")
        rows, cols, mat_type = struct.unpack("<iii", header)
        if rows < 0 or cols < 4 or mat_type != 5:  # OpenCV CV_32F == 5
            raise ValueError(
                f"Unexpected LSD matrix in {path}: "
                f"rows={rows}, cols={cols}, type={mat_type}"
            )
        data = np.fromfile(stream, dtype="<f4")

    expected = rows * cols
    if data.size != expected:
        raise ValueError(
            f"Truncated LSD matrix in {path}: expected {expected} floats, "
            f"got {data.size}"
        )
    return data.reshape(rows, cols)[:, :4]


def image_key(path: Path) -> str:
    """Return the image filename without its final extension."""
    return path.stem


def detection_key(path: Path, method: str) -> str:
    if method == "LSD":
        # LSD names contain the complete image filename, e.g. image.jpg.bin.
        return Path(path.stem).stem
    match = L3DPP_NAME.match(path.name)
    if not match:
        raise ValueError(f"Unexpected {method} filename: {path.name}")
    return match.group(1)


def prepare_lines_for_viz(image: np.ndarray, lines: np.ndarray) -> np.ndarray:
    """Convert (x1, y1, x2, y2) into viz_lines2D2's (N, 2, 2) y-x format."""
    height, width = image.shape[:2]
    finite = np.isfinite(lines).all(axis=1)
    lines = lines[finite].copy()
    if lines.size:
        lines[:, (0, 2)] = np.clip(lines[:, (0, 2)], 0, width - 1)
        lines[:, (1, 3)] = np.clip(lines[:, (1, 3)], 0, height - 1)
    return lines.reshape(-1, 2, 2)[:, :, [1, 0]]


def index_detections(root: Path) -> dict[str, dict[str, Path]]:
    """Index the three shared detection folders by image stem."""
    indexed: dict[str, dict[str, Path]] = {}
    for method in METHODS:
        method_dir = root / method
        if not method_dir.is_dir():
            raise FileNotFoundError(f"Detection directory not found: {method_dir}")
        method_files: dict[str, Path] = {}
        for path in sorted(method_dir.glob("*.bin")):
            key = detection_key(path, method)
            if key in method_files:
                raise ValueError(
                    f"Duplicate {method} detections for image '{key}': "
                    f"{method_files[key]} and {path}"
                )
            method_files[key] = path
        indexed[method] = method_files
        print(f"[{method}] indexed {len(method_files)} detection files from {method_dir}")
    return indexed


def visualize_building(
    building_dir: Path,
    detections: dict[str, dict[str, Path]],
) -> int:
    images_dir = building_dir / "images"
    if not images_dir.is_dir():
        print(f"[WARN] Skip {building_dir.name}: images directory not found")
        return 0
    images = sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        print(f"[WARN] Skip {building_dir.name}: no images found in {images_dir}")
        return 0

    written = 0
    for method in METHODS:
        output_dir = building_dir / OUTPUT_DIRNAME / method
        output_dir.mkdir(parents=True, exist_ok=True)
        for image_path in images:
            detection_path = detections[method].get(image_key(image_path))
            if detection_path is None:
                print(f"[WARN] No {method} detection for {image_path}")
                continue

            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise OSError(f"Failed to read image: {image_path}")
            lines = (
                read_lsd_bin(detection_path)
                if method == "LSD"
                else read_l3dpp_xml(detection_path)
            )
            lines_for_viz = prepare_lines_for_viz(image, lines)
            viz_lines2D2(image, lines_for_viz, str(output_dir), image_path.stem)
            save_path = output_dir / f"{image_path.stem}.jpg"
            written += 1
            print(
                f"[{building_dir.name}/{method}] {image_path.name}: "
                f"{len(lines)} lines -> {save_path}"
            )

    print(f"[{building_dir.name}] wrote {written} visualization(s)")
    return written


def visualize(root: Path) -> None:
    building_dirs = sorted(path for path in root.glob(BUILDING_PATTERN) if path.is_dir())
    if not building_dirs:
        raise FileNotFoundError(
            f"No building directories matching '{BUILDING_PATTERN}' in {root}"
        )

    detections = index_detections(root)
    total = sum(visualize_building(path, detections) for path in building_dirs)
    print(f"Done: wrote {total} visualization(s) for {len(building_dirs)} buildings")


if __name__ == "__main__":
    visualize(ROOT)
