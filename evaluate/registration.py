"""Fixed similarity transforms shared by Dublin and Nanjing."""
import numpy as np


def read_vector(path):
    """Read one whitespace-separated 3-vector."""
    with open(path, 'r') as vector_file:
        values = np.asarray(
            list(map(float, vector_file.readline().strip().split())), dtype=float
        )
    if values.shape != (3,):
        raise ValueError(f"Expected three values in {path}, got {values}")
    return values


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


def read_optimized_registration(path):
    """Read a saved similarity transform."""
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
    if not np.isfinite(scale) or scale <= 0 or any(not np.isfinite(v).all() for v in vectors):
        raise ValueError(f'Invalid nonfinite transform or scale in {path}')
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


