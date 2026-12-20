"""Nanjing uses local coordinates and keeps the full segment inside the inset."""
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate_nanjing as nj


def test_fused_mesh():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / 'center_coords.txt').write_text('100 200 10\n')
        (root / 'fused_geo.obj').write_text(
            'v 0 0 0\nv 100 0 0\nv 100 100 0\nv 0 100 0\nf 1 2 3\nf 1 3 4\n')
        (root / 'method').mkdir()
        (root / 'method/Line3D++.txt').write_text(
            '1 19 30 .1 30 30 .1 0\n1 20 30 .1 21 30 .2 0\n')
        output = root / 'results'
        with patch.multiple(nj, DEFAULT_WORKSPACE=root, DEFAULT_OUTPUT=output,
                            PRED_LINE_NAMES=('method',)):
            nj.main()
        meta = json.loads((output / 'evaluation.json').read_text())
        assert meta['footprint_buffer_m'] == -20
        assert not meta['center_offset_applied']
        with np.load(output / 'method_endpoint_errors.npz') as data:
            np.testing.assert_array_equal(data['line_ids'], [1])
            np.testing.assert_allclose(data['endpoint_distances_m'], [[.1, .2]], atol=1e-6)
            np.testing.assert_allclose(data['geometry_absolute'], data['geometry_mesh'] + [100, 200, 10])


if __name__ == '__main__':
    test_fused_mesh()
