"""Check that fixed evaluation applies scale/pivot/delta without refitting."""
import csv
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np


def test_fixed_evaluation():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import evaluate_dublin
    with tempfile.TemporaryDirectory() as folder:
        workspace = Path(folder)
        origin = np.array([315000.007, 233000.003, 10.])
        (workspace / 'center_coords.txt').write_text(' '.join(map(str, origin)))
        (workspace / 'manual_translation.txt').write_text('0 0 0\n')
        lines = workspace / 'Line3D++_md'
        lines.mkdir()
        (lines / 'Line3D++test.txt').write_text(
            '1 0 0 0.04 1 0 0.16 0\n1 0 0 0.09 1 0 0.11 0\n'
            '1 55 0 0.2 56 0 0.2 0\n')
        with open(workspace / 'lidar_mesh_1101_level11_filtered.obj', 'w') as out:
            for vertex in [[-100, -100, 0], [100, -100, 0], [100, 100, 0], [-100, 100, 0]]:
                out.write('v ' + ' '.join(map(str, origin + vertex)) + '\n')
            out.write('f 1 2 3\nf 1 3 4\n')
        registration = workspace / 'registration.txt'
        registration.write_text('0 0 .02\n# translation_delta_x y z\n0 0 .02\n'
                                '# scale\n1.01\n# rotation_xyz_degrees\n0 0 0\n'
                                '# scale_pivot_x y z\n' + ' '.join(map(str, origin)) + '\n')
        output = workspace / 'results'
        with patch.multiple(evaluate_dublin, DEFAULT_WORKSPACE=workspace,
                            DEFAULT_REGISTRATION=registration, DEFAULT_OUTPUT=output,
                            PRED_LINE_NAMES=('Line3D++_md',)):
            evaluate_dublin.main()
        summary = json.loads((output / 'Line3D++_md_metrics.json').read_text())
        assert summary['n_loaded'] == 3
        assert summary['fragmentation_num_lines'] == 2
        assert summary['roi_inset_xy_m'] == 50
        np.testing.assert_allclose(summary['median_endpoint_dist'], .121, atol=1e-6)
        np.testing.assert_allclose(summary['endpoint_distance_median_min_endpoint_dist_m'], .08565, atol=1e-6)
        data = np.load(output / 'Line3D++_md_endpoint_errors.npz')
        np.testing.assert_array_equal(data['line_ids'], [0, 1])
        for name in ['endpoint_boxplots.png', 'endpoint_boxplots.pdf', 'endpoint_boxplots_log.png']:
            assert (output / name).stat().st_size > 0
        with open(output / 'metrics.csv') as source:
            row = next(csv.DictReader(source))
        np.testing.assert_allclose(float(row['median_endpoint_dist']), .121, atol=1e-6)
        np.testing.assert_allclose(float(row['endpoint_distance_median_min_endpoint_dist_m']),
                                   .08565, atol=1e-6)


def test_roi_containment():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from evaluate_dublin import roi_line_mask
    low, high = np.array([0, 0, 0]), np.array([200, 200, 100])
    geometry = np.array([[[50, 50, 80], [150, 150, 90]],
                         [[49.999, 50, 80], [150, 150, 90]],
                         [[50, 50, 80], [150.001, 150, 90]]])
    np.testing.assert_array_equal(roi_line_mask(geometry, low, high), [1, 0, 0])
    try:
        roi_line_mask(geometry, low, high, inset=100)
    except ValueError:
        pass
    else:
        raise AssertionError('Empty ROI must fail')


if __name__ == '__main__':
    test_fixed_evaluation()
    test_roi_containment()
    print('PASS: complete fixed registration, endpoint metrics and surface CSV')
