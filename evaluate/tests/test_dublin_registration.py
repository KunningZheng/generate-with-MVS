"""Run directly with the deeplsd Python, or collect with pytest."""
from pathlib import Path
import tempfile
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evaluate_dublin as registration
ORIGIN = np.array([315000.007, 233000.003, 10.])


def make_evaluator():
    # Fractional absolute coordinates catch quantization inside OBJ importers.
    with tempfile.NamedTemporaryFile(suffix='.obj', mode='w') as source:
        for vertex in [[0, -5, -5], [0, 5, -5], [0, 5, 5], [0, -5, 5]]:
            source.write('v ' + ' '.join(map(str, ORIGIN + vertex)) + '\n')
        source.write('f 1 2 3\nf 1 3 4\n')
        source.flush()
        return registration.LineEvaluator(source.name)


def test_local_distance_precision():
    evaluator = make_evaluator()
    points = ORIGIN + np.array([[.006, 0, 0], [.06, 0, 0], [.123, 0, 0]])
    np.testing.assert_allclose(evaluator.distances(points), [.006, .06, .123], atol=1e-6)
    lines = [{'geometry': points[[0, 1]], 'n_img_supports': 3}]
    values = list(registration.iter_line_distances(
        lines, evaluator, sample_step=.01, batch_points=4))
    np.testing.assert_allclose(values[0][3], [.006, .06], atol=1e-6)
    shifted = registration.transform_lines(lines, [-.006, 0, 0])
    np.testing.assert_allclose(
        evaluator.distances(shifted[0]['geometry']), [0, .054], atol=1e-6)


def test_min_endpoint_metric():
    evaluator = make_evaluator()
    lines = [
        {'geometry': ORIGIN + np.array([[.04, 0, 0], [.16, 1, 0]])},
        {'geometry': ORIGIN + np.array([[.09, 0, 0], [.11, 1, 0]])},
    ]
    _, _, endpoint_stats = evaluator.compute_metrics(lines, sample_step=.1)
    np.testing.assert_allclose(endpoint_stats[5], .1, atol=1e-6)
    np.testing.assert_allclose(
        evaluator.endpoint_distance_stats['median_min_endpoint_dist_m'], .065, atol=1e-6)
    evaluator.compute_metrics([], sample_step=.1)
    assert np.isnan(evaluator.endpoint_distance_stats['median_min_endpoint_dist_m'])


if __name__ == '__main__':
    test_local_distance_precision()
    test_min_endpoint_metric()
