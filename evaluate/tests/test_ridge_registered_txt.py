"""Common registration and candidate filtering agree with equivalent absolute OBJ."""
from pathlib import Path
import sys
import tempfile
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from evaluate import evaluate_ridge_dublin as ridge


def test_registered_txt_candidates():
    with tempfile.TemporaryDirectory() as directory:
        root=Path(directory);folder=root/'debug';folder.mkdir()
        (folder/'Line3D++.txt').write_text('1 0 0 0 1 0 0 0\n1 100 100 0 101 100 0 0\n')
        center=root/'center.txt';center.write_text('100 200 10\n')
        registration=root/'registration.txt'
        registration.write_text('1.5 1.75 4\n# translation_delta_x y z\n.5 -.25 1\n'
                                '# scale\n2\n# rotation_xyz_degrees\n0 0 90\n'
                                '# scale_pivot_x y z\n101 202 13\n')
        bounds=[(np.array([101,201,13]),np.array([102,204,15]))]
        starts,ends,total=ridge.read_registered_txt_candidates(folder,center,registration,bounds)
        assert total==2 and len(starts)==1
        np.testing.assert_allclose(starts,[[101.5,201.75,14]],atol=1e-10)
        np.testing.assert_allclose(ends,[[101.5,203.75,14]],atol=1e-10)
        obj=root/'lines.obj'
        obj.write_text('v 101.5 201.75 14\nv 101.5 203.75 14\nl 1 2\n'
                       'v -98.5 401.75 14\nv -98.5 403.75 14\nl 3 4\n')
        obj_starts,obj_ends,obj_total=ridge.read_candidate_obj_segments(obj,bounds)
        assert obj_total==total
        np.testing.assert_allclose(obj_starts,starts)
        np.testing.assert_allclose(obj_ends,ends)
        gt=[{'start':starts[0],'end':ends[0],'length':2.}]
        metrics,_=ridge.evaluate_method(gt,starts,ends)
        np.testing.assert_allclose(metrics['length_recall_percent'],100.)
        np.testing.assert_allclose(metrics['rc95_percent'],100.)


if __name__=='__main__':
    test_registered_txt_candidates()
    print('PASS: full similarity transform, candidate filtering, OBJ parity and ridge coverage')
