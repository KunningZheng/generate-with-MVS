"""Dublin ridge registration supports both TXT naming conventions."""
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
        (folder/'Line3D++.txt').rename(folder/'Line3D++__W_FULL__vis_3.txt')
        all_starts,all_ends,count=ridge.read_registered_txt_candidates(
            folder,center,registration,None)
        assert count==len(all_starts)==2
        np.testing.assert_allclose(all_starts[:1],starts)
        np.testing.assert_allclose(all_ends[:1],ends)
        gt=[{'start':starts[0],'end':ends[0],'length':2.}]
        metrics,_=ridge.evaluate_method(gt,starts,ends)
        np.testing.assert_allclose(metrics['length_recall_percent'],100.)
        np.testing.assert_allclose(metrics['rc95_percent'],100.)


if __name__=='__main__':
    test_registered_txt_candidates()
    print('PASS: full similarity transform, candidate filtering, baseline TXT and ridge coverage')
