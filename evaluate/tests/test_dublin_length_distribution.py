"""Length weighting, exact bin boundaries and full-length denominator."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from plot_dublin_error_boxplots import distance_bin_totals


def test_length_bins():
    values=np.array([0.,5.,10.,50.,60.])
    lengths=np.array([2.,3.,7.,11.,13.])
    bins,cumulative,total,_=distance_bin_totals(values,lengths,np.arange(0,55,5))
    np.testing.assert_allclose(bins,[5,7,0,0,0,0,0,0,0,11])
    assert total==36
    np.testing.assert_allclose(cumulative[-1]/total,23/36)
    assert bins.sum()+lengths[values>50].sum()==total
    # Unit weights reduce to the original count statistic.
    bins,cumulative,total,_=distance_bin_totals(values,np.ones(5),np.arange(0,55,5))
    assert bins[0]==2 and bins[-1]==1 and cumulative[-1]==4 and total==5
    for bad in [np.zeros(5),np.array([1,1,-1,1,1]),np.array([1,1,np.nan,1,1])]:
        try:
            distance_bin_totals(values,bad,np.arange(0,55,5))
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid weights must fail')


if __name__=='__main__':
    test_length_bins()
    print('PASS: length-weighted bins, 0/5/50cm boundaries, >50cm denominator and unit weights')
