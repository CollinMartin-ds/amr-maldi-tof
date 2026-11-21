import numpy as np

from amr.splits import group_split


def test_no_group_leakage():
    rng = np.random.default_rng(0)
    groups = rng.integers(0, 100, 1000)      # ~10 spectra per patient
    y = rng.integers(0, 2, 1000)
    tr, te = group_split(y, groups, test_size=0.2, seed=1)
    assert set(groups[tr]).isdisjoint(groups[te])
    assert len(tr) + len(te) == 1000
