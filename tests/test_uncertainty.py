import numpy as np

from amr.uncertainty import (case_bootstrap, conformal_pvalues, conformal_sets, conformal_thresholds, coverage_at_error, decompose,
                             fit_cal_split, risk_coverage)


def test_identical_members_have_no_epistemic_uncertainty():
    p = np.random.default_rng(0).uniform(0, 1, 50)
    _, total, aleatoric, epistemic = decompose(np.tile(p, (5, 1)))
    assert np.allclose(epistemic, 0, atol=1e-9)
    assert np.allclose(total, aleatoric)


def test_decomposition_nonnegative_and_additive():
    P = np.random.default_rng(1).uniform(0, 1, (7, 200))
    _, total, aleatoric, epistemic = decompose(P)
    assert (aleatoric >= 0).all() and (epistemic >= 0).all()
    assert np.allclose(aleatoric + epistemic, total)
    # members that disagree completely: aleatoric 0, all uncertainty epistemic
    _, t, a, e = decompose(np.array([[0.0], [1.0]]))
    assert a[0] < 1e-6 and np.isclose(e[0], np.log(2), atol=1e-6)


def test_case_bootstrap_keeps_cases_whole():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(100), rng.integers(1, 5, 100))
    idx = case_bootstrap(groups, rng)
    counts = {g: (groups == g).sum() for g in np.unique(groups)}
    drawn = np.unique(groups[idx], return_counts=True)
    for g, c in zip(*drawn):
        assert c % counts[g] == 0          # each draw brings all spectra of the case
    assert len(np.unique(groups[idx])) < 100  # with replacement: some cases are missing


def test_fit_cal_split_shares_no_case():
    rng = np.random.default_rng(0)
    groups = rng.integers(0, 200, 1000)
    y = rng.integers(0, 2, 1000)
    fit, cal = fit_cal_split(y, groups)
    assert set(groups[fit]).isdisjoint(groups[cal])
    assert len(fit) + len(cal) == 1000
    assert 0.1 < len(cal) / 1000 < 0.3


def test_conformal_covers_each_class():
    rng = np.random.default_rng(0)
    n = 20000
    y = (rng.uniform(size=n) < 0.2).astype(int)
    p = np.clip(0.2 + 0.5 * y + rng.normal(0, 0.2, n), 0, 1)  # noisy, exchangeable scores
    cal, test = np.arange(n) < n // 2, np.arange(n) >= n // 2
    q = conformal_thresholds(y[cal], p[cal], alpha=0.05)
    in_S, in_R = conformal_sets(p[test], q)
    yt = y[test]
    assert in_R[yt == 1].mean() >= 0.94
    assert in_S[yt == 0].mean() >= 0.94


def test_coverage_at_error():
    y = np.array([0, 0, 1, 1, 0, 1, 0, 0])
    assert coverage_at_error(np.ones(len(y)), np.arange(len(y)), 0.05) == 1.0   # perfect model
    correct = np.array([1, 1, 1, 1, 0, 0, 1, 0], float)
    conf = np.arange(8, 0, -1).astype(float)                                     # mistakes are least confident
    assert coverage_at_error(correct, conf, 0.05) == 0.5
    assert coverage_at_error(correct, conf, 0.0) == 0.5
    assert coverage_at_error(correct, conf, 0.2) >= coverage_at_error(correct, conf, 0.05)


def test_risk_coverage_ties_cut_together():
    correct = np.array([1, 0, 1, 1], float)
    conf = np.array([1, 1, 0, 0], float)   # two tie groups
    cov, risk, full = risk_coverage(correct, conf)
    assert np.allclose(cov, [0.5, 1.0])
    assert np.allclose(risk, [0.5, 0.25])
    assert np.allclose(full, [0.5, 0.5, 0.25, 0.25])


def test_conformal_pvalues_match_sets():
    rng = np.random.default_rng(1)
    y = (rng.uniform(size=4000) < 0.3).astype(int)
    p = np.clip(0.3 + 0.4 * y + rng.normal(0, 0.25, 4000), 0, 1)
    yc, pc, pt = y[:2000], p[:2000], p[2000:]
    q = conformal_thresholds(yc, pc, alpha=0.05)
    in_S, in_R = conformal_sets(pt, q)
    pv_S, pv_R = conformal_pvalues(yc, pc, pt)
    assert (in_S == (pv_S > 0.05)).mean() > 0.995
    assert (in_R == (pv_R > 0.05)).mean() > 0.995
