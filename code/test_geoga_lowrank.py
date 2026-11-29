"""Checks of geoga_lowrank.py against brute-force computations.

Repository: https://github.com/profashsquared/whittle-geoga
Copyright (c) 2026 Ashkan Ashrafi. MIT License; see the LICENSE file.

Run:  python test_geoga_lowrank.py   (a few seconds)
"""

import numpy as np
from scipy.linalg import toeplitz

import geoga_lowrank as gl
import whittle_tools as wt

PHI = np.array([2.7607, -3.8106, 2.6535, -0.9238])     # AR(4) of Percival and Walden


def ar_sdf(f, theta):
    """AR(p) spectral density; theta = (log sigma2, phi_1, ..., phi_p)."""
    return wt.ar_psd(theta[1:], np.exp(theta[0]), 2 * np.pi * np.asarray(f))


def ar_acov(theta, n):
    return wt.ar_autocovariance(theta[1:], np.exp(theta[0]), n)


def exp_sdf(f, theta):
    """S(f) = a exp(-b |f|), the paper's running example; theta = (a, b)."""
    return theta[0] * np.exp(-theta[1] * np.abs(f))


def exp_dsdf(f, theta):
    e = np.exp(-theta[1] * np.abs(f))
    return np.array([e, -theta[0] * np.abs(f) * e])


def exact_nll(y, h):
    Sigma = toeplitz(h)
    return 0.5 * (np.linalg.slogdet(Sigma)[1] + y @ np.linalg.solve(Sigma, y)
                  + y.size * np.log(2 * np.pi))


def test_quadrature_matches_closed_forms():
    n = 700
    theta = np.r_[0.0, PHI]
    h = gl.acov_from_sdf(lambda f: ar_sdf(f, theta), n)
    ref = ar_acov(theta, n)
    assert np.max(np.abs(h - ref)) < 1e-9 * ref[0], np.max(np.abs(h - ref)) / ref[0]
    a, b = 10.0, 10.0                                   # rough point at f = 0
    k = np.arange(n)
    ref = 2 * a * (b - b * np.exp(-b / 2) * (-1.0) ** k) / (b * b + (2 * np.pi * k) ** 2)
    h = gl.acov_from_sdf(lambda f: exp_sdf(f, (a, b)), n, rough_points=(0.0,))
    assert np.max(np.abs(h - ref)) < 1e-12, np.max(np.abs(h - ref))


def test_matvec_matches_dense():
    n = 37
    theta = np.r_[0.3, 0.7, -0.2]
    h, S = ar_acov(theta, n), ar_sdf(gl.fourier_frequencies(n), theta)
    F = np.fft.fft(np.eye(n), axis=0) / np.sqrt(n)
    E = F @ toeplitz(h) @ F.conj().T - np.diag(S)
    X = np.random.default_rng(0).standard_normal((n, 5)) + 0j
    assert np.allclose(gl.WhittleCorrection(h, S).matvec(X), E @ X)
    assert np.allclose(E, E.conj().T)


def test_full_rank_is_exact():
    n = 60
    theta = np.r_[0.2, PHI]
    y = wt.simulate_ar(PHI, 1.0, n, np.random.default_rng(1))
    model = gl.LowRankWhittle(ar_sdf, n, rank=n, acov=ar_acov)
    assert abs(model.nll(theta, y) - exact_nll(y, ar_acov(theta, n))) < 1e-6


def test_small_rank_is_accurate_for_ar():
    """The correction of an AR(p) model has rank 2p, so rank 8 is exact for AR(4)."""
    n = 2000
    theta = np.r_[0.0, PHI]
    y = wt.simulate_ar(PHI, 1.0, n, np.random.default_rng(2))
    exact = exact_nll(y, ar_acov(theta, n))
    whittle = gl.LowRankWhittle(ar_sdf, n, rank=0, oversampling=0, acov=ar_acov)
    lowrank = gl.LowRankWhittle(ar_sdf, n, rank=8, acov=ar_acov)
    quadrature = gl.LowRankWhittle(ar_sdf, n, rank=8)       # autocovariance by quadrature
    assert abs(lowrank.nll(theta, y) - exact) < 1e-7 * abs(exact)
    assert abs(quadrature.nll(theta, y) - exact) < 1e-7 * abs(exact)
    assert abs(whittle.nll(theta, y) - exact) > 1e-3 * abs(exact)


def test_gradient_matches_finite_differences():
    n = 400
    theta = np.array([10.0, 10.0])
    h = gl.acov_from_sdf(lambda f: exp_sdf(f, theta), n, rough_points=(0.0,))
    y = np.linalg.cholesky(toeplitz(h)) @ np.random.default_rng(3).standard_normal(n)
    model = gl.LowRankWhittle(exp_sdf, n, rank=60, dsdf=exp_dsdf, rough_points=(0.0,))
    value, grad = model.nll_and_grad(theta, y)

    def exact(t):
        return exact_nll(y, gl.acov_from_sdf(lambda f: exp_sdf(f, t), n, rough_points=(0.0,)))

    assert abs(value - exact(theta)) < 1e-6 * abs(value)
    for j in range(2):
        step = np.zeros(2)
        step[j] = 1e-4
        fd = (exact(theta + step) - exact(theta - step)) / 2e-4
        assert abs(grad[j] - fd) < 1e-4 * max(1.0, abs(fd)), (j, grad[j], fd)


def test_fit_recovers_exact_mle():
    n = 512
    y = wt.simulate_ar(PHI, 1.0, n, np.random.default_rng(4))
    start = np.r_[0.0, PHI] + 0.01
    fitted = gl.LowRankWhittle(ar_sdf, n, rank=8, acov=ar_acov).fit(y, start)
    full = gl.LowRankWhittle(ar_sdf, n, rank=n, acov=ar_acov).fit(y, start)
    assert np.max(np.abs(fitted.x - full.x)) < 1e-3, np.max(np.abs(fitted.x - full.x))


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("passed", name)
