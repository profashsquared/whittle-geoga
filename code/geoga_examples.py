"""Worked examples for geoga_lowrank.py. Every number in the guide
../Geoga_Lowrank_Guide.pdf comes from the output of this script.

Repository: https://github.com/profashsquared/whittle-geoga
Copyright (c) 2026 Ashkan Ashrafi. MIT License; see the LICENSE file.

Run:  python geoga_examples.py   (about 10 seconds)
"""

import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve, toeplitz
from scipy.optimize import minimize

import geoga_lowrank as gl
import whittle_tools as wt


# --- the model used in Examples 1 to 4: S(f) = a exp(-b |f|) -----------------

def sdf(f, theta):
    a, b = theta
    return a * np.exp(-b * np.abs(f))


def dsdf(f, theta):
    a, b = theta
    e = np.exp(-b * np.abs(f))
    return np.array([e, -a * np.abs(f) * e])


def acov(theta, n):
    a, b = theta
    k = np.arange(n)
    return 2 * a * b * (1 - (-1.0) ** k * np.exp(-b / 2)) / (b ** 2 + (2 * np.pi * k) ** 2)


def exact_nll(theta, y):
    c = cho_factor(toeplitz(acov(theta, y.size)), lower=True)
    return 0.5 * (2 * np.sum(np.log(np.diag(c[0]))) + y @ cho_solve(c, y)
                  + y.size * np.log(2 * np.pi))


def main():
    n = 1000
    truth = np.array([10.0, 10.0])
    rng = np.random.default_rng(2026)
    y = np.linalg.cholesky(toeplitz(acov(truth, n))) @ rng.standard_normal(n)

    print("Example 1: likelihood value at the true parameter, n = 1000")
    exact = exact_nll(truth, y)
    print(f"  exact negative log-likelihood        {exact:.6f}")
    h_quad = gl.acov_from_sdf(lambda f: sdf(f, truth), n, rough_points=(0.0,))
    print(f"  largest quadrature error in h_k       {np.max(np.abs(h_quad - acov(truth, n))):.1e}")
    whittle = gl.LowRankWhittle(sdf, n, rank=0, oversampling=0, rough_points=(0.0,))
    print(f"  rank   0 (Whittle)  value {whittle.nll(truth, y):.6f}  error {abs(whittle.nll(truth, y) - exact):.1e}")
    for rank in (2, 8, 32, 64):
        model = gl.LowRankWhittle(sdf, n, rank=rank, rough_points=(0.0,))
        value = model.nll(truth, y)
        print(f"  rank {rank:3d}            value {value:.6f}  error {abs(value - exact):.1e}")

    print("\nExample 2: estimation, start (8, 12)")
    bounds = [(1e-6, None), (1e-6, None)]
    model = gl.LowRankWhittle(sdf, n, rank=32, rough_points=(0.0,))
    fitted = model.fit(y, [8.0, 12.0], bounds=bounds)
    ml = minimize(exact_nll, [8.0, 12.0], args=(y,), method="L-BFGS-B", bounds=bounds)
    wh = whittle.fit(y, [8.0, 12.0], bounds=bounds)
    print(f"  exact ML              a = {ml.x[0]:.4f}  b = {ml.x[1]:.4f}")
    print(f"  low rank, rank 32     a = {fitted.x[0]:.4f}  b = {fitted.x[1]:.4f}")
    print(f"  Whittle (rank 0)      a = {wh.x[0]:.4f}  b = {wh.x[1]:.4f}")

    print("\nExample 3: gradient at the true parameter, rank 64")
    model = gl.LowRankWhittle(sdf, n, rank=64, dsdf=dsdf, rough_points=(0.0,))
    value, grad = model.nll_and_grad(truth, y)
    fd = []
    for j in range(2):
        step = np.zeros(2)
        step[j] = 1e-4
        fd.append((exact_nll(truth + step, y) - exact_nll(truth - step, y)) / 2e-4)
    print(f"  gradient from the code       ({grad[0]:.5f}, {grad[1]:.5f})")
    print(f"  finite differences, exact    ({fd[0]:.5f}, {fd[1]:.5f})")

    print("\nExample 4: choosing the rank by doubling")
    for rank in (2, 4, 8, 16, 32, 64):
        res = gl.LowRankWhittle(sdf, n, rank=rank, rough_points=(0.0,)).fit(y, [8.0, 12.0], bounds=bounds)
        print(f"  rank {rank:3d}   a = {res.x[0]:.4f}  b = {res.x[1]:.4f}")

    print("\nExample 5: AR(4) with a closed-form autocovariance, n = 100000")
    phi = np.array([2.7607, -3.8106, 2.6535, -0.9238])

    def ar_sdf(f, theta):
        return wt.ar_psd(theta[1:], theta[0], 2 * np.pi * np.asarray(f))

    def ar_acov(theta, m):
        return wt.ar_autocovariance(theta[1:], theta[0], m)

    m = 100_000
    theta = np.r_[1.0, phi]
    x = wt.simulate_ar(phi, 1.0, m, np.random.default_rng(7))
    # exact AR(p) likelihood: stationary density of the first p samples, then innovations
    p = phi.size
    lags = np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    G = ar_acov(theta, p)[lags]
    e = x[p:] - sum(phi[i] * x[p - 1 - i:m - 1 - i] for i in range(p))
    exact_ar = 0.5 * (np.linalg.slogdet(G)[1] + x[:p] @ np.linalg.solve(G, x[:p])
                      + e @ e + m * np.log(2 * np.pi))
    start = time.perf_counter()
    value = gl.LowRankWhittle(ar_sdf, m, rank=8, acov=ar_acov).nll(theta, x)
    elapsed = time.perf_counter() - start
    plain = gl.LowRankWhittle(ar_sdf, m, rank=0, oversampling=0, acov=ar_acov).nll(theta, x)
    print(f"  exact                 {exact_ar:.4f}")
    print(f"  low rank, rank 8      {value:.4f}   error {abs(value - exact_ar):.1e}   ({elapsed:.2f} s)")
    print(f"  Whittle (rank 0)      {plain:.4f}   error {abs(plain - exact_ar):.1e}")

    print("\nExample 6: Matern covariance, smoothness 3/2, range 10, n = 1000")
    rho = 10.0

    def matern_acov(theta, mm):
        a = np.sqrt(3) * np.arange(mm) / theta[1]
        return theta[0] * (1 + a) * np.exp(-a)

    lags_all = np.arange(1, 4000)

    def matern_sdf(f, theta):
        """Density of the sampled process: the sum over lags, which includes aliasing."""
        h = matern_acov(theta, 4000)
        return h[0] + 2 * np.cos(2 * np.pi * np.outer(np.atleast_1d(f), lags_all)) @ h[1:]

    def continuous_sdf(f, theta):
        """Continuous-time Matern density at |f| <= 1/2, without aliasing (wrong here)."""
        c = np.sqrt(3) / theta[1]
        return theta[0] * 4 * c ** 3 / (c ** 2 + (2 * np.pi * np.asarray(f)) ** 2) ** 2

    theta = np.array([1.0, rho])
    h = matern_acov(theta, n)
    c = cho_factor(toeplitz(h), lower=True)
    z = np.tril(c[0]) @ np.random.default_rng(11).standard_normal(n)
    exact_m = 0.5 * (2 * np.sum(np.log(np.diag(c[0]))) + z @ cho_solve(c, z) + n * np.log(2 * np.pi))
    good = gl.LowRankWhittle(matern_sdf, n, rank=8, acov=matern_acov).nll(theta, z)
    bad = gl.LowRankWhittle(continuous_sdf, n, rank=8, acov=matern_acov).nll(theta, z)
    f = gl.fourier_frequencies(n)
    print(f"  exact                              {exact_m:.4f}")
    print(f"  rank 8, aliased density            {good:.4f}   error {abs(good - exact_m):.1e}")
    print(f"  rank 8, continuous-time density    {bad:.4f}   error {abs(bad - exact_m):.1e}")
    print(f"  ratio aliased / continuous density at f = 1/2:  "
          f"{matern_sdf(0.5, theta)[0] / continuous_sdf(0.5, theta):.2f}")


if __name__ == "__main__":
    main()
