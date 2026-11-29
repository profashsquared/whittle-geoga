"""Autoregressive (AR) model helpers used by the tests and examples.

AR(p) model: x_t = sum_{i=1}^p phi_i x_{t-i} + e_t, with e_t ~ N(0, sigma2), so that
    S(w) = sigma2 / |1 - sum_i phi_i exp(-j i w)|^2,   w in radians per sample.

Repository: https://github.com/profashsquared/whittle-geoga
Copyright (c) 2026 Ashkan Ashrafi. MIT License; see the LICENSE file.
"""

import numpy as np
from scipy.signal import lfilter, lfiltic


def ar_transfer_sq(phi, omega):
    """|1 - sum_i phi_i exp(-j i w)|^2 evaluated at the frequencies omega."""
    phi = np.atleast_1d(np.asarray(phi, dtype=float))
    lags = np.arange(1, phi.size + 1)
    a = 1 - np.exp(-1j * np.outer(omega, lags)) @ phi
    return np.abs(a) ** 2


def ar_psd(phi, sigma2, omega):
    """Spectral density S(w) of an AR(p) model."""
    return sigma2 / ar_transfer_sq(phi, omega)


def ar_autocovariance(phi, sigma2, nlags):
    """Exact autocovariances gamma(0), ..., gamma(nlags - 1) of an AR(p) model.

    gamma(0..p) solve gamma(h) - sum_i phi_i gamma(|h - i|) = sigma2 [h = 0];
    later lags follow the AR recursion gamma(h) = sum_i phi_i gamma(h - i).
    """
    phi = np.atleast_1d(np.asarray(phi, dtype=float))
    p = phi.size
    system = np.eye(p + 1)
    for h in range(p + 1):
        for i in range(1, p + 1):
            system[h, abs(h - i)] -= phi[i - 1]
    rhs = np.zeros(p + 1)
    rhs[0] = sigma2
    head = np.linalg.solve(system, rhs)
    total = max(nlags, p + 1)
    if total == p + 1:
        return head[:nlags]
    a = np.r_[1.0, -phi]
    zi = lfiltic([1.0], a, y=head[::-1][:p])
    tail, _ = lfilter([1.0], a, np.zeros(total - p - 1), zi=zi)
    return np.r_[head, tail][:nlags]


def simulate_ar(phi, sigma2, n, rng):
    """Exact draw of x_0, ..., x_{n-1} from a stationary Gaussian AR(p) model.

    The first p values come from their stationary distribution, so no
    burn-in is needed.
    """
    phi = np.atleast_1d(np.asarray(phi, dtype=float))
    p = phi.size
    gamma = ar_autocovariance(phi, sigma2, p)
    lags = np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    start = np.linalg.cholesky(gamma[lags]) @ rng.standard_normal(p)
    a = np.r_[1.0, -phi]
    zi = lfiltic([1.0], a, y=start[::-1])
    noise = np.sqrt(sigma2) * rng.standard_normal(n - p)
    rest, _ = lfilter([1.0], a, noise, zi=zi)
    return np.r_[start, rest]
