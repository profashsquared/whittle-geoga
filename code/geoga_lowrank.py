"""Low-rank corrected Whittle likelihood of Geoga.

Reference:
    C. J. Geoga, "Fast machine-precision spectral likelihoods for stationary time
    series," SIAM J. Sci. Comput., vol. 47, no. 1, pp. A472-A496, 2025.
    Section and equation numbers below refer to the arXiv version 2404.16583v3.

The method approximates the covariance matrix of the DFT coefficients of a
stationary record,

    F Sigma F^H  ~  D + U V^H,

where F is the unitary DFT matrix, Sigma is the Toeplitz covariance matrix of the
record, D is diagonal with the spectral density at the Fourier frequencies, and
U V^H is a low-rank approximation of the "Whittle correction" E = F Sigma F^H - D.
The Whittle likelihood keeps only D. With the correction, the Gaussian
log-likelihood is evaluated to high accuracy in O(n log n) operations.

What is implemented:
    * Sec. 2:   autocovariances from the spectral density by panel Gauss-Legendre
                quadrature (the quadrature rule of the NUFFT variant, with a direct
                sum in place of the NUFFT, so this step costs O(n^2));
    * Eq. (4.1): the action of E on vectors by circulant embedding, four FFTs each;
    * Alg. 4.1:  the randomized assembly of U and V;
    * Eq. (4.2): the log-likelihood by the matrix determinant lemma and the
                Sherman-Morrison-Woodbury formula;
    * Eq. (4.4): the gradient. The trace is computed exactly from the two low-rank
                forms with small matrices, without the re-compression of Alg. 4.2.

What is not implemented: the asymptotic-expansion evaluation of high-lag
autocovariances (Sec. 2), the symmetric factorization (4.7), and the Fisher
information matrices.

Conventions. Frequencies f are in cycles per sample, in [-1/2, 1/2]. The spectral
density S(f) = sum_k h_k exp(-2 pi i f k) is real and even (real-valued series), so
h_k = int_{-1/2}^{1/2} S(f) cos(2 pi k f) df. S must be finite and positive at every
Fourier frequency, including f = 0. The record is taken to have mean zero.

The guide Geoga_Lowrank_Guide.pdf in the repository states the equations and
works through examples.

Repository: https://github.com/profashsquared/whittle-geoga
Copyright (c) 2026 Ashkan Ashrafi. MIT License; see the LICENSE file.
"""

import numpy as np
from scipy.optimize import minimize

_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(16)


# ---------------------------------------------------------------------------
# Sec. 2: autocovariances from the spectral density
# ---------------------------------------------------------------------------


def fourier_frequencies(n):
    """Fourier frequencies j / n, j = 0, ..., n - 1, folded into [-1/2, 1/2]."""
    f = np.arange(n) / n
    return f - np.round(f)


def acov_from_sdf(sdf, n, rough_points=(), subpanels_per_cycle=1.0, block=2_000_000):
    """h_0, ..., h_{n-1} with h_k = 2 int_0^{1/2} S(f) cos(2 pi k f) df.

    sdf           callable, S evaluated at an array of frequencies in [0, 1/2].
                  It may return an array with leading dimensions (for example one
                  row per partial derivative); the last axis follows the frequencies.
    rough_points  frequencies where S is continuous but not smooth, or jumps.
                  The domain is split there, as the paper recommends.

    Each panel is divided into subpanels no wider than one period of the highest
    lag, with a 16-point Gauss-Legendre rule on each, so that every integrand
    S(f) cos(2 pi k f) is resolved. The sums over the nodes are formed directly,
    which costs O(n^2); the paper uses a nonuniform FFT here to reach O(n log n).
    """
    breaks = sorted({0.0, 0.5} | {abs(float(r)) for r in rough_points if 0 < abs(r) < 0.5})
    nodes, weights = [], []
    for a, b in zip(breaks[:-1], breaks[1:]):
        m = int(np.ceil((b - a) * n * subpanels_per_cycle)) + 1
        edges = np.linspace(a, b, m + 1)
        half = 0.5 * np.diff(edges)
        mid = 0.5 * (edges[1:] + edges[:-1])
        nodes.append((mid[:, None] + half[:, None] * _GL_NODES).ravel())
        weights.append((half[:, None] * _GL_WEIGHTS).ravel())
    nodes = np.concatenate(nodes)
    g = 2 * np.concatenate(weights) * np.asarray(sdf(nodes), dtype=float)
    h = np.empty(g.shape[:-1] + (n,))
    step = max(1, block // nodes.size)
    for start in range(0, n, step):
        k = np.arange(start, min(n, start + step))
        h[..., k] = g @ np.cos(2 * np.pi * np.outer(nodes, k))
    return h


# ---------------------------------------------------------------------------
# Eq. (4.1) and Alg. 4.1: the Whittle correction and its low-rank form
# ---------------------------------------------------------------------------


class WhittleCorrection:
    """E = F Sigma F^H - D for a symmetric Toeplitz Sigma with first column h.

    F is the unitary DFT matrix with rows ordered as numpy.fft.fft, and
    D = diag(S) with S the spectral density at fourier_frequencies(n).
    """

    def __init__(self, h, S):
        h = np.asarray(h, dtype=float)
        self.n = h.size
        self.S = np.asarray(S, dtype=float)
        # Circulant embedding: [h_0, ..., h_{n-1}, h_{n-1}, ..., h_1] is the first
        # column of a circulant matrix of order 2n - 1 whose leading n x n block is Sigma.
        self._eig = np.fft.fft(np.r_[h, h[:0:-1]])

    def toeplitz_matvec(self, W):
        """Sigma W, column by column, with two FFTs of length 2n - 1."""
        padded = np.zeros((2 * self.n - 1,) + W.shape[1:], dtype=complex)
        padded[:self.n] = W
        return np.fft.ifft(self._eig.reshape((-1,) + (1,) * (W.ndim - 1))
                           * np.fft.fft(padded, axis=0), axis=0)[:self.n]

    def matvec(self, X):
        """E X, Eq. (4.1): four FFTs per column."""
        X = np.asarray(X, dtype=complex)
        root = np.sqrt(self.n)
        W = np.fft.ifft(X, axis=0) * root                      # F^H X
        FSW = np.fft.fft(self.toeplitz_matvec(W), axis=0) / root
        return FSW - self.S.reshape((-1,) + (1,) * (X.ndim - 1)) * X

    def low_rank(self, sketch):
        """Alg. 4.1: U = Q from E Omega = Q R, and V = E Q, so that E ~ U V^H."""
        Q, _ = np.linalg.qr(self.matvec(sketch))
        return Q, self.matvec(Q)


class LowRankCovariance:
    """D + U V^H with D = diag(S); inverse and log-determinant as in Sec. 4.1."""

    def __init__(self, S, U, V):
        self.S, self.U, self.V = S, U, V
        self.DiU = U / S[:, None]                              # D^{-1} U
        self.M = np.eye(U.shape[1]) + V.conj().T @ self.DiU    # I + V^H D^{-1} U
        sign, logabs = np.linalg.slogdet(self.M)
        # det(D + U V^H) is real and positive for a valid approximation
        self.valid = bool(np.all(S > 0) and np.isfinite(logabs) and np.real(sign) > 0)
        self.logdet = float(np.sum(np.log(S)) + logabs) if self.valid else np.inf

    def solve(self, B):
        """(D + U V^H)^{-1} B by the Sherman-Morrison-Woodbury formula."""
        DiB = B / self.S.reshape((-1,) + (1,) * (B.ndim - 1))
        return DiB - self.DiU @ np.linalg.solve(self.M, self.V.conj().T @ DiB)


# ---------------------------------------------------------------------------
# The likelihood for a parametric spectral density
# ---------------------------------------------------------------------------


class LowRankWhittle:
    """Low-rank corrected Whittle likelihood for records of length n.

    sdf(f, theta)    spectral density at frequencies f (cycles per sample).
    rank             rank r of the correction; r + oversampling sketch columns are used.
    acov(theta, n)   optional autocovariances h_0..h_{n-1}. If omitted they are
                     computed from sdf by quadrature (acov_from_sdf).
    dsdf(f, theta)   optional partial derivatives of sdf, shape (len(theta), len(f)),
                     needed for gradients.
    dacov(theta, n)  optional partial derivatives of acov, shape (len(theta), n).
    rough_points     frequencies where sdf is not smooth, for the quadrature.

    The sketching matrix is drawn once, so the likelihood is a deterministic and
    smooth function of theta.
    """

    def __init__(self, sdf, n, rank, oversampling=5, acov=None, dsdf=None, dacov=None,
                 rough_points=(), seed=0):
        self.sdf, self.acov, self.dsdf, self.dacov = sdf, acov, dsdf, dacov
        self.n = int(n)
        self.rough_points = tuple(rough_points)
        self.freqs = fourier_frequencies(self.n)
        columns = min(self.n, int(rank) + int(oversampling))
        self.sketch = np.random.default_rng(seed).standard_normal((self.n, columns))

    def transform(self, y):
        """DFT coefficients F y."""
        y = np.asarray(y, dtype=float)
        if y.size != self.n:
            raise ValueError(f"record has {y.size} samples, expected {self.n}")
        return np.fft.fft(y) / np.sqrt(self.n)

    def _acov(self, theta):
        if self.acov is not None:
            return np.asarray(self.acov(theta, self.n), dtype=float)
        return acov_from_sdf(lambda f: self.sdf(f, theta), self.n, self.rough_points)

    def _dacov(self, theta):
        if self.dacov is not None:
            return np.asarray(self.dacov(theta, self.n), dtype=float)
        return acov_from_sdf(lambda f: self.dsdf(f, theta), self.n, self.rough_points)

    def covariance(self, theta):
        """The approximation D + U V^H of F Sigma_theta F^H."""
        S = np.asarray(self.sdf(self.freqs, theta), dtype=float)
        U, V = WhittleCorrection(self._acov(theta), S).low_rank(self.sketch)
        return LowRankCovariance(S, U, V)

    def nll(self, theta, y):
        """Negative log-likelihood, Eq. (4.2) with the constant (n/2) log(2 pi) added."""
        return self._nll(theta, self.transform(y))

    def _nll(self, theta, z):
        cov = self.covariance(theta)
        if not cov.valid:
            return np.inf
        quad = np.real(z.conj() @ cov.solve(z))
        if quad <= 0:
            return np.inf
        return 0.5 * (cov.logdet + quad + self.n * np.log(2 * np.pi))

    def nll_and_grad(self, theta, y):
        """Negative log-likelihood and its gradient, Eq. (4.4).

        Each partial derivative of F Sigma F^H is approximated by its own low-rank
        form D_j + U_j V_j^H. The gradient is therefore that of the exact
        likelihood up to the accuracy of the approximations. It is not the exact
        derivative of nll(), which matters only when the rank is too small.
        """
        if self.dsdf is None:
            raise ValueError("dsdf is required for gradients")
        z = self.transform(y)
        cov = self.covariance(theta)
        if not cov.valid:
            return np.inf, np.full(len(theta), np.nan)
        a = cov.solve(z)                                        # Sigma~^{-1} z
        value = 0.5 * (cov.logdet + np.real(z.conj() @ a) + self.n * np.log(2 * np.pi))
        dS = np.asarray(self.dsdf(self.freqs, theta), dtype=float)
        dh = self._dacov(theta)
        Minv = np.linalg.inv(cov.M)
        VhDi = cov.V.conj().T / cov.S[None, :]                  # V^H D^{-1}
        grad = np.empty(len(theta))
        for j in range(len(theta)):
            Uj, Vj = WhittleCorrection(dh[j], dS[j]).low_rank(self.sketch)
            # tr[(D + U V^H)^{-1} (D_j + U_j V_j^H)], all four terms exactly
            trace = (np.sum(dS[j] / cov.S)
                     + np.trace(Vj.conj().T @ (Uj / cov.S[:, None]))
                     - np.trace(Minv @ (VhDi @ (dS[j][:, None] * cov.DiU)))
                     - np.trace(Minv @ (VhDi @ Uj) @ (Vj.conj().T @ cov.DiU)))
            # z^H Sigma~^{-1} (D_j + U_j V_j^H) Sigma~^{-1} z
            middle = dS[j] * a + Uj @ (Vj.conj().T @ a)
            quad = z.conj() @ cov.solve(middle)
            grad[j] = 0.5 * np.real(trace - quad)
        return value, grad

    def fit(self, y, theta0, bounds=None, use_gradient=False):
        """Maximize the likelihood from the starting value theta0 with L-BFGS-B.

        With use_gradient=False the optimizer uses finite differences of nll(),
        which is consistent at any rank. Returns the scipy OptimizeResult.
        """
        z = self.transform(y)
        if use_gradient:
            def objective(theta):
                value, grad = self.nll_and_grad(theta, y)
                return (value, grad) if np.isfinite(value) else (1e12, np.zeros(len(theta)))
            return minimize(objective, np.asarray(theta0, dtype=float), jac=True,
                            method="L-BFGS-B", bounds=bounds)

        def objective(theta):
            with np.errstate(all="ignore"):
                value = self._nll(theta, z)
            return value if np.isfinite(value) else 1e12
        return minimize(objective, np.asarray(theta0, dtype=float), method="L-BFGS-B",
                        bounds=bounds)
