# whittle-geoga

A Python implementation of the low-rank corrected Whittle likelihood of Geoga for
stationary Gaussian time series.

> C. J. Geoga, "Fast machine-precision spectral likelihoods for stationary time
> series," *SIAM J. Sci. Comput.*, vol. 47, no. 1, pp. A472–A496, 2025.
> arXiv:2404.16583.

The Whittle likelihood treats the DFT coefficients of a record as independent, with
variances given by the spectral density. The method of Geoga adds a low-rank
correction to that diagonal approximation. With a small rank, the corrected
likelihood agrees with the exact Gaussian likelihood to many digits, at a cost that
grows almost linearly with the record length.

This repository is an independent implementation written from the paper. It is not
the author's reference code, which is the Julia package
[SpectralEstimators.jl](https://github.com/cgeoga/SpectralEstimators.jl).

## Contents

| File | Purpose |
|---|---|
| `Geoga_Lowrank_Guide.pdf` | Guide: the equations the code evaluates, how to define a model, and six worked examples |
| `code/geoga_lowrank.py` | The implementation |
| `code/test_geoga_lowrank.py` | Checks each part against a brute-force computation |
| `code/geoga_examples.py` | The six examples of the guide; its output supplies every number quoted there |
| `code/whittle_tools.py` | Autoregressive model helpers used by the tests and examples |

## Requirements

Python 3.10 or later with NumPy and SciPy (tested with Python 3.12, NumPy 2.1 and
SciPy 1.14).

```bash
pip install -r requirements.txt
```

## Quick start

Run from the `code` folder. A model is one function for the spectral density
`S(f)`, with `f` in cycles per sample.

```python
import numpy as np
import geoga_lowrank as gl

def sdf(f, theta):                       # S(f) = a exp(-b |f|), theta = (a, b)
    a, b = theta
    return a * np.exp(-b * np.abs(f))

model = gl.LowRankWhittle(sdf, n=len(y), rank=32, rough_points=(0.0,))
value = model.nll(np.array([10.0, 10.0]), y)             # negative log-likelihood
result = model.fit(y, theta0=[8.0, 12.0],
                   bounds=[(1e-6, None), (1e-6, None)])  # estimate is result.x
```

`rough_points` lists the frequencies where the density has a kink or a jump. If the
autocovariance has a formula, pass it as `acov=` and the numerical integration is
skipped. Passing `dsdf=` enables gradients. The guide explains every argument.

## Running the tests and examples

```bash
cd code
python test_geoga_lowrank.py     # a few seconds
python geoga_examples.py         # about 10 seconds
```

The examples use fixed random seeds, so the output matches the numbers in the guide.
The one run time printed in Example 5 depends on the machine.

## What is implemented

- Autocovariances from the spectral density by panel Gauss–Legendre quadrature.
- The action of the Whittle correction on vectors by circulant embedding.
- The randomized low-rank assembly (Algorithm 4.1 of the paper).
- The log-likelihood by the matrix determinant lemma and the
  Sherman–Morrison–Woodbury formula.
- The gradient, with the trace computed exactly from small matrices.
- A fitting routine based on L-BFGS-B.

## Limits

- The rank that a model needs is not known in advance. Double it until the estimate
  stops changing. Densities with many rough points and highly oscillatory densities
  need a large rank.
- A density with a pole at zero frequency, as in long-memory models, is not supported.
- The quadrature step costs O(N²) operations. The paper reaches O(N log N) with a
  nonuniform FFT or with asymptotic expansions, and neither is implemented here. For
  long records, supply the autocovariance.
- The symmetric factorization and the Fisher information matrices of the paper are
  not implemented.
- The record is assumed to have mean zero.

## License

MIT. See the `LICENSE` file.

## Author

Ashkan Ashrafi, Department of Electrical and Computer Engineering, San Diego State
University.
