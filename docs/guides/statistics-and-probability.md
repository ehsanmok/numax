---
title: Statistics and probability
section: Use-Case Guides
order: 5
summary: Descriptive statistics, 13-method quantiles, whole-tensor distributions, Compensated precision recovery, KDE, hypothesis tests, and bit-identical CPU/GPU Philox RNG.
---

# Statistics and probability

`numax.stats` combines NumPy's reduction, quantile, histogram, and correlation surface with SciPy's distributions, density estimators, hypothesis tests, resampling procedures, and counter-based Philox random number generation on host and device.

## Descriptive statistics, quantiles, and histograms

- **Reductions:** `sum`, `prod`, `mean`, `average`, `median`, `mode`, `variance`, `stddev`, `min`, `max`, `argmin`, `argmax`, `ptp`, `cumsum`, `cumprod`, `moment`. Whole-tensor and `[axis=k]` overloads share the same name and run through MAX's `rowwise` reduction scaffolder on CPU and GPU. Import `sum`, `prod`, `min`, and `max` explicitly from `numax.stats` because they shadow Mojo builtins.
- **NaN-aware reductions:** `nansum`, `nanprod`, `nanmean`, `nanvar`, `nanstd`, `nanmin`, `nanmax`, `nanargmin`, `nanargmax`, `nanmedian`, `nanquantile`, `nanpercentile`.
- **Shape and summary statistics:** `describe`, `skew`, `kurtosis`, `sem`, `gmean`, `hmean`, `entropy`, `trim_mean`, `iqr`, `zscore`.
- **Quantiles:** `quantile` and `percentile` implement all 13 NumPy `method=` interpolation definitions.
- **Histograms and binning:** `histogram`, `histogram2d`, `histogramdd`, `bincount`, `digitize`, including weights and `density=True` normalization.

## End-to-end statistical analysis pipeline

**Source:** [`examples/intermediate/stats_surface.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/intermediate/stats_surface.mojo)
**Run:** `pixi run example-stats-surface`

Import univariate distributions from `numax.stats` as namespaces (`norm`, `expon`, `gamma`, `chi2`, `beta`, `t`, `f`, `poisson`, `binom`) so `gamma` and `beta` never collide with the special functions. Every distribution exposes all eight SciPy methods (`pdf`, `logpdf`, `cdf`, `logcdf`, `sf`, `logsf`, `ppf`, `isf`, plus `pmf`/`logpmf` for discrete families) overloaded across both `FloatLike` scalars (differentiable via `Dual`) and whole `Tensor`s (one `elementwise` launch on CPU or GPU).

This complete example evaluates `norm.cdf` across a whole tensor, calls scalar `norm.ppf`/`norm.sf`, computes quantiles and an 8-bin histogram, fits a linear regression, measures covariance and Pearson correlation, runs a two-sample Welch/Student $t$-test (`ttest_ind`), summarizes with `describe`, and standardizes with `zscore`:

```mojo
from std.math import sin
from max.gpu.host import DeviceContext

from numax import Plain
from numax.core.tensor import Static
from numax.stats import (
    corrcoef, cov, describe, histogram, linregress,
    norm, pearsonr, percentile, quantile, ttest_ind, zscore,
)

comptime dtype = DType.float64
comptime P = Plain[dtype]
comptime n = 256


def sample(ctx: DeviceContext.Optional, shift: Float64) raises -> Static[dtype, n]:
    """Deterministic pseudo-random sample on [-3, 3) shifted by `shift`."""
    var values = List[Scalar[dtype]](capacity=n)
    for i in range(n):
        var h = (i * 2654435761 + 12345) % 16777216
        values.append(Scalar[dtype](6.0 * (Float64(h) / 16777216.0 - 0.5) + shift))
    return Static[dtype, n](values^, ctx)


def main() raises:
    var ctx = DeviceContext.cpu()

    # 1. Whole-tensor distribution evaluation (one elementwise launch; gpu=True runs on device)
    var grid = Static[dtype, 5]([-2.0, -1.0, 0.0, 1.0, 2.0], ctx)
    var probs = norm.cdf(grid, Scalar[dtype](0), Scalar[dtype](1))
    print("norm.cdf([-2, -1, 0, 1, 2]):", probs)

    # Same namespace on a FloatLike scalar (swap Plain for Dual to differentiate)
    print("norm.ppf(0.975) =", norm.ppf(P.constant(0.975), P.constant(0.0), P.one()).v)
    print("norm.sf(1.96)   =", norm.sf(P.constant(1.96), P.constant(0.0), P.one()).v)

    # 2. Quantiles, percentiles, and 8-bin histogram
    var xs = sample(ctx, 0.0)
    print("median =", quantile(xs, 0.5), "p05 =", percentile(xs, 5.0), "p95 =", percentile(xs, 95.0))
    var binned = histogram[bins=8](xs, -3.0, 3.0)
    print("histogram counts:", binned.counts)

    # 3. Correlation, covariance, and ordinary least-squares regression (y = 2.5 x + 1 + noise)
    var base = sample(ctx, 0.0)
    var host = base.to_host()
    var resp_vals = List[Scalar[dtype]](capacity=n)
    for i in range(n):
        resp_vals.append(Scalar[dtype](2.5 * Float64(host[i]) + 1.0 + 0.3 * sin(Float64(i) * 0.7)))

    var r = pearsonr(sample(ctx, 0.0), Static[dtype, n](resp_vals.copy(), ctx))
    var fit = linregress(sample(ctx, 0.0), Static[dtype, n](resp_vals.copy(), ctx))
    var cc = corrcoef(sample(ctx, 0.0), Static[dtype, n](resp_vals.copy(), ctx)).to_host()
    var cv = cov(sample(ctx, 0.0), Static[dtype, n](resp_vals^, ctx)).to_host()
    print("corrcoef =", cc[1], "cov =", cv[1], "pearsonr =", r.statistic, "p =", r.pvalue)
    print("linregress slope =", fit.slope, "intercept =", fit.intercept)

    # 4. Two-sample t-test, descriptive summary, and z-score standardization
    var test = ttest_ind(sample(ctx, 0.0), sample(ctx, 0.8))
    print("ttest_ind t =", test.statistic, "p =", test.pvalue)
    var summary = describe(sample(ctx, 0.0))
    print("describe n =", summary.nobs, "mean =", summary.mean, "var =", summary.variance)
    print("zscore[0..2] =", zscore(sample(ctx, 0.0)).to_host()[0])
```

## Recovering precision in long summations with `Compensated`

**Source:** [`examples/intermediate/statistics.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/intermediate/statistics.mojo)
**Run:** `pixi run example-statistics`

Accumulating 200,000 `float32` samples of $x_i = 1.0 + 0.01 \sin(i)$ loses low-order mantissa bits in ordinary `float32` arithmetic. Because the `FloatLike`-generic overloads of `variance` and `stddev` take any conformer sequence, running the exact same function over `List[Compensated[f32, 1]]` recovers nearly `float64` precision without changing the dtype or rewriting the algorithm:

```mojo
from std.math import sin
from max.gpu.host import DeviceContext
from numax import Compensated, Plain
from numax.core.tensor import full
from numax.stats import (
    argmax, argmin, cumprod, max, mean, median, min, mode, prod,
    stddev, sum, variance,
)

comptime dtype = DType.float32

def main() raises:
    var ctx = DeviceContext.cpu()

    # 1. Plain-only Tensor reductions (argmax/argmin delegate to MAX nn.argmaxmin)
    var xs = full[dtype, 6](0, ctx=ctx)
    var vals = [3.0, 1.0, 9.0, 2.0, 7.0, 2.0]
    for i in range(6):
        xs[i] = Scalar[dtype](vals[i])
    print("sum:", sum(xs), "median:", median(xs), "mode:", mode(xs), "argmax:", argmax(xs))

    # 2. FloatLike-generic variance/stddev over 200,000 float32 samples: Plain vs Compensated
    comptime n = 200_000
    var plain_list = List[Plain[dtype]](capacity=n)
    var comp_list = List[Compensated[dtype, 1]](capacity=n)
    for i in range(n):
        var x = Float64(1.0) + Float64(0.01) * Float64(sin(Float64(i)))
        plain_list.append(Plain[dtype](Scalar[dtype](x)))
        comp_list.append(Compensated[dtype, 1](Scalar[dtype](x), Scalar[dtype](0)))

    print("Plain variance (f32)      :", variance(plain_list).v)
    print("Compensated variance (~f64):", variance(comp_list).value)
    print("Plain stddev              :", stddev(plain_list).v)
    print("Compensated stddev        :", stddev(comp_list).value)
```

## Multivariate distributions, KDE, hypothesis tests, and resampling

Multivariate distributions (`multivariate_normal`, `dirichlet`, `wishart`) use `numax.linalg`'s Cholesky factorization and `matmul` for sampling and log-density evaluation.

| Category | Functions |
|---|---|
| Empirical and kernel density | `ecdf`, `gaussian_kde` (1-D), `gaussian_kde_nd` (multi-D) |
| Parametric mean/variance tests | `ttest_1samp`, `ttest_ind`, `ttest_rel`, `f_oneway`, `levene`, `bartlett` |
| Non-parametric rank/location tests | `mannwhitneyu`, `wilcoxon`, `kruskal`, `spearmanr`, `kendalltau`, `rankdata` |
| Goodness-of-fit and normality | `ks_1samp`, `ks_2samp`, `shapiro`, `anderson`, `normaltest`, `jarque_bera` |
| Categorical and discrete tests | `chisquare`, `chi2_contingency`, `fisher_exact`, `binomtest` |
| Resampling | `bootstrap`, `permutation_test` |

Every hypothesis test returns a typed result struct (`TestResult` or `AndersonResult`) exposing `.statistic` and `.pvalue`.

## Reproducible CPU and GPU random streams

`Generator(seed=0)` provides counter-based Philox streams for `uniform`, `normal`, `exponential`, `randint`, and `randbool`, plus global convenience functions seeded with `seed(0)`. Pass `gpu=True` and a `DeviceContext` (`rng.uniform[f32, 4096, gpu=True](-2, 2, ctx=gpu)`) to generate samples directly in GPU memory with bit-for-bit identical output to the CPU stream. See [Monte Carlo ODE ensembles with bit-identical CPU and GPU RNG](differential-equations-and-integration.md#monte-carlo-ode-ensembles-with-bit-identical-cpu-and-gpu-rng) (`examples/intermediate/random_ensemble.mojo`).
