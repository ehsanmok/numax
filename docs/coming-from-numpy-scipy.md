---
title: Coming from NumPy and SciPy
section: Start Here
order: 2
summary: Side-by-side idioms, mental-model differences, and task-grouped translation tables from Python to νMAX.
---

# Coming from NumPy and SciPy

Most νMAX functions carry the exact names and method strings you already know from NumPy and SciPy. The differences come from two Mojo and MAX design choices: shapes and dtypes are checked at compile time when known, and numeric types (`FloatLike`) replace finite-difference hooks.

## Five differences to know up front

1. **Shapes live in square brackets when known at compile time.** Write `zeros[f64, 2, 3]()` for a `Static` tensor and `zeros_dyn[f64, 2](rows, cols)` when extents come from runtime data. Move between them with `.as_dynamic()` and `.as_static[2, 3]()` without copying.
2. **Dtype promotion is explicit.** `a + b` between `f32` and `f64` fails at compile time rather than silently widening. Convert explicitly with `astype[f64](a)`.
3. **`Tensor` is `Movable`, not `Copyable`.** Moving a tensor transfers ownership of its `DeviceBuffer` with zero allocation. Call `copy(a)` when you need a second buffer, and bind slices (`var v = a[1:3]`) before operating on them.
4. **Two array types share one function name.** `cholesky(tensor)` runs the blocked MAX-backed factorization on CPU or GPU; `cholesky[P, 3](array)` runs the register-resident `FloatLike` factorization that differentiates at `Dual`.
5. **No `approx_fprime` needed on the `Array` tier.** Pass a `FloatLike` objective to `minimize`, `root`, or `least_squares` and νMAX evaluates exact derivatives via `Dual` or `Gradient`.

## Side-by-side examples

### Arrays, reductions, and `.npy` files

Python:

```python
import numpy as np

xs = np.linspace(0.0, 1.0, 5)
print(np.sqrt(xs))
print(xs.mean(), xs.std())
np.save("grid.npy", xs)
```

νMAX:

```mojo
from numax.prelude import *

def main() raises:
    var xs = linspace[5](0.0, 1.0)
    print(sqrt(xs))
    print(mean(xs), stddev(xs))
    numpy.save(xs, "grid.npy")
```

### Quadrature, special functions, and ODEs

Python:

```python
from scipy import special, integrate
import numpy as np

f = lambda x: np.exp(-x * x)
print(integrate.fixed_quad(f, 0, 1, n=16)[0])
print(special.gamma(5.0), special.erf(1.0))

g = lambda t, y: -y
print(integrate.solve_ivp(g, [0, 0.1], [1.0]).y[0, -1])
```

νMAX:

```mojo
from numax.integrate import gauss_legendre, rk4
from numax.prelude import *

comptime P = Plain[f64]

def f[U: FloatLike](x: U) -> U:
    return (-(x * x)).exp()

def g[U: FloatLike](t: U, y: U) -> U:
    return -y

def main() raises:
    print(gauss_legendre[P, f, 16](P.constant(0.0), P.one()))
    print(gamma(P.constant(5.0)), erf(P.one()))
    print(rk4[P, g](P.constant(0.0), P.one(), P.constant(0.1)))
```

### Exact derivatives instead of `approx_fprime`

Python (finite difference):

```python
from scipy.optimize import approx_fprime
import numpy as np

f = lambda x: np.exp(-x * x)
print(f(0.5), approx_fprime([0.5], f)[0])
# 0.7788007830714049 -0.7788008010...
```

νMAX (exact):

```mojo
from numax.prelude import *

comptime P = Plain[f64]

def f[U: FloatLike](x: U) -> U:
    return (-(x * x)).exp()

def main() raises:
    var d = f(Dual[P].seed(0.5))
    print(d)
    # Dual(0.7788007830714049, -0.7788007830714049)
```

## Task-grouped translation table

### Array creation, shaping, and indexing

| NumPy | νMAX | Notes |
|---|---|---|
| `np.zeros((2, 3))` | `zeros[f64, 2, 3]()` | Compile-time extents; pass `ctx` last for GPU |
| `np.zeros((r, c))` | `zeros_dyn[f64, 2](r, c)` | Runtime extents (`Dynamic` layout) |
| `np.linspace(0, 1, 5)` | `linspace[5](0.0, 1.0)` | Count first; `dtype` defaults to `f64` |
| `np.arange(5)`, `np.eye(3)` | `arange[5]()`, `eye[3]()` | `arange` takes a count; `eye[P, 3]()` builds an `Array` |
| `np.zeros_like(a)` | `zeros_like(a)` | Preserves device residency |
| `a.reshape(2, 3)` | `reshape[rows=2, cols=3](a)` | `reshape_dyn[rank=2](a, r, c)` for runtime shapes |
| `a[1:3, :]` | `var v = a[1:3, :]` | Zero-copy `TensorView`; bind before using |
| `np.broadcast_to(a, (2, 3))` | `broadcast_to[rank=2](a, 2, 3)` | Allocates a contiguous copy |
| `np.pad(a, (lo, hi), mode)` | `pad[f64, n, lo, hi, mode](a)` | Constant mode runs on GPU via `nn.pad_gpu` |
| `a[a > 0]`, `np.take(a, idx)` | `extract(greater(a, zeros_like(a)), a)`, `take(a, idx)` | Returns `Dynamic` because output length is data-dependent |
| `np.argpartition(a, -k)` | `top_k[f64, n, k](a)` | Delegated to MAX `nn.top_k` on CPU and GPU |
| `a.astype(np.float32)` | `astype[f32](a)` | Explicit conversion; no implicit promotion |
| `a.sum(axis=1)` | `sum[axis=1](a)` | `sum`, `min`, `max`, `prod` imported from `numax.stats` |

### Linear algebra and sparse matrices

| NumPy / SciPy | νMAX | Notes |
|---|---|---|
| `np.linalg.solve(A, b)` | `solve(A, b)` or `solve[P, n](A, b)` | `Tensor` uses blocked LU on MAX GEMM; `Array` differentiates |
| `np.linalg.cholesky` / `qr` / `svd` / `eigh` | `cholesky`, `qr_factor`, `svd`, `eigh` | Both `Tensor` and `Array` overloads under one name |
| `np.linalg.eig` / `eigvals` | `eig`, `eigvals` | Complex eigenvalues returned as `(re, im)` pairs |
| `scipy.linalg.schur` / `qz` / `ldl` | `schur`, `qz`, `ldl` | Real Schur and generalized Schur; blocked Bunch-Kaufman `ldl` |
| `np.einsum("ij,jk->ik", a, b)` | `einsum["ij,jk->ik", 2](a, b)` | Lowers to MAX `matmul` / `batched_matmul` on CPU and GPU |
| `scipy.linalg.expm` / `logm` / `sqrtm` / `funm` | `expm`, `logm`, `sqrtm`, `funm[f=...]` | Schur-Parlett recurrences handle repeated and defective eigenvalues |
| `scipy.linalg.solve_banded` / `solve_toeplitz` | `solve_banded`, `solve_toeplitz`, `solve_circulant` | Uses SciPy's diagonal-ordered `ab` storage |
| `scipy.sparse.csr_matrix`, `cg`, `gmres`, `eigsh`, `spsolve` | `CSRMatrix`, `CSCMatrix`, `COOMatrix`, `spmv`, `spmm`, `cg`, `minres`, `bicgstab`, `gmres`, `lsqr`, `eigsh`, `eigs`, `svds`, `spsolve` | Portable CPU and GPU sparse formats and Krylov solvers in `numax.sparse` |

### Optimization, integration, and interpolation

| SciPy | νMAX | Notes |
|---|---|---|
| `scipy.optimize.minimize` | `minimize[f=f, jac=jac](x0)` or `minimize[n, f](x0)` | `bfgs`, `l-bfgs`, `cg`, `powell`, `nelder-mead`, `slsqp`, `cobyla` |
| `scipy.optimize.linprog` / `milp` | `linprog`, `milp`, `Bounds`, `LinearConstraint` | Interior-point LP and branch-and-bound MILP |
| `scipy.optimize.differential_evolution` | `differential_evolution`, `differential_evolution_batched` | Batched variant evaluates populations on GPU |
| `scipy.optimize.least_squares` / `curve_fit` | `least_squares`, `curve_fit`, `nnls`, `lsq_linear` | Exact Jacobian via `Gradient` on the `Array` tier |
| `scipy.integrate.quad` / `dblquad` / `tplquad` | `quad`, `quad_vec`, `dblquad`, `tplquad`, `gauss_legendre` | `gauss_legendre` is tier 1 and GPU-launchable |
| `scipy.integrate.solve_ivp` / `solve_bvp` | `solve_ivp`, `solve_ivp_stiff`, `solve_bvp`, `rk4`, `dopri5` | `RK45`, `Radau`, and variable-order `BDF` with dense output |
| `scipy.interpolate.CubicSpline` / `Pchip` / `Akima` | `CubicSpline`, `PchipInterpolator`, `Akima1DInterpolator`, `BSpline` | Non-uniform knots, derivatives `[nu=k]`, and `.integrate` |
| `scipy.interpolate.griddata` / `RBFInterpolator` | `griddata`, `RBFInterpolator`, `RegularGridInterpolator`, `interpn` | Nearest, Delaunay linear, and Clough-Tocher cubic |

### FFTs, signal processing, statistics, spatial, clustering, ndimage, and I/O

| NumPy / SciPy | νMAX | Notes |
|---|---|---|
| `np.fft.fft` / `rfft` / `fft2` / `fftn` | `fft`, `rfft`, `fft2`, `fftn`, `dct`, `dst` | Arbitrary lengths via radix-4/2 and Bluestein; `ComplexTensor` native |
| `scipy.signal.butter` / `firwin` / `filtfilt` / `welch` | `butter`, `cheby1`, `cheby2`, `ellip`, `bessel`, `firwin`, `lfilter`, `filtfilt`, `sosfilt`, `welch`, `stft`, `find_peaks` | `convolve`, `fftconvolve`, `medfilt`, `savgol_filter`, `resample` |
| `scipy.stats.norm.cdf(x)` | `norm.cdf(x, mu, sigma)` | 9 univariate + 3 multivariate distributions; accepts scalars or `Tensor` |
| `scipy.stats.ttest_ind` / `shapiro` / `gaussian_kde` | `ttest_ind`, `shapiro`, `anderson`, `ks_1samp`, `mannwhitneyu`, `gaussian_kde`, `bootstrap` | Plus 13-method `quantile`, `histogramdd`, and Philox `Generator` |
| `scipy.spatial.KDTree` / `Delaunay` / `Rotation` | `KDTree`, `cdist`, `pdist`, `ConvexHull`, `Delaunay`, `Voronoi`, `Rotation`, `Slerp` | `cdist`, `KDTree.query`, and `Rotation.apply` run on CPU and GPU |
| `scipy.cluster.vq.kmeans` / `hierarchy.linkage` | `kmeans`, `kmeans2`, `vq`, `whiten`, `linkage`, `fcluster` | All 7 linkage methods |
| `scipy.ndimage.gaussian_filter` / `zoom` / `label` | `from numax.ndimage import ...` | Qualified import only; rank 1 to 8, CPU/GPU B-spline transforms |
| `np.save` / `np.load` / `np.savez` / `np.loadtxt` | `numpy.save`, `numpy.load`, `savez`, `loadz`, `loadtxt`, `savetxt` | Byte-compatible `.npy` and `.npz` round-trips with NumPy |

Run `pixi run example-scipy-surface` ([`examples/intermediate/scipy_surface.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/intermediate/scipy_surface.mojo)) to see these entry points executed side by side.
