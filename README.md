<h1 align="center">
  <img src="docs/logo.svg" alt="νMAX" width="360">
</h1>

<p align="center">
  <a href="https://prefix.dev/channels/mojo-forge/packages/numax"><img src="https://img.shields.io/badge/mojo--forge-v0.5.0-6378ff?style=flat-square" alt="mojo-forge v0.5.0"></a>
  <a href="https://github.com/ehsanmok/numax/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/ehsanmok/numax/ci.yml?branch=main&label=CI&style=flat-square" alt="CI"></a>
  <a href="https://ehsanmok.github.io/numax/"><img src="https://img.shields.io/github/actions/workflow/status/ehsanmok/numax/docs.yaml?branch=main&label=docs&style=flat-square" alt="Docs"></a>
  <a href="https://mojolang.org"><img src="https://img.shields.io/badge/Mojo-1.3%2B-f97316?style=flat-square" alt="Mojo 1.3+"></a>
  <a href="https://docs.modular.com/max/"><img src="https://img.shields.io/badge/MAX-26.8-7c5cff?style=flat-square" alt="MAX 26.8"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/code-Apache%202.0%20with%20LLVM%20Exceptions-eab308?style=flat-square" alt="Code: Apache 2.0 with LLVM Exceptions"></a>
  <a href="https://www.modular.com/legal/max-license"><img src="https://img.shields.io/badge/MAX%20binaries-MAX%20License-22d3ee?style=flat-square" alt="MAX binaries: MAX License"></a>
</p>

<p align="center"><em>Numerical computing for Mojo on MAX. One kernel, several meanings, any device.</em></p>

<p align="center">
  <a href="https://ehsanmok.github.io/numax/"><strong>Documentation</strong></a> ·
  <a href="https://ehsanmok.github.io/numax/docs/quickstart/index.html">Quickstart</a> ·
  <a href="https://ehsanmok.github.io/numax/docs/tutorial/01-tensors-and-devices/index.html">Tutorial</a> ·
  <a href="https://ehsanmok.github.io/numax/docs/coming-from-numpy-scipy/index.html">Coming from NumPy &amp; SciPy</a> ·
  <a href="https://ehsanmok.github.io/numax/numax/index.html">API Reference</a>
</p>

```mojo
from max.gpu.host import DeviceContext
from numax.prelude import *


def bump[T: FloatLike](x: T) -> T:
    return (-(x * x)).exp()


def bowl[T: FloatLike](v: Array[T, 2]) -> T:
    return bump(v[0]) * v[1] + v[1] * v[1]


def main() raises:
    print(bump(0.5), deriv[bump](0.5))          # a value and its derivative

    var at: Array[Float64, 2] = [0.5, 1.0]
    var g = grad[bowl](at)                      # both partials, no step size
    print(g[0], g[1])

    var x = linspace[1024, f32](0.0, 1.0, DeviceContext())
    var y = map_kernel[bump, gpu=True](x)       # the same function on a GPU
    print(mean(y))
```

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/architecture-overview.dark.excalidraw.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/diagrams/architecture-overview.excalidraw.svg">
    <img src="docs/diagrams/architecture-overview.excalidraw.svg" alt="νMAX architecture overview" width="100%">
  </picture>
</p>

## What νMAX is

νMAX (`numax`) brings NumPy and SciPy's numerical computing surface to Mojo on [MAX](https://docs.modular.com/max/).

`Tensor` owns a MAX `DeviceBuffer` and exposes MAX's `TileTensor`. Elementwise math, reductions, `matmul`, `einsum`, and FFTs run on the operand's device; factorizations and solvers take `gpu=True`. νMAX calls MAX kernels where MAX ships them and extends the rest in MAX's idiom with zero per-vendor code.

Kernels, decompositions, quadrature rules, ODE steps, and root finders written against `FloatLike` run unchanged at `SIMD` (hardware SIMD), `Dual` (exact forward-mode derivatives), `Gradient` (full gradients), `Compensated` (extended precision), `Complex`, `Interval`, or `Decimal`, and they nest. `grad`, `jacobian`, `hvp`, and `hessian` go further: the compiler traces the kernel, differentiates it in reverse, and unrolls the result, so a gradient is plain arithmetic a GPU thread can run.

Subpackages cover dense and sparse linear algebra, FFTs with `ComplexTensor`, signal processing, special functions, statistics and distributions, optimization, ODEs and quadrature, interpolation, spatial geometry, clustering, n-d image processing, arbitrary-precision integers, and `.npy`/`.npz`/text I/O.

## One function, four answers

Discretize the 1-D quantum harmonic oscillator $-\tfrac{1}{2}\psi'' + \tfrac{1}{2}\omega^2 x^2 \psi = E\psi$ on a 24-point grid. Written once against `FloatLike`, the same `ground_energy` function returns the energy at `SIMD`, the exact Hellmann-Feynman derivative $dE_0/d\omega$ at `Dual`, the frequency hitting $E_0 = 1$ via `newton`, and a 256-well GPU sweep running an entire $24 \times 24$ `eigh` inside each thread:

```mojo
from max.gpu.host import DeviceContext
from numax.core.numeric import min_of
from numax.linalg import eigh
from numax.optimize import newton
from numax.prelude import *

comptime dtype = f32                                # Metal has no double
comptime P = Scalar[dtype]
comptime n = 24                                     # grid points over [-4, 4]
comptime dx = 8.0 / (n - 1)
comptime kinetic = 1.0 / (dx * dx)

def ground_energy[T: FloatLike](w: T) -> T:
    var H = zeros[T, n * n]()
    var x = T.constant(-4.0)
    for i in range(n):
        H[i * n + i] = T.constant(kinetic) + w * w * x * x / T.constant(2.0)
        if i + 1 < n:
            H[i * n + i + 1] = T.constant(-0.5 * kinetic)
            H[(i + 1) * n + i] = T.constant(-0.5 * kinetic)
        x = x + T.constant(dx)

    var energies = eigh[T, n](H)[0].copy()
    var lowest = energies[0].copy()
    for i in range(1, n):
        lowest = min_of(lowest, energies[i])        # branchless, so Dual sees through it
    return lowest^

def detuning[T: FloatLike](w: T) -> T:
    return ground_energy(w) - T.one()

def main() raises:
    print(ground_energy(P.constant(1.0)))           # 0.49619117  ground-state energy
    print(ground_energy(Dual[P].seed(1.0)).deriv)   # 0.49234968  exact dE0/dw
    print(newton[f=detuning](P.constant(1.0)))      # 2.031713    w where E0 = 1

    var gpu = DeviceContext()                       # CUDA or Metal, whichever is present
    var ws = linspace[256, dtype](0.5, 2.0, ctx=gpu)
    var es = map_kernel[ground_energy, gpu=True](ws)
    print(es.to_host()[255])                        # 0.98463404  matches CPU
```

Run the full CPU and GPU comparison with `pixi run example-quantum-well` ([`examples/advanced/quantum_well.mojo`](examples/advanced/quantum_well.mojo)).

## Subpackages

| Subpackage | Domain |
|---|---|
| `numax.core` | `FloatLike` and its seven conformers, `Tensor`, `ComplexTensor`, `TensorView`, elementwise math, comparisons, sorting, and `numax.core.functional` (`map`, `reduce`, `map_blocks`) |
| `numax.linalg` | Dense BLAS, `einsum`, factorizations (`cholesky`, `lu`, `qr`, `ldl`), spectral decompositions (`eigh`, `eig`, `svd`, `schur`, `qz`), matrix functions, control equations, and differentiable `Array` overloads |
| `numax.sparse` | CPU and GPU `CSRMatrix`/`CSCMatrix`/`COOMatrix`, `spmv`/`spmm`, `LinearOperator`, Krylov solvers (`cg`, `minres`, `bicgstab`, `gmres`, `lsqr`), `eigsh`/`eigs`/`svds`, and `splu`/`spsolve` |
| `numax.optimize` | `minimize` (`bfgs`, `l-bfgs`, `cg`, `powell`, `slsqp`, `cobyla`), `linprog`, `milp`, `linear_sum_assignment`, global optimizers, `root`, `nnls`/`lsq_linear`, `least_squares`, and exact-AD `Array` overloads |
| `numax.integrate` | Sampled quadrature, adaptive `quad`/`dblquad`/`tplquad`, `solve_ivp` (`RK45`, `Radau`, `BDF`), `solve_bvp`, and Tier-1 `gauss_legendre`/`rk4`/`dopri5` |
| `numax.interpolate` | `interp`, `CubicSpline`, `PchipInterpolator`, `Akima1DInterpolator`, `BSpline`, `Chebyshev`, `RegularGridInterpolator`, `RBFInterpolator`, Delaunay `griddata` |
| `numax.fft` | Arbitrary-length 1-D/2-D/N-D FFTs, `rfft`/`irfft`, `dct`/`dst` (Types I-IV), `ComplexTensor` native, and differentiable `Array` FFT |
| `numax.signal` | Convolution (`convolve`, `fftconvolve`), windows, FIR/IIR design (`firwin`, `butter`, `cheby1`/`cheby2`, `ellip`, `bessel`), `lfilter`/`filtfilt`/`sosfilt`, spectral estimators (`welch`, `stft`), and `find_peaks` |
| `numax.stats` | Reductions, NaN-safe stats, 13-method quantiles, histograms, correlation/regression, univariate and multivariate distributions, KDE/ECDF, hypothesis tests, resampling, and Philox `Generator` |
| `numax.special` | Tier-1 gamma/beta, error/Faddeeva, Bessel/Airy/Struve, exponential/elliptic/hypergeometric/zeta, orthogonal polynomials, information theory, activations, and `logsumexp` |
| `numax.spatial` | Pairwise distances (`cdist`/`pdist`), Minkowski `KDTree`, `ConvexHull`, `Delaunay`, `Voronoi`, 3-D `Rotation`, and `Slerp` |
| `numax.cluster` | `kmeans`/`kmeans2`, `vq`/`whiten`, and hierarchical `linkage`/`inconsistent`/`fcluster` |
| `numax.ndimage` | Rank 1-8 filters, CPU/GPU B-spline `zoom`/`rotate`/`affine_transform`, labeling, binary/greyscale morphology, and `distance_transform_edt` (qualified import only) |
| `numax.io` | Byte-compatible `.npy` and `.npz` interchange with NumPy, delimited text (`loadtxt`/`savetxt`), and `NMX1` |
| `numax.mp` | Host-only arbitrary-precision integer arithmetic (`BigInt`) |

## Install

Add `numax` from [mojo-forge](https://prefix.dev/channels/mojo-forge) to your project's `pixi.toml`:

```toml
[workspace]
channels = [
  "https://prefix.dev/mojo-forge",
  "https://conda.modular.com/max",
  "https://prefix.dev/conda-forge",
]

[dependencies]
numax = ">=0.5.0,<0.6"
```

```bash
pixi install
```

Requires [pixi](https://pixi.sh). `mojo` and `max-core` install as transitive dependencies (`max-core` is governed by the [MAX License](https://www.modular.com/legal/max-license)).

For the latest development version from git (requires `preview = ["pixi-build"]` under `[workspace]`):

```toml
[dependencies]
numax = { git = "https://github.com/ehsanmok/numax.git", branch = "main" }
```

Inside a local clone of this repository, pass `-I .` (or use `pixi run run <file>`):

```bash
pixi run run examples/basic/npy_interop.mojo
pixi run tests           # full unit test suite, built and run in parallel
pixi run accuracy        # error bounds checked against 50-digit mpmath references
```

## Documentation

The full documentation site is built with [mojodoc](https://github.com/ehsanmok/mojodoc) and published at **[ehsanmok.github.io/numax](https://ehsanmok.github.io/numax/)** (preview locally with `pixi run -e dev docs`):

- Start here: [Quickstart](https://ehsanmok.github.io/numax/docs/quickstart/index.html), the six-chapter [tutorial](https://ehsanmok.github.io/numax/docs/tutorial/01-tensors-and-devices/index.html), and [Coming from NumPy and SciPy](https://ehsanmok.github.io/numax/docs/coming-from-numpy-scipy/index.html)
- Core concepts: [Tensors and devices](https://ehsanmok.github.io/numax/docs/concepts/tensors-and-devices/index.html) and [Composable numeric types](https://ehsanmok.github.io/numax/docs/concepts/composable-types/index.html)
- Use-case guides: [Linear algebra (dense and sparse)](https://ehsanmok.github.io/numax/docs/guides/linear-algebra/index.html), [Optimization and root finding](https://ehsanmok.github.io/numax/docs/guides/optimization/index.html), [Integration and differential equations](https://ehsanmok.github.io/numax/docs/guides/differential-equations-and-integration/index.html), [FFTs and signal processing](https://ehsanmok.github.io/numax/docs/guides/fft-and-signal-processing/index.html), [Statistics and probability](https://ehsanmok.github.io/numax/docs/guides/statistics-and-probability/index.html), [Interpolation, spatial geometry, and clustering](https://ehsanmok.github.io/numax/docs/guides/interpolation-spatial-and-clustering/index.html), [Special functions and precision](https://ehsanmok.github.io/numax/docs/guides/special-functions-and-precision/index.html), and [Image processing and data I/O](https://ehsanmok.github.io/numax/docs/guides/image-processing-and-io/index.html)
- Examples and tutorials: [Examples gallery (all 30 runnable examples)](https://ehsanmok.github.io/numax/docs/examples/index.html), [Quantum harmonic oscillator](https://ehsanmok.github.io/numax/docs/examples/quantum-well/index.html), [Batched GPU solves and kernels](https://ehsanmok.github.io/numax/docs/examples/batched-gpu-solves/index.html), and [Wave packets and interference](https://ehsanmok.github.io/numax/docs/examples/physics-wave-and-interference/index.html)
- Upgrading: [Moving from 0.4 to 0.5](https://ehsanmok.github.io/numax/docs/migration-v0.5/index.html)
- Reference: [Why νMAX](https://ehsanmok.github.io/numax/docs/why/index.html), [Architecture](https://ehsanmok.github.io/numax/docs/architecture/index.html), [Feature inventory](https://ehsanmok.github.io/numax/docs/features/index.html), [NumPy/SciPy parity](https://ehsanmok.github.io/numax/docs/parity/index.html), and [Performance](https://ehsanmok.github.io/numax/docs/performance/index.html)

## Performance and accuracy

CPU and GPU numbers are measured separately per processor. Highlights at `float32` over 67M elements ($g(x) = e^{-x^2}$):

- GPU: 844,877 M elem/s on NVIDIA B200 (6,759 GB/s, 84.5% of HBM3e peak), 60,939 M elem/s on NVIDIA A10G (83% of peak bandwidth), and 14,465 M elem/s on Apple M3 Pro Metal from the same device-agnostic kernel.
- CPU: 23,600 to 30,100 M elem/s across runs on Xeon Platinum 8559C (`map_threaded`, 48 to 61x NumPy) and 9,026 M elem/s on Apple M3 Pro; the `FloatLike` abstraction measures 0.998x a hand-written raw-SIMD loop.
- Since 0.4, on the same machine and toolchain: on the Xeon at $n = 1024$, `eigh` 4.5x, `svd` 4.7x, `qr_factor` 2.5x and `lu_factor` 1.8x faster, and `cg` on a sparse system 8.2x. On the B200, `lu_factor` 2.0x, `qr_factor` 1.8x and `cholesky` 1.4x, and `solve` on a random matrix now has `float32` accuracy, which it lacked. A 16-variable gradient went from 3.4 us to 23 ns.
- Where others lead: cuSOLVER is 1.5 to 5.6x faster at dense factorizations on the B200, because νMAX's panels run on one thread block. On the Xeon, LAPACK is 3 to 8x faster at Cholesky from $n = 1024$ up and 1.6 to 2.8x at the spectral routines at $n = 1024$, about level at LU and `solve` from $n = 2048$, and behind νMAX at `qr_factor`. Full tables are in [`docs/performance.md`](docs/performance.md).
- Accuracy: every special function documents an error bound verified against 50-digit `mpmath` references (`pixi run accuracy`), backed by 1-ulp fdlibm `exp`, `ln`, and `erf` at `float64` in `numax.core.libm`.

## Status and scope

νMAX is young and experimental, so APIs may change. Fancy indexing (`take`, `compress`, `put_mask`, `set_at`, and `select` are the explicit spellings), implicit dtype promotion (`astype` is explicit), reverse-mode autodiff through whole tensors, and distributed execution are intentionally omitted ([`docs/why.md`](docs/why.md), [`docs/parity.md`](docs/parity.md)). On GPUs, routines routed through `matmul` are `float32` only at MAX 26.8 (and Metal has no `float64`).

## License

Source code in this repository is licensed under [Apache 2.0 (with LLVM exceptions)](LICENSE). MAX is distributed as prebuilt binaries and container images under the [MAX License](https://www.modular.com/legal/max-license).
