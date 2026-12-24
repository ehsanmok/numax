<p align="center">
  <img src="logo.png" alt="numax" width="480" height="240">
</p>

<p align="center">
  <a href="https://github.com/ehsanmok/numax/actions/workflows/ci.yml"><img src="https://github.com/ehsanmok/numax/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/ehsanmok/numax/actions/workflows/docs.yaml"><img src="https://github.com/ehsanmok/numax/actions/workflows/docs.yaml/badge.svg" alt="Docs"></a>
  <a href="https://mojolang.org"><img src="https://img.shields.io/badge/Mojo-1-orange" alt="Mojo 1"></a>
  <a href="https://docs.modular.com/max/"><img src="https://img.shields.io/badge/MAX-26.8-blueviolet" alt="MAX 26.8"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code-Apache%202.0%20with%20LLVM%20Exceptions-yellow.svg" alt="Code: Apache 2.0 with LLVM Exceptions"></a>
  <a href="https://www.modular.com/legal/max-license"><img src="https://img.shields.io/badge/MAX%20binaries-MAX%20License-blue.svg" alt="MAX binaries: MAX License"></a>
</p>

<p align="center"><em>Numerical computing for Mojo on MAX. One kernel, several meanings, any device.</em></p>

<p align="center">
  <a href="https://ehsanmok.github.io/numax/"><strong>Documentation</strong></a> ·
  <a href="https://ehsanmok.github.io/numax/docs/quickstart/index.html">Quickstart</a> ·
  <a href="https://ehsanmok.github.io/numax/docs/coming-from-numpy-scipy/index.html">Coming from NumPy &amp; SciPy</a> ·
  <a href="https://ehsanmok.github.io/numax/numax/index.html">API Reference</a>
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
from numax.core.functional import map
from numax.core.numeric import min_of
from numax.linalg import eigh
from numax.optimize import newton
from numax.prelude import *

comptime dtype = f32                                # Metal has no double
comptime P = Scalar[dtype]
comptime n = 24                                     # grid points over [-4, 4]
comptime dx = 8.0 / (n - 1)
comptime kinetic = 1.0 / (dx * dx)
comptime Sweep = Static[dtype, 256]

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

def step[w: Int](ws: SIMD[dtype, w]) -> SIMD[dtype, w]:
    return ground_energy(ws)

def main() raises:
    print(ground_energy(P.constant(1.0)))           # 0.49619117  ground-state energy
    print(ground_energy(Dual[P].seed(1.0)).deriv)   # 0.49234969  exact dE0/dw
    print(newton[f=detuning](P.constant(1.0)))      # 2.031713    w where E0 = 1

    var gpu = DeviceContext()                       # CUDA or Metal, whichever is present
    var ws = linspace[256, dtype](0.5, 2.0, ctx=gpu)
    var es = zeros[dtype, 256](gpu)
    gpu.enqueue_function[map[LayoutType=Sweep.LayoutType, step=step, gpu=True]](
        ws, es, grid_dim=4, block_dim=64
    )
    gpu.synchronize()
    print(es.to_host()[255])                        # 0.98463404  matches CPU
```

Run the full CPU and GPU comparison with `pixi run example-quantum-well` ([`examples/advanced/quantum_well.mojo`](examples/advanced/quantum_well.mojo)).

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
numax = ">=0.4.0,<0.5"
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
pixi run tests           # full unit test suite (15 parallel binaries)
pixi run accuracy        # error bounds checked against 50-digit mpmath references
```

## Documentation

The full documentation site is built with [mojodoc](https://github.com/ehsanmok/mojodoc) and published at **[ehsanmok.github.io/numax](https://ehsanmok.github.io/numax/)** (preview locally with `pixi run -e dev docs`):

- Start here: [Quickstart](https://ehsanmok.github.io/numax/docs/quickstart/index.html) and [Coming from NumPy and SciPy](https://ehsanmok.github.io/numax/docs/coming-from-numpy-scipy/index.html)
- Core concepts: [Tensors and devices](https://ehsanmok.github.io/numax/docs/concepts/tensors-and-devices/index.html) and [Composable numeric types](https://ehsanmok.github.io/numax/docs/concepts/composable-types/index.html)
- Use-case guides: [Linear algebra (dense and sparse)](https://ehsanmok.github.io/numax/docs/guides/linear-algebra/index.html), [Optimization and root finding](https://ehsanmok.github.io/numax/docs/guides/optimization/index.html), [Integration and differential equations](https://ehsanmok.github.io/numax/docs/guides/differential-equations-and-integration/index.html), [FFTs and signal processing](https://ehsanmok.github.io/numax/docs/guides/fft-and-signal-processing/index.html), [Statistics and probability](https://ehsanmok.github.io/numax/docs/guides/statistics-and-probability/index.html), [Interpolation, spatial geometry, and clustering](https://ehsanmok.github.io/numax/docs/guides/interpolation-spatial-and-clustering/index.html), [Special functions and precision](https://ehsanmok.github.io/numax/docs/guides/special-functions-and-precision/index.html), and [Image processing and data I/O](https://ehsanmok.github.io/numax/docs/guides/image-processing-and-io/index.html)
- Examples and tutorials: [Examples gallery (all 30 runnable examples)](https://ehsanmok.github.io/numax/docs/examples/index.html), [Quantum harmonic oscillator](https://ehsanmok.github.io/numax/docs/examples/quantum-well/index.html), [Batched GPU solves and kernels](https://ehsanmok.github.io/numax/docs/examples/batched-gpu-solves/index.html), and [Wave packets and interference](https://ehsanmok.github.io/numax/docs/examples/physics-wave-and-interference/index.html)
- Reference: [Why νMAX](https://ehsanmok.github.io/numax/docs/why/index.html), [Architecture](https://ehsanmok.github.io/numax/docs/architecture/index.html), [Feature inventory](https://ehsanmok.github.io/numax/docs/features/index.html), [NumPy/SciPy parity](https://ehsanmok.github.io/numax/docs/parity/index.html), and [Performance](https://ehsanmok.github.io/numax/docs/performance/index.html)

## Performance and accuracy

CPU and GPU numbers are measured separately per processor. Highlights at `float32` over 67M elements ($g(x) = e^{-x^2}$):

- GPU: 844,877 M elem/s on NVIDIA B200 (6,759 GB/s, 84.5% of HBM3e peak), 60,939 M elem/s on NVIDIA A10G (83% of peak bandwidth), and 14,465 M elem/s on Apple M3 Pro Metal from the same device-agnostic kernel.
- CPU: 30,086 M elem/s on Xeon Platinum 8559C (`map_threaded`, 61x NumPy) and 9,026 M elem/s on Apple M3 Pro; the `FloatLike` abstraction measures 0.998x a hand-written raw-SIMD loop.
- Gaps: dense factorizations (`cholesky`, `lu_factor`, `qr_factor`, `eigh`, `svd`) still trail cuSOLVER and LAPACK on small and medium blocks because panel steps are host-orchestrated, even while `matmul`, `einsum`, BLAS-1, sparse SpMV/SpMM, and CPU `rfft` match or beat CuPy, PyTorch, and SciPy on the same hardware. Full tables and harnesses live in [`docs/performance.md`](docs/performance.md).
- Accuracy: every special function documents an error bound verified against 50-digit `mpmath` references (`pixi run accuracy`), backed by 1-ulp fdlibm `exp`, `ln`, and `erf` at `float64` in `numax.core.libm`.

## Status and scope

νMAX is young and experimental, so APIs may change. Fancy indexing (`take`, `compress`, `put_mask`, `set_at`, and `select` are the explicit spellings), implicit dtype promotion (`astype` is explicit), reverse-mode autodiff, and distributed execution are intentionally omitted ([`docs/why.md`](docs/why.md), [`docs/parity.md`](docs/parity.md)). On GPUs, routines routed through `matmul` are `float32` only at MAX 26.8 (and Metal has no `float64`).

## License

Source code in this repository is licensed under [Apache 2.0 (with LLVM exceptions)](LICENSE). MAX is distributed as prebuilt binaries and container images under the [MAX License](https://www.modular.com/legal/max-license).
