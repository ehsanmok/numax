---
title: Overview
section: Start Here
order: 0
summary: Numerical computing for Mojo on MAX, with unified CPU/GPU tensors, composable FloatLike types, and 30 runnable examples.
---

# νMAX documentation

νMAX (`numax`) is a numerical computing library for Mojo built on MAX. It brings the NumPy and SciPy surface to MAX tensors (`TileTensor` and `DeviceBuffer`) and pairs it with a composable numeric type layer (`FloatLike`) so one kernel can produce values, exact derivatives, gradients, Hessians, interval enclosures, complex numbers, or extended precision on both CPU and GPU.

![νMAX architecture overview](diagrams/architecture-overview.excalidraw.svg)

## Choose your starting point

| If you want to... | Start here |
|---|---|
| Install νMAX and run your first CPU, autodiff, and GPU programs | [Quickstart](quickstart.md) |
| Learn the library in order, from tensors to signals and files | [Tutorial](tutorial/01-tensors-and-devices.md) |
| Translate NumPy and SciPy idioms into Mojo | [Coming from NumPy and SciPy](coming-from-numpy-scipy.md) |
| Understand `Static`, `Dynamic`, `TensorView`, and device dispatch | [Tensors and devices](concepts/tensors-and-devices.md) |
| Differentiate through algorithms or swap numeric precision | [Composable numeric types](concepts/composable-types.md) |
| Run and study all 30 end-to-end examples | [Examples gallery](examples/index.md) |
| Browse every function, struct, and trait signature | [API reference](numax/index.html) |

## Tutorial

Six chapters of short complete programs, each with the output it prints.

1. [Tensors and devices](tutorial/01-tensors-and-devices.md)
2. [One function, many answers](tutorial/02-floatlike-and-autodiff.md): derivatives, enclosures and extra precision
3. [Your own kernels](tutorial/03-gpu-kernels-and-fusion.md) on the CPU and the GPU
4. [Linear algebra, dense and sparse](tutorial/04-linear-algebra-and-sparse.md)
5. [Optimization, integrals and ODEs](tutorial/05-optimization-ode-and-quadrature.md)
6. [Signals, statistics and files](tutorial/06-fft-signal-stats-and-io.md)

## Use-case guides

Each guide walks through complete workflows, runnable examples from `examples/`, solver selection tables, and numerical trade-offs for a domain rather than listing symbols in alphabetical order.

| Domain | Guide | Subpackages | Featured examples |
|---|---|---|---|
| Linear systems, eigenproblems, sparse Krylov, tensor contractions | [Linear algebra](guides/linear-algebra.md) | `numax.linalg`, `numax.sparse` | `spectral`, `scipy_surface`, `borrowed_views`, `npy_to_cholesky`, `batched_solve` |
| Unconstrained, constrained, LP/MILP, global search, curve fitting | [Optimization and root finding](guides/optimization.md) | `numax.optimize` | `optimize`, `scipy_surface`, `constrained_optimization` |
| Quadrature, stiff and non-stiff ODEs, boundary value problems | [Integration and differential equations](guides/differential-equations-and-integration.md) | `numax.integrate` | `quadrature`, `ode`, `random_ensemble` |
| Arbitrary-length FFTs, digital filters, spectral estimation, peaks | [FFTs and signal processing](guides/fft-and-signal-processing.md) | `numax.fft`, `numax.signal` | `signal_processing` |
| Reductions, quantiles, distributions, KDE, hypothesis tests, RNG | [Statistics and probability](guides/statistics-and-probability.md) | `numax.stats` | `stats_surface`, `statistics`, `random_ensemble` |
| Splines, scattered grids, KD-trees, hulls, rotations, clustering | [Interpolation, spatial geometry, and clustering](guides/interpolation-spatial-and-clustering.md) | `numax.interpolate`, `numax.spatial`, `numax.cluster` | `clustering` |
| Special functions, error bounds, enclosures, arbitrary precision | [Special functions and precision](guides/special-functions-and-precision.md) | `numax.special`, `numax.mp` | `special_functions`, `activations`, `enclosures` |
| N-D image filters, B-spline transforms, morphology, `.npy`/`.npz` I/O | [Image processing and I/O](guides/image-processing-and-io.md) | `numax.ndimage`, `numax.io` | `image_processing`, `npy_interop`, `npy_to_cholesky` |

## Featured worked examples

- [Examples gallery](examples/index.md): complete index of all 30 runnable programs across `basic/`, `intermediate/`, and `advanced/` with one-line `pixi run` commands.
- [Quantum harmonic oscillator on CPU and GPU](examples/quantum-well.md): one `FloatLike` Hamiltonian yielding $E_0$, Hellmann-Feynman $dE_0/d\omega$, Newton frequency inversion, and a 256-well GPU sweep running $24 \times 24$ `eigh` per thread.
- [Batched GPU solves, softmax, and custom kernels](examples/batched-gpu-solves.md): 4,096 $4 \times 4$ SPD Cholesky solves plus $\partial x / \partial A_{00}$ via `map_blocks`, thread-coarsened `map[gpu=True]`, and a 4-kernel GPU softmax pipeline.
- [2-D wave packets and two-source interference](examples/physics-wave-and-interference.md): `meshgrid` fields, carrier fringe measurement, and exact geometric sensitivities via `Dual`.

## Reference and design

- [Why νMAX](why.md) explains the three claims the library makes, the runnable examples that verify them, and what νMAX leaves out.
- [Architecture](architecture.md) covers the `FloatLike` trait, the fixed-iteration tier-1 invariant, the tensor engine, and package dependency rules.
- [Feature inventory](features.md) lists the complete public surface by subpackage.
- [NumPy/SciPy parity](parity.md) records what is delegated to MAX, extended in MAX's idiom, or intentionally omitted.
- [Performance](performance.md) reports per-processor CPU and GPU measurements on Apple M3 Pro, AMD EPYC + NVIDIA A10G, and Intel Xeon + NVIDIA B200, including where νMAX currently trails LAPACK or cuSOLVER.
