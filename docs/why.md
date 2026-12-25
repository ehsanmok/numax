---
title: Why νMAX
section: Reference
order: 1
summary: Positioning, runnable proofs for each claim, and what νMAX intentionally does not claim.
---

# Why numax

numax is a Mojo library on MAX for writing a numerical algorithm once, against a
numeric type, and running it unchanged as a value, a derivative, a bound or a
higher-precision result. It runs on the CPU's SIMD lanes or inside one GPU
thread, with NumPy's and SciPy's names on the surface.

The elementwise benchmarks are good, but they are secondary. What no other
library puts in one place is the combination of the three claims below. Each
names a runnable file that proves it.

## Three claims, each with its proof

### 1. Whole algorithms inside a kernel, at any numeric type

A decomposition, an ODE integrator or a Newton solve runs inside one GPU thread,
and across SIMD lanes on the CPU, from the same source.

- [`quantum_well.mojo`](../examples/advanced/quantum_well.mojo) runs a 24x24
  eigensolve per GPU thread over 256 wells. The same function gives the energy,
  its derivative at `Dual`, and the frequency that hits a target energy through
  `newton`.
- [`ode.mojo`](../examples/advanced/ode.mojo) integrates 1024 trajectories, one
  `rk4` per thread, with the sensitivity to the initial condition at `Dual`.
- [`batched_solve.mojo`](../examples/advanced/batched_solve.mojo) solves 4096
  SPD 4x4 systems through `map_blocks`, with `dx/dA00` for each.

This works because tier-1 code has a fixed iteration count and no per-lane
branch. [`architecture.md`](architecture.md) describes the tiers. It suits
batched small factorizations, parameter sweeps, per-trajectory ODE solves, and
an optimizer inside an outer simulation.

### 2. Derivatives, bounds and precision through SciPy's algorithms, with no adjoint rule written

The numerical method itself is written against `FloatLike`, so it takes on the
type's meaning along with your own expression. Where SciPy falls back on finite
differences, the same kernel here returns the exact derivative.

- `Dual` goes through `det`, `cholesky`, `solve`, `qr`, `eigh` and `lstsq`:
  [`test_linalg.mojo`](../tests/linalg/test_linalg.mojo),
  [`npy_to_cholesky.mojo`](../examples/intermediate/npy_to_cholesky.mojo).
- It also goes through integrals and special functions:
  [`quadrature.mojo`](../examples/intermediate/quadrature.mojo),
  [`special_functions.mojo`](../examples/intermediate/special_functions.mojo).
- Types nest. `Gradient[Dual[Float64], n]` is a Hessian and
  `Complex[Dual[Float64]]` differentiates holomorphically:
  [`hessian.mojo`](../examples/basic/hessian.mojo),
  [`complex.mojo`](../examples/basic/complex.mojo).
- `Interval` and `Decimal` go through special functions, within the limits
  below: [`enclosures.mojo`](../examples/intermediate/enclosures.mojo).

### 3. The missing `scipy` for MAX, built MAX-first

MAX ships matrix products, reductions, padding, top-k and an inverse real FFT on
`TileTensor`. It ships no factorization, eigensolver, forward FFT, quadrature,
optimizer or distribution, and numax adds those.

Before any kernel is written, MAX is searched and the result recorded in
[`parity.md`](parity.md). What MAX has, numax calls. What it lacks is written in
MAX's idiom, with the `O(n^3)` work sent back to `linalg.matmul`. Only the
`Array[T, n]` tier that carries the conformers is numax's own design. There is
no per-vendor code: `rg has_nvidia numax/` is empty.

## Against the alternatives

Each alternative has some of these capabilities. numax's value is the
intersection.

| Alternative | Where it is ahead | numax's distinction |
|---|---|---|
| NumPy/SciPy | maturity, breadth, dynamic indexing, sparse, the ecosystem | compiled kernels on any device; the algorithm, not only the expression, is polymorphic in its numeric type |
| CuPy | a mature CUDA drop-in with cuBLAS, cuFFT, cuSOLVER, cuSPARSE behind it | vendor-neutral through MAX; algorithms run *inside* kernels rather than being dispatched to opaque ones |
| JAX | reverse mode, `vmap`, sharding, program transformations | semantics as Mojo types (`Interval`, `Compensated`, `Decimal` have no JAX analogue); traced by the compiler, ahead-of-time |
| PyTorch | reverse mode, the neural-network ecosystem | scientific-computing scope; explicit kernel construction |
| Julia + ForwardDiff (+ CUDA.jl) | the same generic-numerics model, nestable duals, a richer AD ecosystem | one device story across vendors via MAX; a *declared* per-function GPU-launchability tier; a SciPy-shaped catalogue in one AOT-compiled systems language |
| Arb/FLINT | rigorous ball arithmetic, arbitrary precision | enclosures compose with the kernel architecture, with the soundness caveat stated below |
| Numba/Triton | flexible custom compilation and kernel authoring | a library of algorithms, not a kernel-authoring tool |

ForwardDiff's dual numbers do run inside CUDA.jl kernels over `StaticArrays`, so
numax does not claim that primitive. It claims the combination: one kernel
across CPU lanes and Metal, CUDA or ROCm threads, a documented launch guarantee
per function, and NumPy's and SciPy's names, in a language with no JIT.

## What numax does not claim

- LAPACK's or pocketfft's speed everywhere. The spectral decompositions,
  the FFT and most factorizations are slower than the established CPU libraries;
  [`performance.md`](performance.md) has the numbers.
- A fast GPU spectral path. The routines run on the device and match the host at
  `float32`, but their band iterations stay on the host.
- A drop-in NumPy or CuPy replacement. There is no fancy indexing, no owned
  slicing and no dtype promotion; `astype` is explicit.
- Every SciPy operation at every conformer. A `Tensor` holds machine scalars, so
  the conformers live on `Array[T, n]`.
- Training-scale autodiff. `grad` differentiates in reverse but unrolls at
  compile time, which suits tens of parameters and a few hundred operations.
  Past that it runs at `Gradient`, whose cost grows with the number of inputs.
  Nothing differentiates a function of whole `Tensor`s.
- Sound interval arithmetic. Bounds are computed in round-to-nearest, and
  `inflate` is the opt-in widening. Some kernels give no useful bound: Lanczos'
  `gamma` yields `[nan, nan]` at `Interval`.
- Distributed execution. numax runs on one device; multi-node and multi-GPU
  communication is out of scope.
- ROCm numbers. ROCm is reached through `linalg.matmul`'s dispatch, but nothing
  on any page is an AMD measurement.
- Stability. numax is young and experimental, and APIs may change. It requires
  `max-core ==26.8` and `mojo >=1.3.0,<2.0.0`.
