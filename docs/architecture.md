---
title: Architecture
section: Reference
order: 2
summary: Package layout, the FloatLike trait, the fixed-iteration Tier-1 invariant, and the MAX TileTensor engine.
---

# Architecture

How numax is put together. For what it is for and what it does not claim, see
[`why.md`](why.md).

numax has two axes. The first is a composable type layer: one kernel written
against the `FloatLike` trait computes a value, a derivative, a bound or a
higher-precision result, depending on the type it is instantiated with. The
second is a NumPy- and SciPy-named surface over MAX, which uses `TileTensor`,
`linalg`, `nn`, `algorithm` and `max.gpu` for array-shaped work.

## Package layout

Subpackages follow NumPy and SciPy naming. `from numax import ...` reaches the
common surface flat, and `from numax.linalg import ...` reaches one subsystem.
`numax.ndimage` is a qualified import only, because its `convolve` and
`correlate` mean something different from `numax.signal`'s.

Every subpackage depends on `core`, and `core` depends on none of them. The
other dependencies are:

| Package | Holds | Also depends on |
|---|---|---|
| `core` | `FloatLike` and its conformers, `Tensor`, `ComplexTensor`, elementwise math, sorting | nothing |
| `special` | special functions, orthogonal polynomials, activations | |
| `fft` | Fourier and trigonometric transforms | |
| `linalg` | factorizations, solves, spectral decompositions, `einsum` | `fft` (`solve_circulant`) |
| `sparse` | CSR/CSC/COO, products, Krylov and direct solvers | `linalg` (dense spectral routines) |
| `optimize` | minimization, root finding, least squares, LP and MILP | `linalg` |
| `integrate` | quadrature, ODE solvers, `solve_bvp` | `special` (Legendre), `optimize` (Newton), `linalg` (LU) |
| `stats` | reductions, distributions, tests, KDE, sampling | `special`, `linalg` |
| `signal` | convolution, filters, spectral estimators, peaks | `fft`, `linalg`, `stats` |
| `spatial` | distances, `KDTree`, hulls, Delaunay, rotations | |
| `interpolate` | splines, Chebyshev, gridded and scattered data | `linalg`, `spatial` |
| `cluster` | k-means, hierarchical linkage | `spatial`, `stats` |
| `ndimage` | n-d filters, geometric transforms, morphology | |
| `io` | `.npy`, `.npz`, delimited text, NMX1 | |

## The `FloatLike` trait

The trait lives in [`numax/core/numeric.mojo`](../numax/core/numeric.mojo). It
is small because every method is one more thing each conformer must implement:

- construction: `one`, `constant`
- arithmetic: `+`, `-`, `*`, `/` and negation (subtraction has a default body)
- functions: `exp`, `ln`, `sqrt`, `erf`, `erfc`, `sin`, `cos`
- sign and rounding: `abs`, `copysign`, `floor`, `ceil`, `trunc`

It has no `__pow__`; write `exp(k*ln(x))`. It also has no comparisons and no
`select`, because a value may be a SIMD vector whose lanes disagree. Use the
branchless helpers `max_of`, `min_of`, `ge_indicator` and `blend` from the same
module.

## The conformers

| Type | What it computes |
|---|---|
| `SIMD[dtype, width]` | The hardware vector itself, with no wrapper type. |
| `Dual[Inner]` | Value and derivative, by forward-mode AD. `Dual[Dual[...]]` gives second derivatives. |
| `Gradient[Inner, n_vars]` | Value and all partials in one call. Nested over `Dual`, it gives Hessian columns. |
| `Compensated[dtype, width]` | Double-double arithmetic: `value` + `error`. |
| `Decimal[width, scale]` | Exact base-10 fixed point: `0.1 + 0.2 == 0.3`. |
| `Complex[Inner]` | Complex arithmetic over another conformer. `Complex[Dual[...]]` differentiates holomorphically. |
| `Interval[Inner]` | Bounds on the result over `[lo, hi]`. Not a rigorous enclosure, since there is no directed rounding; `inflate` widens by hand. |

Each conformer is built from `SIMD` fields with no pointers or allocations, so
all of them run inside a GPU kernel. Their module docstrings give the design
rationale and limitations.

## Two tiers and the fixed-iteration invariant

No `FloatLike`-generic kernel runs a data-dependent number of iterations, and
none branches per lane. Each does a fixed amount of uniform work and selects
with an arithmetic `0`/`1` blend built from `copysign`. That makes every such
kernel launchable inside a GPU thread unmodified. The cost is accuracy at the
extremes of a domain, which each function documents.

The invariant rules out tolerance-driven root finding, adaptive quadrature and
step control, pivoting and sorting. Those are a second tier:

| | Types | Iteration | GPU guarantee |
|---|---|---|---|
| Tier 1 | `FloatLike`-generic | fixed count, no per-lane branching | launches inside a GPU thread unmodified |
| Tier 2 | `SIMD`-only, host | may loop to a tolerance or branch on data | none |

- Tier 1 is the conformers, the special functions, the distributions, and the
  `Array`-tier routines such as `rk4`, `gauss_legendre`, `newton` and
  `cholesky` over `Array[T, n*n]`.
- Tier 2 is the NumPy- and SciPy-named surface over `Tensor`, plus the
  converge-to-tolerance solvers. Many of its routines still run on the device
  through MAX kernels; they only make no promise about running inside a thread.

Every module and function docstring declares its tier. Tier 1 never calls tier
2, because a kernel that reached a convergence loop would lose the launch
guarantee. Where both forms are useful, both ship and cross-reference each
other, as `newton` and `newton_tol` do.

## Tensors

`Tensor` owns a MAX `DeviceBuffer`. The `DeviceContext` passed last to a factory
decides whether that is host or device memory, and leaving it out means the
host. `TensorView` borrows a `TileTensor` together with the device it lives on.
Both implement `TensorLike`, the bound `Tensor`-tier routines take their
arguments through, so one routine accepts a whole tensor or a sub-block without
a copy.

- `.tile()` borrows the `TileTensor` that MAX kernels accept. Going the other
  way, `Tensor.from_tile` copies, because a view has no storage to hand over.
- `to_host` and `copy_from_host` are the bulk element access. On CUDA,
  `unsafe_ptr()` is a device pointer and reading it from the host segfaults.
- `to_tensor` and `to_array` cross to the `Array[T, n]` tier. A `Tensor` holds
  machine scalars, so `SIMD` lowers to one tensor, `Dual` to a
  `(value, derivative)` pair, and `Gradient` to a value plus its partials in
  `(variable, element)` order.

Where the two tiers share a name, such as `cholesky` or `solve`, it is one
overloaded function and the argument picks the tier.

## Mapping kernels: `numax.core.functional`

[`numax/core/functional.mojo`](../numax/core/functional.mojo) drives a kernel
across a tensor. One compile-time `gpu: Bool` parameter picks the processor:

```mojo
from max.gpu.host import DeviceContext
from numax import gaussian, linspace, map_deriv, map_kernel

def main() raises:
    # CPU: native SIMD width, threaded above a size threshold.
    var xs = linspace[4096, DType.float32](-2, 2)
    var ys = map_kernel[gaussian](xs)

    # GPU: the same kernel, one thread per element.
    var gx = linspace[4096, DType.float32](-2, 2, ctx=DeviceContext())
    var gy = map_kernel[gaussian, gpu=True](gx)
    var pair = map_deriv[gaussian, gpu=True](gx)  # values and derivatives
```

`map_kernel` and `map_deriv` take the `FloatLike` kernel itself. Under them are
primitives that take a raw-SIMD `step`: `map`, `reduce`, `reduce_block_gpu`,
`reduce_rows`, `reduce_axis`, `broadcast_op_rows` and `broadcast_op_axis`.
`map_blocks` hands each lane or thread a whole small problem, and
`map_threaded` spreads a CPU walk across cores. Each `step` is a non-capturing
function passed as a compile-time parameter, which
`DeviceContext.enqueue_function` requires.

## How work reaches the GPU

There are three routes, and none contains per-vendor code:

- Your own kernel goes through `numax.core.functional` with `gpu=True`.
- The NumPy-named elementwise surface goes through
  `max.algorithm.elementwise`. On the host, the same call is a serial SIMD loop
  for small tensors and multithreaded for large ones.
- Reductions and dense linear algebra go to MAX's own kernels:
  `algorithm.reduce_op` for reductions and `linalg.matmul` for the cubic term
  of the blocked factorizations. The band iterations of the spectral
  decompositions stay on the host.

[Tensors and devices](concepts/tensors-and-devices.md) covers which routines
need `gpu=True` and what happens on a residency mismatch.

Two CUDA behaviors differ from Metal and the host. A `TileTensor` `load` or
`store` of width `w` assumes vector alignment, so a wide access at an odd offset
faults; the blocked factorizations check the address at run time. And `float32`
`sin`, `cos` and `log` compile to NVIDIA's `.approx.ftz` forms, so `sin(1e-10)`
is exactly 0 and the log of an exact zero is `-inf`. Clamp before taking a log.

## Static and runtime shapes

A `Static` tensor carries its extents in the type; a `Dynamic` one carries them
as run-time integers. Both are the same `Tensor` struct with a different MAX
layout, so there is no second owning type to convert between.

`map` and `reduce` each have an overload for both, selected by the layout:

| Overload | Shape | Launch |
|---|---|---|
| static | `row_major[n]()` | host, or a GPU kernel through `enqueue_function` |
| runtime | `row_major(Coord(n))` | host only |

`enqueue_function` needs the kernel's whole type resolved before the launch, and
a run-time extent is not part of the type. The limit applies only to
`numax.core.functional`. `max.algorithm.elementwise` computes its grid from a
run-time `Coord`, so the NumPy-named surface and the distributions run a
`Dynamic` on the device exactly as they do a `Static`.

## NumPy and SciPy coverage

[`features.md`](features.md) lists every public name. [`parity.md`](parity.md)
records what MAX ships, and what numax delegates to it, adds or leaves out.
Measurements are in [`performance.md`](performance.md).
