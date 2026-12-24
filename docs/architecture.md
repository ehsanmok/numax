---
title: Architecture
section: Reference
order: 2
summary: Package layout, the FloatLike trait, the fixed-iteration Tier-1 invariant, and the MAX TileTensor engine.
---

# Architecture

> Companion to the top-level [README](../README.md). For what numax is for,
> what it can show that the alternatives cannot, and what it does not
> claim, see [`why.md`](why.md). For what numax absorbs from NumPy/SciPy
> and what it deliberately leaves out -- with the surveyed MAX API surface
> those decisions rest on -- see [`parity.md`](parity.md).

`numax` is built on two co-equal axes:

1. **Composable type layer** -- one kernel written against `FloatLike`
   produces plain SIMD, autodiff, extra precision, or complex arithmetic
   depending on the conformer you instantiate it with.
2. **NumPy/SciPy parity on Mojo, MAX-first** -- MAX's existing
   infrastructure (`TileTensor`, the top-level `linalg`, `nn` and `algorithm`
   roots, `max.algorithm`, `max.gpu`) is the substrate for array-shaped work;
   `numax` adds
   the composable-type layer and the NumPy-named entry surface over it.

## Package layout

Subpackages follow NumPy/SciPy naming, so a NumPy or SciPy import has an
obvious counterpart. Each one re-exports its public surface, and
`numax/__init__.mojo` re-exports all of them, so `from numax import ...`
reaches everything flat and `from numax.linalg import ...` reaches one
subsystem.

```
numax/
  core/         FloatLike + conformers (plain, dual, gradient, compensated,
                decimal, interval, complex), Tensor + ComplexTensor, fluent
                methods, residency-aware auto-device dispatch, elementwise/
                ops/logic/sorting surface
  linalg/       Tensor-tier factorizations, solves, spectral decompositions,
                einsum/einsum_path, advanced (eig, qz, solve_discrete_are,
                eig_banded, expm_frechet), with _array/ holding the
                FloatLike-generic tier of the same names
  sparse/       CPU+GPU CSR/CSC/COO formats, SpMV/SpMM/triangular solve,
                LinearOperator, Krylov solvers (cg, minres, bicgstab, gmres,
                lsqr), sparse eigen/SVD (eigsh, eigs, svds), direct spsolve
  optimize/     minimization (L-BFGS, SLSQP, COBYLA), linprog, milp,
                linear_sum_assignment, differential_evolution, dual_annealing,
                root, least_squares
  integrate/    quadrature (including variable-bound dblquad/tplquad),
                fixed-step and adaptive ODE (RK45, Radau, BDF), solve_bvp
  interpolate/  interp, splines, BSpline, Chebyshev, interpn, scattered
                (RBF, NearestND, LinearND, CloughTocher2D, griddata)
  special/      erf, gamma, beta, bessel, elliptic, lambertw, orthogonal
                polynomials, Faddeeva wofz, activations
  stats/        descriptive statistics, univariate & multivariate distributions,
                hypothesis tests, 1-D & multi-D KDE, random sampling
  fft/          discrete Fourier and trig transforms over Tensor and ComplexTensor
  signal/       convolution, correlation, windows, filters (bessel/butter/
                cheby/ellip, deconvolve), spectral estimators, peaks
  spatial/      cdist/pdist/squareform, Minkowski KDTree, ConvexHull/Delaunay/
                Voronoi, 3-D Rotation & Slerp
  cluster/      kmeans/kmeans2/vq/whiten, hierarchy linkage/fcluster
  ndimage/      n-d filters, affine/rotate/zoom/shift, morphology, measurements
  io/           .npy, .npz archives, delimited text (loadtxt/savetxt), NMX1
```

Dependencies run one way: `core` depends on nothing else in `numax`, every
other subpackage depends on `core`, and the few cross-subpackage edges are
deliberate (`stats` uses `special`'s incomplete gamma and beta,
`integrate` uses `special`'s Legendre roots and `optimize`'s Newton solver,
`interpolate`'s `Array` tier uses `linalg`'s `Array` tier's tridiagonal solve and `interpolate`'s `Tensor` splines use `linalg.banded`'s `solve_banded` and its `Chebyshev.fit` uses `linalg.qr`'s `lstsq`, and `optimize` uses
`linalg`'s `Array` tier's Cholesky for the damped normal equations a least-squares
step solves -- both take the `Array` tier because both are called from
tier-1 kernels). The fifth is newer and runs the other way: `linalg` uses
`fft` for `solve_circulant`, since a circulant matrix is diagonalized by the
DFT and its solve is three transforms and a division rather than an
elimination. `fft` depends on `core` alone, so the edge introduces no
cycle. `signal` depends on `fft` for the same reason in the other
direction: `fftconvolve` is three transforms and a product.

## The trait: `FloatLike`

The trait every kernel in `numax` is written against lives in
[`numax/core/numeric.mojo`](../numax/core/numeric.mojo). It's deliberately small --
enough to build a vectorized special-function library on, and no more.
Every method added is one more thing every future conformer must
implement.

```mojo
trait FloatLike(Copyable, Deinitable):
    @staticmethod
    def one() -> Self: ...
    def __add__(self, rhs: Self) -> Self: ...
    def __mul__(self, rhs: Self) -> Self: ...
    def __neg__(self) -> Self: ...
    def __sub__(self, rhs: Self) -> Self:     # the one with a body:
        return self + (-rhs)                  # `self + (-rhs)`
    def __truediv__(self, rhs: Self) -> Self: ...
    def exp(self) -> Self: ...
    def ln(self) -> Self: ...
    def sqrt(self) -> Self: ...
    def erf(self) -> Self: ...
    def erfc(self) -> Self: ...
    def sin(self) -> Self: ...
    def cos(self) -> Self: ...
    @staticmethod
    def constant(v: Float64) -> Self: ...
    def abs(self) -> Self: ...
    def copysign(self, sign_source: Self) -> Self: ...
    def floor(self) -> Self: ...
    def ceil(self) -> Self: ...
    def trunc(self) -> Self: ...
```

The trait grew only when a kernel genuinely needed a new operation
(`sqrt` was held out for a long time on the "one call site isn't reason
enough" rule until the call sites multiplied AND the `exp(0.5*ln(x))`
workaround turned out to be inaccurate, not merely verbose).

`__sub__` is the exception that costs nothing: it ships with a body rather
than `...`, so it is inherited rather than implemented and no conformer
grew a method. It replaced the `a + (-b)` spelling at 191 call sites, one of
them `Interval.width`, whose docstring said `hi - lo` while its body could
not. `__pow__` and comparisons stay out -- powers genuinely want
`exp(k*ln(x))` here, and per-lane comparison is what the branchless
`max_of`/`min_of`/`ge_indicator`/`blend` helpers exist to avoid.

### Two tiers

The invariant above is what makes every kernel here GPU-launchable, and it
is absolute for `FloatLike`-generic code. It also rules out a large part of
SciPy: root finding to a tolerance, adaptive quadrature, adaptive ODE step
control, pivoting, and sorting all need to branch on data or to iterate
until something converges.

Rather than erode the rule one exception at a time, numax states two tiers
and declares which one every function is in:

| | types | iteration | guarantee |
|---|---|---|---|
| **Tier 1** | `FloatLike`-generic | fixed count, no per-lane branching | launches inside a GPU thread unmodified |
| **Tier 2** | `SIMD`-only, host | may loop to a tolerance, may branch on data | none about GPU |

Every module declares its tier in its own docstring, so the split is
readable from the source rather than inferred. Tier 1 is the conformers,
the special functions, the FFT, `numax.integrate`'s `Array` tier's `rk4`/`dopri5` (fixed-step),
`numax.integrate`'s `Array` tier's `gauss_legendre`, the distributions, and `numax.optimize.solve`'s
fixed-iteration `newton`/`halley`/`bisection`. Tier 2 is the NumPy-named
surface over `Tensor` -- the elementwise math, the comparisons, sorting,
the statistics reductions (tier 2 in *shape*, since they branch on no
data but make no launchability promise to a `FloatLike` caller; they do
run on either processor, through MAX's `rowwise` and `elementwise`), the
array manipulations and file I/O -- plus
`numax.optimize.optimize` and `numax.integrate.integrate`, which converge
to a tolerance. `numax.core.functional` is the boundary itself and declares per
function: there, a compile-time shape carries the guarantee and takes
`gpu=True` while a run-time one cannot, since a shape the compiler cannot
see cannot become an `enqueue_function` signature. **That limit is
`numax.core.functional`'s, not the library's.** The NumPy-named surface
launches through `max.algorithm.elementwise` instead, which computes its
grid from a run-time `Coord`, so a `Dynamic` reaches the device there --
the routed-surface section below has the policy.

`numax.stats.median` and `mode` are the nearest thing to an exception, and
they are not one: they reach MAX's own sort, which has data-dependent
control flow, from `SIMD`-only code. The rule governs what numax writes
*inside the trait*.

Three rules govern the boundary. The tier is **declared**, in the module
docstring and in the function's own, so a reader at a call site never has
to audit a body to learn whether it can be launched. **Tier 1 never calls
tier 2** -- the dependency runs one way, because a tier-1 kernel that
reaches a convergence loop silently loses the property that justifies the
whole spine. And where both make sense, **both ship, cross-referenced**:
a fixed-iteration `newton` and a converge-to-tolerance one are siblings,
not replacements.


## The conformers

| Type | What you get |
|---|---|
| `SIMD[dtype, width]` | The hardware vector itself, conforming to `FloatLike` through a retroactive `__extension` in `numax/core/numeric.mojo`. No wrapper type. |
| `Dual[Inner: FloatLike]` | Forward-mode AD: value paired with derivative, propagated by the chain rule. Nests (`Dual[Dual[SIMD[...]]]`) for second derivatives. |
| `Compensated[dtype, width]` | Double-double arithmetic -- `value` + `error`, recovering rounding error `dtype` alone would discard. |
| `Decimal[width, scale]` | Exact base-10 fixed-point: `0.1 + 0.2 == 0.3` exactly. Different problem than `Compensated`, not a replacement. |
| `Complex[Inner: FloatLike]` | Complex number over any other conformer -- `Complex[Dual[SIMD[...]]]` differentiates holomorphically for free. |
| `Gradient[Inner: FloatLike, n_vars: Int]` | `Dual`'s multi-input counterpart: full gradient vector from one call. Nests with `Dual` for Hessian columns. |
| `Interval[Inner: FloatLike]` | Bounds instead of a value: run a kernel over `[lo, hi]` and get the range. Not a rigorous enclosure (no directed rounding on SIMD/GPU); `inflate` is the manual widening. `sin`/`cos` detect an enclosed peak or trough via `floor` and return a tight bound rather than the trivial `[-1, 1]`. |

Each conformer's module docstring carries its design rationale and
documented limitations; `tests/` has the numerical margins.

## The fixed-iteration invariant

Inherited everywhere: **no `FloatLike`-generic kernel in `numax` runs a
data-dependent number of iterations, and none branches per lane.** A `Self` may hold a SIMD vector whose lanes disagree
about which branch they want or whether a series has converged, and there
is no `select`-like primitive on `FloatLike` to resolve that per lane.
So a fixed amount of uniform work is done instead, and per-lane selection
is an arithmetic `0`/`1` blend built from `copysign` (see
`max_of`/`min_of`/`ge_indicator`/`blend` in `numax/core/numeric.mojo`).

The cost is accuracy at the extremes of a domain (documented per
function); the benefit is that **every kernel here is launchable inside
a GPU thread unmodified**. Adaptive-tolerance variants are deliberately
out of scope, not missing.

## The `numax.core.functional` layer

[`numax/core/functional.mojo`](../numax/core/functional.mojo) drives a `FloatLike` kernel
across MAX's `TileTensor` -- the same tensor type used for both CPU- and
GPU-resident data -- instead of a hand-rolled pointer loop. CPU or GPU
is picked with one `gpu: Bool` compile-time parameter rather than two
differently-named functions.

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

`map_kernel`/`map_deriv` take the kernel itself. The primitives under them
take a raw-SIMD `step`: `map` (unary + binary), `reduce`, `reduce_block_gpu`,
`reduce_rows`, `broadcast_op_rows`, `reduce_axis` (any rank, any axis),
`broadcast_op_axis`. `map_threaded` distributes the same `step` across
CPU cores via `max.algorithm.elementwise[target="cpu"]`.

`step`/`combine` are plain, non-capturing functions passed as
compile-time parameters on both the CPU and GPU paths -- required for
the GPU path to work through `DeviceContext.enqueue_function`, and kept
the same shape on CPU so `map` has one signature instead of two.

## GPU

A GPU kernel in Mojo is a plain function; `DevicePassable` only
constrains values crossing the host/device boundary as kernel arguments,
not what a kernel builds internally. Every `FloatLike` conformer here
is built entirely from `SIMD` fields with no pointers or allocations of
its own, so all of them -- including `Compensated`, once its `exp()`
coefficients moved to compile-time `dtype`-native constants instead of
a runtime `float64` table -- run inside a kernel body unchanged.

`examples/advanced/gaussian_gpu.mojo` imports the exact same `gaussian`, `SIMD`,
and `Dual` the CPU example does and drives them with `map[gpu=True]`
instead of `map[gpu=False]`. **No `FloatLike` kernel needed an edit to
become GPU-launchable.** That's the benefit the fixed-iteration invariant
buys.

Two things differ between the devices the code has been run on (Metal on an
M3 Pro, CUDA on an A10G) and are worth knowing before reading a device
result. A `TileTensor` `load`/`store` of width `w` assumes vector alignment
on CUDA, so a wide access at an odd offset faults where Metal and the host
tolerate it; the blocked factorizations check the address at run time and
take the wide path only when it is aligned (`numax/linalg/common.mojo`,
`_vector_aligned`), because forcing element alignment everywhere cost 20% on
the A10G Cholesky. And `float32` `sin`/`cos`/`log` compile to NVIDIA's
`.approx.ftz` forms, so `sin(1e-10)` is exactly 0 and a log of an exact zero
is `-inf` where a libm would give a finite value; kernels clamp before the
log and `firwin`'s center tap is its defining value, not `sin(x) / x`.
Both are logged with standalone repros in
`.cursor/upstream-repros/max-feedback.md` (3.12, 3.13).

## The NumPy/SciPy parity surface

Modules that fill NumPy/SciPy-shaped gaps, each picked because MAX ships no
usable equivalent. [`parity.md`](parity.md) has the disposition table and the
survey of what MAX does ship.

- **`numax.core.tensor`** — creation and manipulation over a `Tensor` that owns its
  storage, because a bare `TileTensor` is a view and dangles once the function
  that built it returns. The storage is a MAX `DeviceBuffer`, so the
  `DeviceContext` decides host or device memory and `.tile()` yields the same
  `TileTensor` either way; the context is the last argument of every factory
  and optional, so a host-only program never names one. Element access is
  `a[i]` flat or `a[r, c]` on a rank-2 tensor, and in bulk goes through
  `to_host`/`copy_from_host`: on CUDA `unsafe_ptr()` returns a device pointer
  and a host read segfaults. `Tensor` is `Writable`, so `print(a)` works.
  The view seam is cheap downward and a copy upward: `.tile()` hands out a
  pointer plus a layout, `Tensor.from_tile` copies, and no constructor takes
  a `TileTensor` at all, because a view owns nothing to adopt.
  `Tensor` conforms to `TensorLike` (`numax/core/tensorlike.mojo`), the
  bound every `Tensor`-tier routine takes its tensors through, and so does
  `TensorView`, a borrowed `TileTensor` plus its device: one generic routine,
  `def f[T: TensorLike](a: T)`, runs on a whole tensor or on
  `TensorView(a.tile().tile[4, 4](0, 0), a.context())` without a copy. `tile()`
  borrows `self` at the mutability of the binding (`ref self`, origin
  tracked), so a read-only routine can take a `Tensor` by borrow and still
  view it. A closure that captures the tile keeps the tensor alive until
  the launch is made, which is why the drivers never erase an origin to
  get one. A blocked factorization passing two views of one matrix keeps
  the first tracked and marks the second (`_second_view`,
  `numax/linalg/panel.mojo`), and a kernel named to `enqueue_function`
  spells `MutAnyOrigin`, to which MAX's implicit cast erases. `Tensor` is
  `DevicePassable` with that erased view as its `device_type`, so
  `enqueue_function` takes the tensor itself.
  `to_array`/`to_tensor` are the seam to the `Array[T, n]` half of the
  library. Lifting is generic over the conformer; lowering names it, because
  `FloatLike` builds a value from a `Float64` and offers no way back out.
  Three lowerings ship -- `SIMD` to one tensor, `Dual` to a
  `(value, derivative)` pair, `Gradient[.., n_vars]` to a value plus its
  partials rank-1 in `(variable, element)` order -- which is the set whose
  components are each themselves a tensor.
- **`numax.core.ops`, `numax.core.elementwise`, `numax.core.logic`** — arithmetic and
  operators on `Tensor`, the elementwise math surface, and comparisons
  returning `Static[DType.bool]`. `SIMD`-only and tier 2 in shape, but
  **not host-only in fact**: all three are driven by the private
  `numax.core._drive`, which takes a `gpu: Bool = False` last parameter on
  every routine and launches `max.algorithm.elementwise` at `target="gpu"`,
  at `target="cpu"` above `1 << 16` elements, and as a serial SIMD loop
  below it, where thread dispatch loses. `elementwise` computes its grid
  from a run-time `Coord`, so a `Dynamic` reaches the device exactly as a
  `Static` does and there is one signature per name. The operators
  themselves (`+`, `-`, `*`, `/`) have no parameter list to spell
  `[gpu=True]` in, so they forward at the default; a device tensor through
  one of them takes the retained host walk and one line on `stderr` naming
  the fast spelling.
- **`numax.stats`** — whole-tensor reductions, every one taking a `Tensor`
  and every one of them now a MAX `algorithm.reduce_op` monoid under its
  `rowwise` scaffolder: `sum`/`prod`/`min`/`max` through
  `ReduceSum`/`ReduceProduct`/`ReduceMin`/`ReduceMax`,
  `mean`/`variance`/`stddev` through `Welford`, and the whole-tensor
  `argmax`/`argmin` through `ArgMax`/`ArgMin`, which carry the index beside
  the value so numax writes no comparison logic. The *axis-wise*
  `argmax`/`argmin` stay on `nn.argmaxmin`, MAX's only axis-taking entry
  point, and only at the innermost axis, which is the only one it accepts; the quantiles, histograms,
  correlation family, shape statistics and hypothesis tests as host-side
  routines over a `Tensor` (each a few sums and a distribution tail); and the
  distributions as nine `scipy.stats`-shaped namespaces (`norm.cdf`,
  `chi2.ppf`, ...) with `Tensor` overloads driven through `map`. `mean`/`variance`/`stddev`/`cumsum` also have a
  `FloatLike`-generic form over `List[T]`, so calling them at `Compensated`
  recovers precision a long summation loses at `SIMD` — the one place this
  surface and the composable-type spine meet.
- **`numax.linalg`** — dense linear algebra at two tiers sharing one set of
  names, one tier per import. `numax.linalg` is the `Tensor` tier: `matmul`,
  `matvec` and `batched_matmul` are MAX kernels outright, and
  `cholesky`/`lu_factor`/`qr_factor`/`solve` are blocked so their cubic term
  is a matrix product and goes back to MAX.
  The spectral decompositions -- `sytrd`, `eigh`/`eigvalsh`, `svd`/`svdvals`,
  `hessenberg`, `eigvals`, `schur` and the matrix functions on the Schur
  form -- are here too, their reductions blocked through the same GEMM and
  their band iterations on the host, tier 2 and declared.
  `numax.linalg`'s `Array` tier is the `Array[T, n*n]` tier — the same operations
  `FloatLike`-generic and register-resident, where the point is
  differentiability rather than speed: MAX's kernels are monomorphic in a
  raw `dtype`, so no `Dual` passes through them. The flat surface exports the `Tensor` tier only, so a
  file wanting both aliases one; `to_tensor`/`to_array` cross between them.
- **`numax.io`, `numax.stats.random`** — `nmx.save`/`nmx.load`, a binary format
  of numax's own since MAX ships no array I/O, plus `numpy.save`/`numpy.load`
  for `.npy` interchange, so a program ported from NumPy can ingest the files
  it already has; and sampling from MAX's Philox stream on the host or the
  device (`gpu=True`), the same tensor either way, with `Generator` for a
  named stream and no `Random[FloatLike]` conformer, because RNG is not
  differentiable.

## Static and runtime shapes

`numax.core.functional`'s walks originally required `all_dims_known`, because they
flatten with `TileTensor.coalesce()` and `coalesce()` is itself constrained
to statically-shaped storage. That is what `enqueue_function` needs: a
kernel reaching it must have its entire type resolved before the launch,
and a runtime extent is not part of the type. It is not what *the device*
needs -- `max.algorithm.elementwise` computes its grid from a run-time
`Coord`, so a run-time-shaped tensor launched through it runs on the GPU
exactly as a statically-shaped one does. That is the route
`numax.core._drive` takes for the NumPy-named surface and `numax.stats`'s
distributions.

It is also why nothing could express a reshape to a computed shape, a
boolean mask, or any operation whose output extent depends on input
*values*. `row_major(Coord(3, 4))` builds exactly that tensor --
`is_row_major=True`, `all_dims_known=False` -- and `coalesce()` rejects it.

`map` (unary and binary) and `reduce` therefore each have two overloads
under the same name, selected by `where` clauses that are exact negations
of each other:

| | shape | flattening | GPU |
|---|---|---|---|
| static overload | `row_major[n]()`, comptime | `coalesce()` | yes, via `gpu=True` |
| runtime overload | `row_major(Coord(n))`, runtime | rank-1 layout over the same pointer | yes, through `elementwise`; `enqueue_function` on `map` stays static |

The runtime overload flattens by *construction* rather than by
`coalesce()`: a row-major tensor's elements are already contiguous, so a
rank-1 `row_major(Coord(n))` layout over the same pointer addresses the
same memory in the same order. That is all `coalesce()` does for a
row-major input -- it just insists on proving the shape at compile time
first.

**There is no second owning tensor type.** Both overloads take a
`TileTensor`, which is the type every MAX kernel accepts; a parallel numax
array type would have to be converted at every boundary into MAX. The
compile-time/runtime distinction lives in the *layout*, where MAX already
put it, not in a numax-owned wrapper. `TensorView` is not a second owner either:
it is a `TileTensor` with the device it lives on attached, so that the
`TensorLike` bound has a borrowed conformer beside the owned one. Making
`Tensor` *be* a `TileTensor` with an owning engine is not expressible --
MAX's `TensorEngine` is borrowed-only and `TileTensor` is unconditionally
`TrivialRegisterPassable`, which Mojo will not let a conformance make
conditional -- and `numax/core/tensorlike.mojo` records the reasoning.
