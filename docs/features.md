---
title: Feature inventory
section: Reference
order: 3
summary: Complete inventory of the public νMAX surface organized by subpackage.
---

# Features

Complete inventory of what ships in [`numax/`](../numax/), walking
[`numax/__init__.mojo`](../numax/__init__.mojo) plus each subpackage. Every
entry is part of the public surface: `from numax import <name>` reaches all of
it flat, and `from numax.<subpackage> import <name>` reaches one subsystem.
Anything prefixed `_` is internal and excluded.

For what numax is for and what it does not claim, see [`why.md`](why.md).
For the design rationale — the trait, the fixed-iteration invariant, the
tensor/GPU layer — see [`architecture.md`](architecture.md). For what numax
absorbs from NumPy/SciPy, routes to MAX, or leaves out, see
[`parity.md`](parity.md). Rendered API docs:
<https://ehsanmok.github.io/numax/>.

- [One import: `numax.prelude`](#one-import-numaxprelude)
- [The trait and its conformers](#the-trait-and-its-conformers)
- [The two tiers](#the-two-tiers)
- [`numax.core` — the tensor engine](#numaxcore--the-tensor-engine)
- [`numax.core` — arrays and the NumPy-named surface](#numaxcore--arrays-and-the-numpy-named-surface)
- [`numax.special`](#numaxspecial)
- [`numax.linalg`](#numaxlinalg)
- [`numax.optimize`](#numaxoptimize)
- [`numax.integrate`](#numaxintegrate)
- [`numax.interpolate`](#numaxinterpolate)
- [`numax.fft`](#numaxfft)
- [`numax.signal`](#numaxsignal)
- [`numax.stats`](#numaxstats)
- [`numax.io`](#numaxio)
- [Where rank stops](#where-rank-stops)
- [Accuracy](#accuracy)

## One import: `numax.prelude`

```mojo
from numax.prelude import *
```

brings the conformers, `Tensor` with its creation and manipulation surface,
the elementwise math and comparisons, `pi`/`e`, the `to_array`/`to_tensor`
seam, and the entry points of `numax.special`, `numax.linalg`,
`numax.stats`, `numax.integrate`, `numax.fft` and `numax.io` that a program
reaches for first.

What it leaves out, on purpose:

| Excluded | Why | Reach it as |
|---|---|---|
| `sum`, `prod`, `min`, `max` | Shadow Mojo builtins. A module-level definition *replaces* the builtin for the importing file rather than overloading it, so a star import carrying them would break `min(1, 2)` in the caller's own code | `from numax.stats import sum` |
| `abs`, `all`, `any`, `round`, `copysign` | Same | `from numax import abs` |
| `norm`, `expon`, `gamma`, `chi2`, `beta`, `t`, `f`, `poisson`, `binom` | The distribution namespaces: `gamma` and `beta` collide with the special functions of those names | `numax.stats.norm.cdf(...)` |

`from numax import ...` is the full flat surface and `from numax.<sub>
import ...` is one subsystem; the prelude is the convenience over both, not
a replacement for either.

## The trait and its conformers

`FloatLike` ([`numax/core/numeric.mojo`](../numax/core/numeric.mojo)) is
small: `+ * / -`, `exp`, `ln`, `sqrt`, `erf`, `erfc`, `sin`, `cos`, `abs`,
`copysign`, `floor`, `ceil`, `trunc`, `one()`, `constant()`. Every kernel in
the library is written against it once, and the conformer you instantiate
decides what a call returns.

| Type | What you get | Where |
|---|---|---|
| `SIMD[dtype, width]` | Ordinary `SIMD`, at hardware speed — the baseline every kernel runs at unless you ask for something else. `map` over a `SIMD` kernel measures 0.998x a hand-written raw-SIMD loop | [`core/numeric.mojo`](../numax/core/numeric.mojo) |
| `Dual[Inner]` | Forward-mode autodiff: `f(x)` and `f'(x)` from one call, by the chain rule built into the arithmetic. Nests for second derivatives | [`core/dual.mojo`](../numax/core/dual.mojo), [`gaussian.mojo`](../examples/basic/gaussian.mojo) |
| `Gradient[Inner, n_vars]` | Every `∂f/∂xᵢ` from one call, forward-mode, at a cost that grows with `n_vars`. Over `Dual` it is a full Hessian and Hessian-vector products. It is the conformer to hold a value and its partials together; for a gradient alone, `grad` is faster | [`core/gradient.mojo`](../numax/core/gradient.mojo), [`hessian.mojo`](../examples/basic/hessian.mojo) |
| `Compensated[dtype, width]` | A value carried as `a + b`, with `b` holding the rounding error `a` lost — roughly double `dtype`'s precision, same algorithm | [`core/compensated.mojo`](../numax/core/compensated.mojo), [`statistics.mojo`](../examples/intermediate/statistics.mojo) |
| `Decimal[width, scale]` | Exact base-10 fixed point (`0.1 + 0.2 == 0.3`), scoped to modest magnitudes and single-digit `scale`; the transcendentals are fixed-iteration series rounded to that grid, so `gamma` lands within a few parts in ten thousand at `scale = 6` | [`core/decimal.mojo`](../numax/core/decimal.mojo), [`enclosures.mojo`](../examples/intermediate/enclosures.mojo) |
| `Complex[Inner]` | Complex over any other conformer; `Complex[Dual[...]]` differentiates holomorphically | [`core/complex.mojo`](../numax/core/complex.mojo), [`complex.mojo`](../examples/basic/complex.mojo) |
| `Interval[Inner]` | An enclosure of every `f(x)` for `x` in `[lo, hi]`, including tight `sin`/`cos` over an interval. Exact for monotone kernels (`erf`, `erfc`, `exp`), valid but loose through polynomials (`j0`), and not an enclosure at all through an alternating rational approximation: `gamma` over `[1.5, 2.5]` is `[nan, nan]`, because Lanczos' sum crosses zero as an interval | [`core/interval.mojo`](../numax/core/interval.mojo), [`enclosures.mojo`](../examples/intermediate/enclosures.mojo) |

`deriv`, `value_and_deriv`, `second_deriv`, `grad`, `value_and_grad`,
`jacobian`, `hvp` and `hessian` differentiate a kernel without naming a
conformer. Those with several inputs are traced and differentiated in
reverse by the compiler, so a kernel body can call them and nothing of the
trace is left at run time. `grad_struct` and `value_and_grad_struct` do the
same for a struct of named parameters
([`core/autodiff.mojo`](../numax/core/autodiff.mojo)):

```mojo
from numax import FloatLike, value_and_grad_struct


@fieldwise_init
struct Line[T: FloatLike](Copyable):
    var slope: Self.T
    var offset: Self.T
    var steps: Int  # not a parameter: copied through


def loss[T: FloatLike](p: Line[T]) -> T:
    var miss = p.slope * T.constant(2.0) + p.offset - T.constant(5.0)
    return miss * miss


def main():
    var line = Line[Float64](slope=1.0, offset=2.0, steps=100)
    var at = value_and_grad_struct[Line, loss](line)
    print(at[0], at[1].slope, at[1].offset)  # 1.0 -4.0 -2.0
```

Every conformer is `Writable`, so `print(d)` shows a `Dual` as its value and
derivative, an `Interval` as `[lo, hi]`, a `Complex` as `a + bi`.

`f32` and `f64` are `DType.float32` and `DType.float64`, exported so one name
serves both layers: `linspace[5, f64](...)` where a dtype belongs, `Float64`
where a conformer does. `SIMD`'s `width` defaults to 1, so `Float64` is the
scalar and `Dual[Float64].seed(x)` is `x` with its derivative set to 1 — the
way nearly every single-variable differentiation starts.

They nest — `Complex[Dual[SIMD[...]]]`, `Gradient[Dual[...], n]` — so
autodiff, precision and complex arithmetic compose instead of each needing its
own copy of every kernel. `pi`/`e` (and `pi_at`/`e_at`) are available at any
conformer from [`core/constants.mojo`](../numax/core/constants.mojo).

`numax.core.numeric` also exports the branchless helpers every
conformer-generic kernel is built from: `max_of`, `min_of`, `blend`,
`ge_indicator`, `guard_nonzero`, `default_erf_approx`.

## The two tiers

Every module declares its tier in its own docstring, and tier 1 never calls
tier 2. Where both make sense the library ships both, cross-referenced: a
fixed-iteration `newton` and a converge-to-tolerance `newton_tol` are
siblings rather than replacements.

| Tier | Rule | Who |
|---|---|---|
| **Tier 1** | Fixed iteration count, no per-lane branching — therefore launchable inside a GPU thread and usable at every conformer | The conformers, the tensor engine, `special`, and the `Array` tiers `linalg`'s `Array` tier, `interpolate`'s `Array` tier, `fft`'s `Array` tier, `signal`'s `Array` tier, `optimize`'s `Array` tier's fixed-iteration `newton`/`halley`/`bisection`, `integrate`'s `Array` tier's fixed-node quadrature and fixed-step ODE steps |
| **Tier 2** | Free to loop or branch on data; `SIMD`-only, host-side unless the row says otherwise | `ops`, `logic`, `sorting`, `io`, `stats`'s order statistics and scans, the `Tensor` tiers of `linalg`, `interpolate`, `fft` and `signal` (host-orchestrated; `gpu=True` still runs MAX's kernels), `optimize`'s converge-to-tolerance minimizers, `integrate`'s adaptive `quad`/`solve_ivp`. `ops`, `elementwise`, `logic`, `rowwise` and `stats`'s monoid reductions are tier 2 in shape only: `SIMD`-only, but one body on both targets |

## `numax.core` — the tensor engine

[`numax/core/functional.mojo`](../numax/core/functional.mojo) drives a `FloatLike`
kernel over a MAX `TileTensor`, CPU or GPU, chosen by one `gpu: Bool`
parameter. Shapes may be comptime or runtime: `map`/`reduce` have two
overloads under one name, picked by `where` clauses that are exact negations.
Both paths reach the GPU: `map`/`reduce`'s own runtime overload is CPU-only
because it launches through `enqueue_function`, which needs the extent in the
type, while `numax.core._drive` launches through `max.algorithm.elementwise`,
whose grid comes from a run-time `Coord`, and so runs a run-time-shaped tensor
on the device. There is no second owning tensor type — both are `TileTensor`.

| Surface | Where |
|---|---|
| `map[step, width, gpu]` — walk one tensor into another at native SIMD width; `gpu=True` is the same source launched per element. Over tiles it is the kernel a caller launches with `enqueue_function`; over `Static` tensors (unary, binary, and with one or two scalars) it is the whole call, `map[step=s, gpu=True](xs, ys)`, the launch sized in numax | [`gaussian.mojo`](../examples/basic/gaussian.mojo), [`gaussian_gpu.mojo`](../examples/advanced/gaussian_gpu.mojo) |
| `map_to`, `zip_to` — write into a caller-supplied output, and elementwise combine of two inputs | [`test_functional.mojo`](../tests/core/test_functional.mojo) |
| `map_threaded` — the same `step` spread across cores via `max.algorithm.elementwise` | [`bench_elementwise.mojo`](../bench/bench_elementwise.mojo) |
| `map_blocks[k_in, k_out, batch, step, gpu]` — over two tiles and a context, or over two `Static` tensors with the device read from the input (`map_blocks[step=solve, gpu=True](problems, answers)`) — one *small problem* per lane rather than one scalar: `step` takes a lane's whole block as an `Array` of raw `SIMD` and returns its whole answer, so an `Array`-tier factorization runs inside the thread. Structure-of-arrays `(k, batch)`; an AoS caller `transpose`s once | [`batched_solve.mojo`](../examples/advanced/batched_solve.mojo), [`test_map_blocks.mojo`](../tests/core/test_map_blocks.mojo) |
| `reduce[combine]`, `reduce_block_gpu` — whole-tensor folds, host and device | [`test_functional_reduce.mojo`](../tests/core/test_functional_reduce.mojo) |
| `reduce_rows`, `reduce_axis` — per-row and per-axis folds | [`softmax.mojo`](../examples/intermediate/softmax.mojo) |
| `broadcast_op_rows`, `broadcast_op_axis` — broadcast a folded result back along an axis | [`softmax.mojo`](../examples/intermediate/softmax.mojo) |
| `add_op`, `max_op`, `add_combine`, `max_combine`, `add_step`, `mul_step` — the ready-made steps and combiners | [`core/functional.mojo`](../numax/core/functional.mojo) |
| `reduce_all[monoid]`, `argmax_all`, `argmin_all`, `sum_axis`, `prod_axis`, `max_axis`, `min_axis` — the same folds through MAX's `reduce_op` monoids over its `rowwise` scaffolder, threaded on CPU and tiered on GPU from one body; `tensor`'s `reduce`/`reduce_axis` remain for a `combine` outside the monoid set | [`core/rowwise.mojo`](../numax/core/rowwise.mojo), [`test_rowwise.mojo`](../tests/core/test_rowwise.mojo) |
| Composition: two `step`s fused into one closes both passes into a single walk — worth 1.99x on the GPU at every size | [`bench_fusion.mojo`](../bench/bench_fusion.mojo) |

`Tensor` ([`core/tensor.mojo`](../numax/core/tensor.mojo)) adds ownership only:
it owns a MAX `DeviceBuffer`, so the `DeviceContext` passed to a factory
decides host or device memory, and `.tile()` yields the same `TileTensor`
either way, borrowing the tensor at the mutability of the binding. Reads go
through `to_host()`/`copy_from_host()`, never `DeviceBuffer.unsafe_ptr()`,
which on CUDA returns a *device* pointer that segfaults a host read.

| Surface | Where |
|---|---|
| `TensorLike` — the bound over owned and borrowed: associated `dtype`, `LayoutType`, `Engine`, `rank`, plus `tile(ref self)` and `context()`. `Tensor` and `TensorView` conform; a routine `def f[T: TensorLike](a: T)` takes either | [`core/tensorlike.mojo`](../numax/core/tensorlike.mojo), [`test_tensorlike.mojo`](../tests/core/test_tensorlike.mojo) |
| `TensorView` — a `TileTensor` plus the device it lives on; `TensorView(a.tile().tile[2, 2](0, 0), a.context())` is a quadrant of `a` a routine can write into, no copy. Host when the context is omitted, like every factory | same |
| `dim[T, i]`, `is_row_major[T]` — a compile-time extent for a signature, and the `where` clause a flattening walk carries so a strided block is refused where it is written | same |
| `Tensor` is `DevicePassable` with its `MutAnyOrigin` view as `device_type`: `ctx.enqueue_function[map[...]](xs, ys, ...)` takes the tensors and the kernel receives the tiles | [`gaussian_gpu.mojo`](../examples/advanced/gaussian_gpu.mojo), [`unified_tensor_gpu.mojo`](../examples/advanced/unified_tensor_gpu.mojo) |

## `numax.core` — arrays and the NumPy-named surface

Every routine in this section takes its tensor arguments through the
`TensorLike` bound, so a `TensorView` over a sub-block of a tensor is accepted
wherever a `Tensor` is, and only routines that write into their argument
(`put`) take it `mut`. Extents that used to be explicit parameters are read
from the argument's layout (`dim[T, i]`), so `transpose(m)` is the whole
spelling and `transpose[dtype, 2, 3](m)` is no longer one; parameters a
caller chooses (`reshape[rows=2, cols=3]`, `vander[cols=3]`, `pad[before=1,
after=2]`, `top_k[k=3]`) stay, by keyword. A routine that flattens its
argument carries `where is_row_major[T]` and refuses a strided block at
compile time.

| Area | Surface | Where |
|---|---|---|
| Creation | `zeros`, `ones`, `full`, `empty`, `eye`, `identity`, `arange` (NumPy start/stop/step, `Dynamic`), `arange_n` (a comptime count), `linspace`, `logspace`, `geomspace`, `meshgrid`, `copy`, and the `*_like` forms (`zeros_like`, `ones_like`, `full_like`, `empty_like`) — every one takes its `DeviceContext` last and optional, so `zeros[f32, 2, 3]()` allocates on the host and `zeros[f32, 2, 3](gpu)` on a device | [`core/tensor.mojo`](../numax/core/tensor.mojo), [`array_creation.mojo`](../examples/basic/array_creation.mojo) |
| Creation at a computed shape | `zeros_dyn`, `ones_dyn`, `full_dyn`, `empty_dyn` — rank in the type, extents as arguments (`zeros_dyn[f32, 2](r, c)`) — and `asarray`, which takes a `List` and is as long as the list is | [`core/tensor.mojo`](../numax/core/tensor.mojo) |
| Manipulation | `reshape`, `ravel`, `transpose`, `squeeze`, `flip`, `stack`, `vstack`, `hstack`, `concatenate`, `split` | [`core/tensor.mojo`](../numax/core/tensor.mojo) |
| Indexing and views | `a[i]`, `a[r, c]`, `a[i, j, k]` read and write one element, each index checked against its axis; `a[i:j]` (first axis, any rank) and `a[i:j, k:l]` return a `TensorView` over `a`'s storage, NumPy's omitted and negative ends included, no copy, writes landing in `a`; `a.block[m, n](r, c)` is a compile-time-shaped block view, what a factorization of one quadrant takes. A box narrower than the row is strided, so flattening routines refuse it and `copy` makes it contiguous -- on the device too, by one strided gather | [`core/tensor.mojo`](../numax/core/tensor.mojo) |
| Manipulation at a computed shape | `reshape_dyn`, `slice` (basic slicing at any rank), `broadcast_to` (NumPy's rules, right-aligned), `concatenate_dyn`, `split_dyn`, `stack_dyn` — all copy into compact storage rather than returning a view, since MAX has no stride-0 broadcast view and a view would borrow from a tensor these do not own | [`core/tensor.mojo`](../numax/core/tensor.mojo) |
| Indexing | `a[i]` flat on any rank, `a[r, c]` on a rank-2 tensor; `.tile()[i, j, k]` is the general form. On a GPU each access copies one element back and waits, so take one `to_host()` for more than a handful | [`core/tensor.mojo`](../numax/core/tensor.mojo) |
| Printing | `print(a)` — `Tensor` conforms to `Writable`; `a.format(precision=8, threshold=..., edge_items=...)` is the same output with the defaults overridden | [`core/tensor.mojo`](../numax/core/tensor.mojo) |
| Conversion | `to_array`, `to_tensor` — the seam between `Tensor` (shape and device) and `Array[T, n]` (the `FloatLike` conformer layer `numax.linalg`'s `Array` tier, `numax.signal` and `numax.interpolate`'s `Array` tier take). Lifting works at any conformer; lowering is written per conformer, since `FloatLike` can build a value from a `Float64` but not read one back — `SIMD` lowers to one tensor, `Dual` to a `(value, derivative)` pair, and `Gradient[.., n_vars]` to a value plus its partials flat in `(variable, element)` order. Every other conformer lowers by taking the component the caller means at `SIMD` first | [`core/tensor.mojo`](../numax/core/tensor.mojo), [`npy_to_cholesky.mojo`](../examples/intermediate/npy_to_cholesky.mojo) |
| Matrix builders | `diag`, `diagflat`, `diagonal`, `tri`, `tril`, `triu`, `vander`, `pad` | [`core/tensor.mojo`](../numax/core/tensor.mojo) |
| Arithmetic and operators | `add`, `subtract`, `multiply`, `divide`, `power`, `mod`, `floor_divide`, `negative`, `invert`, `astype`, and the integer surface `bitwise_and`, `bitwise_or`, `bitwise_xor` (also on `bool`), `left_shift`, `right_shift`, `gcd`, `lcm` — tensor-tensor, tensor-scalar and tensor-tensor at two broadcastable shapes; `astype` is explicit because there is no dtype promotion. Each takes `gpu: Bool = False` last, like the elementwise row below, and the operators -- `+`, `-`, `*`, `/`, `**` against a tensor or a scalar on either side, unary `-`, the in-place `+=`, `-=`, `*=`, `/=`, `**=`, the comparisons `<`, `<=`, `>`, `>=`, `==`, `!=` returning a `bool` mask, and `@` between compile-time-shaped matrices through MAX's `matmul` -- are on `Tensor` and `TensorView` alike, take any other `TensorLike` of the same dtype (a view of other storage, a `Dynamic` beside a `Static`, a broadcastable shape) through the broadcasting free functions, and follow the tensor: on a build with an accelerator `a + b` on a device tensor runs `add[gpu=True]`, checked by `tests/gpu/core/test_operators_gpu.mojo`; at `float64` they stay on the host with the `stderr` notice, since Metal cannot compile a `float64` kernel and numax names no architecture | [`core/ops.mojo`](../numax/core/ops.mojo) |
| Residency fallback policy | `set_fallback("warn" \| "raise" \| "silent")` and `fallback_policy()` -- what a residency mismatch (a `gpu=True` call on a host tensor, a `gpu=False` one on a device tensor) does: the default one-line `stderr` notice naming the fast spelling, an `Error` with the same text so a test or an agent can assert nothing fell back, or nothing. Process-wide, held in the `NUMAX_FALLBACK` environment variable so it can be set before the program starts | [`core/_drive.mojo`](../numax/core/_drive.mojo) |
| Elementwise math | `exp`, `exp2`, `expm1`, `log`, `log2`, `log10`, `log1p`, `sqrt`, `rsqrt`, `cbrt`, `abs`, `sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh`, `floor`, `ceil`, `trunc`, `round`, `copysign`, `arcsin`, `arccos`, `arctan`, `arctan2`, `arcsinh`, `arccosh`, `arctanh`, `hypot`, `maximum`, `minimum`, `clip`, `remainder`, `diff`, `ediff1d`, `gradient`, `unwrap`, `logaddexp`, `logaddexp2`, `sinc`, `heaviside`, `nan_to_num` — each takes `gpu: Bool = False` last, so `exp(a)` runs on the host and `exp[gpu=True](a)` on the device; asking for the target the tensor is not on falls back to a host walk and says so on `stderr` | [`core/elementwise.mojo`](../numax/core/elementwise.mojo) |
| Comparison and logic | `equal`, `not_equal`, `less`, `less_equal`, `greater`, `greater_equal` (against a tensor or a scalar), `isclose`, `allclose`, `array_equal`, `isnan`, `isinf`, `isfinite`, `isposinf`, `isneginf`, `logical_and`, `logical_or`, `logical_not`, `logical_xor`, `all`, `any` — truth is a `Static[DType.bool]`, and `select`/`extract` take exactly that, so comparisons compose straight into a mask. Each comparison and predicate takes `gpu: Bool = False` last, like the two rows above, so `greater(a, b)` runs on the host and `greater[gpu=True](a, b)` writes its bool mask on the device; `all` and `any` return a `Bool` and stay host reads | [`core/logic.mojo`](../numax/core/logic.mojo) |
| Sorting, searching, masking | `sort`, `argsort`, `searchsorted`, `unique`, `unique_counts`, `unique_inverse` (NumPy 2's named-tuple results, as `UniqueCountsResult`/`UniqueInverseResult`), `isin`, `intersect1d`, `setdiff1d`, `union1d`, `nonzero`, `count_nonzero`, `all_nonzero`, `any_nonzero`, `extract`, `select`, `take`, `top_k` — `take` consumes what `nonzero` and `argsort` return, so `take(a, argsort(a))` is the sorted copy | [`core/sorting.mojo`](../numax/core/sorting.mojo) |

`argsort` routes into MAX's `nn.argsort`, `top_k` into `nn.top_k` (the one
name here with a device path, since MAX's kernel has one), and
`argmin`/`argmax` into
`nn.argmaxmin`; the rest walk a host copy, where `std.builtin.sort` is the
better route.

Three names differ from NumPy's, and only where Mojo leaves no choice:

| NumPy | numax | Why |
|---|---|---|
| `var` | `variance` | `var` is a keyword — it introduces a declaration |
| `std` | `stddev` | `std` is the standard library's package name, always in scope; the compiler rejects a `def std` outright |
| `where` | `select` | `where` introduces constraint clauses, and `mojo format` cannot parse it as an identifier at all |

Every other name a builtin would have collided with — `abs`, `all`, `any`,
`min`, `max`, `sum`, `prod`, `round` — keeps NumPy's spelling. Defining one
of those *replaces* the builtin for the importing file rather than
overloading it, which is the same trade `from numpy import abs` makes in
Python, and it is the caller's to make: `numax.prelude` leaves them out so
a star import cannot make it silently.

## `numax.special`

Every function here is tier 1 — fixed iteration count, GPU-launchable, and
differentiable or extra-precise through whichever conformer instantiates it.

| Module | Surface |
|---|---|
| [`erf`](../numax/special/erf.mojo) | `erf`, `erfc`, `erfinv`, `erfcinv` -- the inverses are a two-region guess plus three Newton steps against the trait's own `erf`/`erfc`, so every conformer's inverse is consistent with its forward function |
| [`normal`](../numax/special/normal.mojo) | `ndtr`, `log_ndtr`, `ndtri` -- the standard normal CDF through `erfc`, its logarithm in three blended regions (an asymptotic series below -20, finite far past `ndtr`'s underflow), and Wichura's AS 241 inverse, good to `1e-16` relative down to `p = 1e-300` |
| [`gamma`](../numax/special/gamma.mojo) | `gamma`, `lgamma`, `digamma`, `gammainc`, `gammaincc`, `gammaincinv`, `gammasgn`, `factorial`, `comb`, `perm`, `poch` -- `gammaincinv` is NR's two-region guess and twelve Halley steps against `gammainc`; the combinatorial four through `lgamma` and `gammasgn`, so they neither overflow on the way nor lose the sign |
| [`faddeeva`](../numax/special/faddeeva.mojo) | `wofz` -- the Faddeeva function over `Complex[T]`, Weideman's `N = 40` rational form covering the whole upper half-plane in one function and the reflection below it, `1.3e-15` per component |
| [`expint`](../numax/special/expint.mojo) | `exp1`, `expi`, `expn`, `sici`, `fresnel` -- a power series below a threshold blended against a fixed-depth continued fraction above it; `Si`/`Ci` are `E_1(ix)` and the Fresnel pair `erf` at a complex argument, both evaluated over `Complex[T]`, so the conformer layer does the work the classic auxiliary-function fits do |
| [`zeta`](../numax/special/zeta.mojo) | `zeta(s)`, `zeta(s, q)` -- one Euler-Maclaurin sum at fixed depth, valid on both sides of the pole with no reflection formula, for `s >= -2.5`; `polygamma(n, x)` as `(-1)^(n+1) n! zeta(n + 1, x)` summed over integer powers, so it holds on the negative axis, `1e-15` relative to `n = 10` |
| [`hyper`](../numax/special/hyper.mojo) | `hyp1f1`, `hyp2f1` -- the defining series at a fixed term count, with Kummer's and Pfaff's transformations turning the cancelling negative side into a same-sign one; `hyp2f1` exact to `x = 0.9` and stated to lose digits as `x -> 1` |
| [`information`](../numax/special/information.mojo) | `xlogy`, `xlog1py`, `entr`, `rel_entr`, `kl_div`, `logit`, `expit`, `log_expit` -- SciPy's `0 log 0` conventions applied as blends, so they run in a kernel and differentiate |
| [`logsumexp`](../numax/special/logsumexp.mojo) | `logsumexp` over an `Array` (tier 1, the softmax's gradient at `Dual`) and over a `Tensor` through MAX's `OnlineLogSumExp` monoid on the `rowwise` scaffolder (tier 2, `dot`'s shape) |
| [`beta`](../numax/special/beta.mojo) | `beta`, `betainc`, `betaincc`, `betaincinv` -- the inverse is NR's guess, bounded by both tails' leading terms, and twelve Halley steps against `betainc`; target first, as `betainc(x, a, b)` takes `x` first |
| [`bessel`](../numax/special/bessel.mojo) | `j0`, `j1`, `y0`, `y1` (A&S polynomials, `5e-8`); `jv`, `yv`, `iv`, `kv`, `ive`, `kve`, `spherical_jn`, `spherical_yn` for any real order `|v| <= 30` and `0 < x <= 200` -- Temme's method with fixed-depth continued fractions and held-or-taken recurrences, `1e-10` against mpmath, on Metal at float32 |
| [`airy`](../numax/special/airy.mojo) | `airy` -- `(Ai, Ai', Bi, Bi')` for `|x| <= 44`: the Maclaurin series inside `1.5`, `K`/`I` at `zeta = (2/3) x^{3/2}` to the right, `J`/`Y` to the left |
| [`struve`](../numax/special/struve.mojo) | `struve` -- `H_v(x)` for `v >= 0`: DLMF's Bessel-function series over Miller's recurrence to `x = 40`, the asymptotic expansion past it |
| [`owens`](../numax/special/owens.mojo) | `owens_t` -- Owen's `T(h, a)`, two fixed 64-node Gauss-Legendre rules after reducing to `h >= 0`, `0 <= a <= 1` |
| [`elliptic`](../numax/special/elliptic.mojo) | `elliptic_k`, `elliptic_e`, `ellipkinc`, `ellipeinc` and Carlson's `elliprf`, `elliprd` -- all through `R_F`/`R_D` at a fixed sixteen duplication steps and the fifth-order series, `1e-15` relative, any amplitude through the period; `K(1)` is `inf` and `E(1)` is `1` |
| [`lambertw`](../numax/special/lambertw.mojo) | `lambertw`, `lambertw_m1` |
| [`legendre`](../numax/special/legendre.mojo) | `legendre_p` |
| [`orthopoly`](../numax/special/orthopoly.mojo) | `chebyshev_t`, `chebyshev_u`, `hermite_h`, `laguerre_l` |
| [`activations`](../numax/special/activations.mojo) | `gaussian`, `sigmoid`, `swish`, `tanh`, `relu`, `leaky_relu`, `gelu`, `softmax` |

> Run it: `pixi run example-special-functions` ·
> [`special_functions.mojo`](../examples/intermediate/special_functions.mojo)

MAX's scalar `gamma`/`lgamma`/`j0`/`j1`/`y0`/`y1` exist but are CPU-only
libm — compiling one into a GPU kernel fails — which is why numax keeps its
own GPU-launchable versions.

## `numax.linalg`

Two tiers sharing one set of names, one tier per import.
`numax.linalg` is the `Tensor` tier; `numax.linalg`'s `Array` tier is the other one.

The `Tensor` tier takes its matrices through the `TensorLike` bound, by
borrow, and reads their extents from the layout: `cholesky(a)` is the whole
spelling, `cholesky[gpu=True, block=32](a)` the tuned one, and
`cholesky[dtype, n](a)` is no longer a spelling. Every factorization and
solve accepts a `TensorView` of a sub-block in place of a tensor -- the panel
kernels read through the layout, so `cholesky(TensorView(a.tile().tile[4, 4](0,
0), a.context()))` factors a quadrant with no copy
(`tests/linalg/test_tensorlike_linalg.mojo`, [`borrowed_views.mojo`](../examples/intermediate/borrowed_views.mojo)). The two routines that flatten
an argument by pointer, `matvec`'s vector and the matrix `norm`, carry
`where is_row_major[T]` and refuse a strided block at compile time. The
`LU`/`QR` `solve` methods keep their overloads; the private
`_solve_vector`/`_solve_matrix` beside them exist because Mojo's prover
matches `where` facts syntactically and a generic caller cannot make it
refute the sibling overload.

The `Array[T, n*n]` tier is comptime-sized and register-resident, not heap
allocated. That is what makes `cholesky` differentiable at `Dual` and
launchable inside a GPU thread, and it is the right shape for the small
matrices that appear *inside* a per-element kernel.

The `Tensor` tier goes through MAX and is the one to use past roughly 8x8
(see [performance.md](performance.md)). It is `dtype`-monomorphic, so no
conformer passes through it — which is why the `Array` tier exists beside
it rather than being replaced by it. `to_tensor`/`to_array` cross over.

The flat surface is the `Tensor` tier alone, so `from numax import solve`
means one thing. A file wanting both tiers of a name aliases one of them
(`from numax.linalg import cholesky as chol_a`), which is what
Mojo's one-owning-module-per-name rule costs here.

| Area | Surface — over `Tensor` |
|---|---|
| Products | `matmul` and `matvec` (comptime and run-time shapes), `batched_matmul` — MAX's `linalg.matmul`/`bmm` outright, so they inherit its Apple/NVIDIA/AMD/vendor-BLAS dispatch and numax names no architecture. `inner` is that same kernel under its `transpose_b` parameter, so a Gram matrix costs no materialized transpose; `matrix_power` is a squaring chain of it; `kron` and `cross` (3-vectors and `n x 3` rows) are `elementwise` maps, MAX shipping no equivalent; `tensordot(a, b, axes)` in NumPy's integer form is one run-time-shape `matmul` on the two buffers retyped as matrices, returning a `Dynamic` at the combined rank |
| Factorizations | `cholesky` (static or run-time order), `lu_factor` (returning a reusable `LU` with `solve`/`det`, or a `DynamicLU` for a run-time-shaped matrix, which `solve`, `det` and `slogdet` also take), `lu` (SciPy's `P`, `L`, `U` as a `PLU`, unpacked on the device), `ldl` (Bunch-Kaufman `L D L^T` for symmetric indefinite matrices, SciPy's `(lu, d, perm)` as an `LDL`, two single-block device launches), `qr_factor` (returning a `QR` with `r`/`q`/`apply_q_transpose`/`solve`, or a `DynamicQR` with `r`/`q`/`solve` for run-time extents, which `lstsq` also takes), `solve` — MAX ships no factorization on `TileTensor`, so these are numax's, written blocked so the `O(n^3)` trailing update is a matrix product and goes back to `linalg.matmul`. All of them are device-resident: the matrix is copied in and the answer out, and the host touches nothing in between. The panel steps are [`linalg/panel.mojo`](../numax/linalg/panel.mojo) kernels and the trailing update is fused into `matmul`'s epilogue. `LU` and `QR` hold their factors in device memory and carry `gpu` in their type, so solving a device factorization from host code is a compile error |
| Solves | `solve_triangular` (`upper`/`unit`/`trans`, vector or matrix right-hand side), `cholesky_solve`, `LU.solve` (vector or matrix), `inverse`, `det`, `slogdet` — the last for when the determinant itself leaves `float64`'s range, which it does for ordinary matrices long before the answer stops mattering. MAX ships no triangular solve at any size — `trsm` lives only in its private cuBLAS/rocBLAS bindings, which are per-vendor and so out of bounds — so these are numax's, blocked and device-resident like the factorizations. With one right-hand side the update between diagonal blocks is a `gemv`; with several it is a GEMM and goes to `linalg.matmul`, which is why `inverse` solves against the whole identity at once rather than column by column |
| Least squares | `lstsq`, and `QR.solve` underneath it — `Q^T b` through the reflectors and then a back substitution against `R`, so `Q` is never formed. The `Array` tier's `lstsq` in the `Tensor` tier's shape, and the only overdetermined solve either tier has. `lstsq` factors and solves in one call; hold the `QR` instead when several right-hand sides share one `A`, since the factorization is the expensive half |
| Matrix functions | `expm` — scaling and squaring with a degree-13 Padé approximant, every product through `linalg.matmul`; `sqrtm` — the principal square root by the Björck–Hammarling block recurrence on the real Schur form, so repeated and defective eigenvalues are fine; `logm` — inverse scaling and squaring on the Schur form with a degree-8 Padé approximant; `funm(a, f)` — any `FloatLike` scalar function of a matrix by the block Parlett recurrence, `2 x 2` blocks evaluated over `Complex[Float64]`, raising on a coupled repeated eigenvalue; `cosm`, `sinm`; `fractional_matrix_power` as `expm(t logm(a))`. All real; an eigenvalue on the closed negative real axis gives NaN where SciPy goes complex | [`linalg/matfuncs.mojo`](../numax/linalg/matfuncs.mojo) |
| Banded and Toeplitz solves | `solve_banded` (partial pivoting, so the working band widens to `l + u`), `solveh_banded`, `cholesky_banded`, `cho_solve_banded`, `solve_toeplitz` (Levinson-Durbin, `O(n²)` and never materializing the matrix), `solve_circulant` (three FFTs and a division, `O(n log n)`, any `n`). SciPy's diagonal-ordered `ab` storage verbatim. **Tier 2, `SIMD`-only, the pivoted eliminations host-side** — a banded elimination is `O(n · bandwidth²)` over `n` sequential column steps with no GEMM to hand anything to, so this is an entry surface rather than a faster path. The tridiagonal case (`solve_banded` at `l = u = 1`, `solveh_banded` at `u = 1`) runs on the device at `gpu=True` by cyclic reduction without pivoting, for diagonally dominant or symmetric positive definite systems |
| Structured constructors | `toeplitz` (two-argument and symmetric), `hankel`, `circulant`, `companion`, `hilbert`, `block_diag`, `khatri_rao`, `convolution_matrix`, `pascal`, `invpascal` (closed form), `hadamard`, `helmert`, `fiedler`, `fiedler_companion`, `leslie` — `scipy.linalg`'s `_special_matrices`, each one an `elementwise` map from an index rule. `companion`'s eigenvalues are its polynomial's roots, which is the bridge to `numax.linalg.eigvals`; `convolution_matrix` is the matrix `C` with `C @ v == convolve(a, v)`, which is what deconvolution needs and a function cannot be |
| Scalars | `norm` — a matrix overload (`NORM_FRO`/`1`/`NORM_INF`) and a vector one (`2`/`1`/`NORM_INF`/`NORM_NEG_INF`), selected by rank because `ord` does not mean the same thing on the two — plus `trace`, `dot`, `nrm2`, `asum` — MAX names none of them, and all five are its reductions underneath: `ReduceSum` under the `rowwise` scaffolder, with the square, the magnitude or the multiply fused into the per-tile transform. The Frobenius norm is one launch over the matrix read as the vector it already is; the induced norms are three (magnitudes, `sum_axis`, `max_axis`); `trace` is two (diagonal gather, fold) |
| Reductions | `sytrd` — a symmetric matrix to tridiagonal form, device-resident and blocked, returning a reusable `Tridiagonal` with `.q()`. Over half an `eigh`'s arithmetic and the half with a GEMM in it: a `latrd` panel of `block` columns defers the trailing work into one rank-`2 block` `[V \| W] @ [W \| V]^T` product under `transpose_b=True` per panel, where the unblocked form issued one per column, and `.q()` accumulates the packed reflectors by panels through `qr_factor`'s block-reflector walk. `block = 1` is the unblocked algorithm and `block = n` a single panel, both pinned by tests |
| General spectrum | `hessenberg` — a general matrix to upper Hessenberg form, device-resident and blocked over `lahr2` panels (the panel's `V`, `T` and `Y = A V T` accumulated per column and the two-sided update deferred into one `transpose_b=True` GEMM on the right and `larfb`'s three on the left, which took it from 1,461 ms to 146 at `n = 1024`), as a `Hessenberg` with `.h` and `.q()` (LAPACK's `gehrd`/`orghr`); `eigvals` — the eigenvalues of a general matrix as an `Eigenvalues` `(re, im)` pair, LAPACK's small-bulge multishift QR with aggressive early deflation on the Hessenberg form above `n = 75` (`dhseqr`'s `dlaqr0`/`dlaqr3`/`dlaqr5`) and the Francis double-shift QR at or below it, in LAPACK's order with complex pairs adjacent (a `DynamicEigenvalues` for a run-time-shaped matrix, from the same body); `schur` — the real Schur form `a = Z T Z^T` as a `Schur` (or a `DynamicSchur`), `T` quasi-triangular with a complex pair in each `2 x 2` block and `Z` orthogonal, the form every matrix function past `expm` is built on |
| Symmetric eigen | `eigvalsh` and `eigh`, returning a `Eigh` of ascending values and orthonormal column vectors (or, for a run-time-shaped matrix, a `Dynamic` vector and a `DynamicEigh` from the same body); `eigh(a, b)`/`eigvalsh(a, b)` take the symmetric-definite pencil through `cholesky` and three triangular solves, `b`-orthonormal vectors, all on the device. `sytrd` reduces device-resident and blocked over `latrd` panels (for `eigvalsh` above `n = 256`, a two-stage reduction instead: block-reflector panels to a band, then `dsbtrd`'s bulge chase), implicit QL sweeps the two diagonals on the host (tier 2, declared), and `eigh`'s vectors come back through one `matmul` against the reduction's `Q`. The rotations are no longer scalar host work: they are grouped by Lang's windowing rule into batches of commuting pairs and each batch applied to `Z^T` as one GEMM, which took `eigh` at `n = 1024` from 6,101 ms to 199 (0.45 of LAPACK, M3 Pro, `float32`). The named ceiling is now the reduction's own whole-matrix `p = A v`, one per column, which only a two-stage dense-to-banded reduction removes; a values-only caller should pass `block=8` (74.8 ms against 142 at the default 32) |
| Matrix equations | `solve_sylvester` (`a X + X b = q`), `solve_continuous_lyapunov`, `solve_discrete_lyapunov` -- Bartels-Stewart over the device `schur` of both sides and `trsyl_column`, one single-block kernel per column of `b`'s Schur form that reads its own block role on the device; the discrete equation by SciPy's bilinear map onto the continuous one; `solve_continuous_are` by the matrix sign function of the Hamiltonian, Newton with determinant scaling over the device LU, then least squares through `qr_factor` |
| SVD | `svdvals` and `svd`, returning a `SVD` of `u`, descending `s` and `v` (columns; SciPy's `Vh` is `transpose(v)`), for any `m >= n` (or, for a run-time-shaped matrix, a `Dynamic` vector and a `DynamicSVD` from the same body). `gebrd` reduces to bidiagonal form device-resident and blocked over `labrd` panels (for `svdvals` from `n = 32`, a two-stage reduction instead: QR/LQ panels to a band, then `dgbbrd`'s bulge chase), and `_bdsqr` -- LAPACK's implicit-shift bidiagonal QR, zero-shift where a shift would cost relative accuracy -- diagonalizes the band on the host while its two rotation streams accumulate `U` and `V` device-resident through the same windowed batches `eigh` uses. The `O(n^2)` band chase is the named ceiling |
| SVD dependents | `pinv` (`V diag(1/s) U^T`, one `inner` product after the SVD, NumPy's `rcond`), `cond` (the 2-norm ratio, `inf` when singular), `matrix_rank` (NumPy's default tolerance, or an explicit one), and `lstsq[method="svd"]`, which returns the minimum-norm solution a rank-deficient system has where the `"qr"` default cannot; `tensorsolve` and `tensorinv` read a tensor whose element count is a perfect square as the `M x M` matrix it is (fixed at compile time from the shape) and hand it to `solve` and `inverse`, the result retyped at the tensor's own trailing extents |
| Spectral on a device | `gpu=True` on every spectral entry point, and on `pinv`/`cond`/`matrix_rank`, the `matfuncs` family and `roots`, runs the reductions and every `O(n^3)` product on the device; the band iterations stay on the host by design (sequential, `O(n^2)`). Held to the host answer at `float32` by [`tests/gpu/linalg/test_spectral_gpu.mojo`](../tests/gpu/linalg/test_spectral_gpu.mojo); not yet benchmarked |
| Matrix functions on the Schur form | `logm` (inverse scaling and squaring, Padé on the Schur factor), `funm` (block Parlett recurrence with any `FloatLike` scalar function, complex 2x2 blocks through `Complex[Float64]`), `cosm`/`sinm`, `fractional_matrix_power`, and the general `sqrtm` beside `expm` -- everything the `Array`-tier `matfuncs` waited on `schur` for |

Every `Tensor` entry point takes `gpu: Bool` (which picks MAX's `target`)
and the factorizations take a `block` size; `block=n` recovers the
unblocked algorithm, which is what the tests pin the blocked path against.

| Area | Surface — over `Array[T, n*n]`, from `numax.linalg`'s `Array` tier |
|---|---|
| Factorizations | `cholesky`, `lu`, `qr`, `eigh`, `eigvals`, `svd`, and the values-only `eigvalsh`/`svdvals` |
| Solves | `solve`, `lstsq`, `cholesky_solve`, `tridiagonal_solve`, `forward_substitution`, `back_substitution` |
| Inverses | `inverse`, `pinv` |
| Scalars | `det`, `slogdet`, `trace`, `cond`, `slogdet_cholesky`, `matrix_rank` — the last returning `T` rather than `Int`, since one call at `SIMD[dtype, w]` is `w` matrices whose ranks need not agree |
| Pivoted (tier 2) | `lu_factor` and the `PivotedLU` it returns, whose `solve` and `det` get the answers the unpivoted routines cannot |
| Norms | `norm` — `ord=NORM_FRO` (default), `1` or `NORM_INF`, per `numpy.linalg.norm` — and `nrm2` |
| Products | `dot`, `outer`, `matvec`, `matmul`, `inner`, `kron`, `matrix_power` — the last three square-only, where the `Tensor` tier takes independent extents |
| BLAS-1 | `dot`, `nrm2`, `asum`, `axpy`, `outer`, at both tiers. MAX names no BLAS-1, so the `Tensor` overloads are built from what it does ship -- `ReduceSum` over `rowwise` for the three reductions, `elementwise` for the two maps, `gpu: Bool` picking the target. The `Array` overloads stay because no BLAS anywhere is generic over its scalar type, and only they run at `Dual` or `Compensated` |

All under [`numax/linalg/`](../numax/linalg/), one module per operation
family the way `scipy.linalg` splits `_decomp_lu`, `_decomp_cholesky` and
`_basic` behind a flat public namespace: `blas`, `triangular`, `cholesky`,
`lu`, `qr`, `basic`, `misc`, plus `panel` for the tile kernels the
factorizations step with. [`array/`](../numax/linalg/_array/) mirrors that
split for the other tier and adds `eigen`, which is `Array`-only. Mojo
wants a single owning module per name, so a name is defined once per tier
and never twice within one. Every function's docstring records its own
error behavior and which MAX kernel, if any, it delegates to; every
module's docstring records the tier and the MAX disposition for the
family.

The `Array` tier is tier 1 except the pivoted row: choosing a pivot by
magnitude is a data-dependent branch, so `PivotedLU` gives up the GPU and
the generic `T` in exchange for factoring matrices `lu` cannot start on.
The whole `Tensor` tier is tier 2 in the sense that it is host-orchestrated
and `dtype`-monomorphic, not in the sense of being CPU-bound — `gpu=True`
runs MAX's GPU kernels.

## `numax.optimize`

The `Tensor` tier takes `x0` (and `curve_fit`'s data) through the `TensorLike` bound, so a `TensorView` starts a minimization; the callbacks still receive an owned `Static`, since that is what a user writes them against. `minimize[f=f, jac=jac](x0)` infers everything else from the tensor and the callbacks.

Two tiers, one import each. `numax.optimize` is the `Tensor` one and holds
the nonlinear fits; `numax.optimize`'s `Array` tier holds everything that works on a
handful of scalars, split in turn by whether the iteration count is known up
front.

| Surface — over `Tensor`, from `numax.optimize` | Tier | Where |
|---|---|---|
| `minimize` — `scipy.optimize.minimize`, `method="bfgs"` (an `n × n` inverse Hessian kept on the device), `"l-bfgs"` (the last `memory` pairs, no matrix), `"cg"` (one direction vector) or `"powell"` (derivative-free, no `jac`), returning `MinimizeResult`; an overload with `lower`/`upper` minimizes over a box by projection, and two more take `method="slsqp"` under `LinearConstraint`s, a `NonlinearConstraint` and `Bounds` (`scipy.optimize.minimize(method="SLSQP")`, sequential quadratic programming with a Goldfarb-Idnani subproblem, in [`optimize/slsqp.mojo`](../numax/optimize/slsqp.mojo)) | 2 | [`optimize/minimize.mojo`](../numax/optimize/minimize.mojo) |
| `root` — `scipy.optimize.root` for a square system, `method="newton"` (the step through `numax.linalg.solve`) or `"lm"` (through `least_squares`), returning `RootResult` | 2 | [`optimize/root.mojo`](../numax/optimize/root.mojo) |
| `nnls`, `lsq_linear` — `scipy.optimize.nnls` and `lsq_linear(bounds=...)`, the normal equations formed on the device and a projected Newton active-set iteration on the host, returning `LinearResult` | 2 | [`optimize/linear.mojo`](../numax/optimize/linear.mojo) |
| `linprog`, `Bounds` — `scipy.optimize.linprog(A_ub, b_ub, A_eq, b_eq, bounds)` by SciPy's homogeneous self-dual interior point, the normal matrix formed and factored on the device, returning `LinprogResult` with SciPy's `status` codes | 2 | [`optimize/linprog.mojo`](../numax/optimize/linprog.mojo) |
| `milp`, `LinearConstraint` — `scipy.optimize.milp(c, integrality, bounds, constraints)` by branch and bound over `linprog`'s relaxation, returning `MilpResult` with SciPy's `status`, node count, dual bound and gap | 2 | [`optimize/milp.mojo`](../numax/optimize/milp.mojo) |
| `least_squares`, `curve_fit` — Levenberg-Marquardt, the damped step through `numax.linalg.lstsq`'s blocked device-resident QR rather than the normal equations, returning `FitResult` | 2 | [`optimize/least_squares.mojo`](../numax/optimize/least_squares.mojo) |

This tier takes the derivative as an argument — `jac` for `minimize` and
`root`, `jacobian` for the fits — which the `Array` tier does not
(`"powell"` is the exception, and takes none). A `Tensor` is
`dtype`-monomorphic, so no `Gradient` fits in one, and a finite difference
would be a silent accuracy regression against the sibling of the same name.
It earns its keep when the vectors are long: the driver's bookkeeping is
host-side and `O(n)`, while BFGS's rank-two update and the fits' QR are
neither.

`"nelder-mead"` is deliberately not a `Tensor` method. Its simplex is
`n + 1` points of `n` entries compared every iteration, which is the shape a
`Tensor` tier exists to not be; it stays in `numax.optimize`'s `Array` tier.

Every tier-2 driver below takes `dtype` (`float64` by default) and runs
inside a device kernel body at `float32`, one problem per thread; the
SciPy-shaped dispatchers (`root_scalar`, `root`, `minimize_scalar`,
`minimize`) raise on a bad `method` and are host spellings.

| Surface — over `Array[T, n]`, from `numax.optimize`'s `Array` tier | Tier | Where |
|---|---|---|
| `newton`, `halley`, `bisection` — fixed number of steps, no data-dependent branching | 1 | [`optimize/_array/solve.mojo`](../numax/optimize/_array/solve.mojo) |
| `root_scalar` — `scipy.optimize.root_scalar`, dispatching on `method=` to the five below | 2 | [`optimize/_array/optimize.mojo`](../numax/optimize/_array/optimize.mojo) |
| `root` — `scipy.optimize.root` for a square vector system, `method="lm"` over `least_squares` | 2 | [`optimize/_array/optimize.mojo`](../numax/optimize/_array/optimize.mojo) |
| `brentq`, `bisect_tol` — bracketed scalar root finding to a tolerance, returning `OptimizeResult` | 2 | [`optimize/_array/optimize.mojo`](../numax/optimize/_array/optimize.mojo) |
| `newton_tol`, `halley_tol` — from a single guess, with `f′` and `f″` exact from `Dual` and `Dual[Dual]` | 2 | [`optimize/_array/optimize.mojo`](../numax/optimize/_array/optimize.mojo) |
| `secant` — the one root finder here that uses no derivative at all, for objectives whose derivative lies | 2 | [`optimize/_array/optimize.mojo`](../numax/optimize/_array/optimize.mojo) |
| `minimize_scalar` — `scipy.optimize.minimize_scalar`, dispatching on `method=` to the three below | 2 | [`optimize/_array/optimize.mojo`](../numax/optimize/_array/optimize.mojo) |
| `brent`, `golden` — one-variable minimization from a downhill *direction*, which the search expands into a bracket | 2 | [`optimize/_array/optimize.mojo`](../numax/optimize/_array/optimize.mojo) |
| `fminbound` — the same engine constrained to `[lower, upper]`, which the answer may not leave | 2 | [`optimize/_array/optimize.mojo`](../numax/optimize/_array/optimize.mojo) |
| `minimize` — `scipy.optimize.minimize`, dispatching on `method=` to the three below | 2 | [`optimize/_array/optimize.mojo`](../numax/optimize/_array/optimize.mojo) |
| `bfgs` — quasi-Newton minimization to a tolerance, returning `ArrayMinimizeResult` | 2 | [`optimize/_array/optimize.mojo`](../numax/optimize/_array/optimize.mojo) |
| `cg` — Polak-Ribière conjugate gradients under a strong-Wolfe line search; one direction vector rather than an `n × n` inverse Hessian | 2 | [`optimize/_array/optimize.mojo`](../numax/optimize/_array/optimize.mojo) |
| `least_squares`, `curve_fit` — Levenberg-Marquardt, the second with the data as a runtime argument | 2 | [`optimize/_array/optimize.mojo`](../numax/optimize/_array/optimize.mojo) |
| `nelder_mead` — derivative-free simplex, for objectives whose gradient exists but should not be trusted | 2 | [`optimize/_array/optimize.mojo`](../numax/optimize/_array/optimize.mojo) |

The objective is an ordinary `FloatLike` kernel, so `bfgs` evaluates it at
`Gradient` and gets every partial derivative *exactly* — there is no `jac`
argument to pass. `least_squares` and `curve_fit` get the entire Jacobian
from one call per iteration for the same reason, where a forward difference
would cost `n_params + 1`. A central difference cannot beat about `ε^(2/3)` relative
accuracy; AD has neither the truncation nor the cancellation term.

`minimize`, `minimize_scalar` and `root_scalar` are the SciPy-shaped entry
points and spell their methods the way SciPy does — `minimize[2, rosenbrock, method="nelder-mead"](x0)`. `tol` and
`max_iter` default *per method* rather than globally, because the three do
not measure the same thing: `bfgs` and `cg` stop on `max|∇f| < 1e-8`,
`nelder_mead` on a simplex spread below `1e-10`; `brent` and `golden` use
`sqrt(eps)`, the floor a quadratic minimum puts on locating `x` at all,
while `fminbound` keeps SciPy's looser `1e-5` for that method.

`root_scalar` splits its arguments the way SciPy does and refuses to blur
them: a `bracket` is an interval the search may not leave, an `x0` is a
guess it may. A bracketing method handed only `x0`, or a guess method handed
a `bracket`, raises rather than quietly promising a guarantee it does not
have.

An unrecognized method raises rather than failing to compile, which is a Mojo limitation and not a
choice — a `where` clause cannot compare `StaticString`s, and an untaken
`comptime if` branch is still constraint-checked, so neither the signature
nor the dead branch can reject the value. What it will never do is fall
through to a different algorithm.

> Run it: `pixi run example-optimize` ·
> [`optimize.mojo`](../examples/advanced/optimize.mojo)

## `numax.integrate`

`solve_ivp`, `rk4_system`, `dopri5` and `dopri5_step` take their state through the `TensorLike` bound and copy it once into the owned `Static` the callback receives; `trapezoid`, `simpson`, `cumulative_trapezoid`, `cumulative_simpson` and `romb` take samples the same way.

| Surface | Tier | Where |
|---|---|---|
| `trapezoid`, `simpson`, `cumulative_trapezoid`, `cumulative_simpson`, `romb` over sampled `Tensor`s — `trapezoid(y, dx)`, `simpson(y, x)`, exactly `scipy.integrate`'s signatures, SciPy's even-count Simpson correction and its per-interval cumulative Simpson included; `romb` on `2^k + 1` samples, its level sums one device launch | 2 | [`integrate/quadrature.mojo`](../numax/integrate/quadrature.mojo) |
| `gauss_legendre`, `simpson`, `trapezoid` over a `FloatLike` function — fixed node count; the Gauss-Legendre nodes are Legendre roots found by numax's own Newton solver | 1 | [`integrate/_array/quadrature.mojo`](../numax/integrate/_array/quadrature.mojo) (`numax.integrate`'s `Array` tier) |
| `rk4_system`, `dopri5`, `dopri5_step`, `solve_ivp` over a `Tensor` state — every stage an `elementwise` launch on the state's device, `gpu=True` on the accelerator; `solve_ivp` shares the scalar controller and takes the same steps at `n == 1`; with `t_eval` it returns an `IVPSolution` (SciPy's `n x m` `y`) read off RK45's fourth-order continuous extension, `dense_output=True` keeps a callable `DenseOutput`, and an `event` function (with `terminal`, `direction`) is located by Brent on the interpolant | 2 | [`integrate/ode.mojo`](../numax/integrate/ode.mojo) |
| `rk4`, `rk4_system`, `dopri5_step`, `dopri5_with_error`, `dopri5` over a `FloatLike` right-hand side — fixed-step, one state or `n` register-resident components, with the embedded error estimate | 1 | [`integrate/_array/ode.mojo`](../numax/integrate/_array/ode.mojo) (`numax.integrate`'s `Array` tier) |
| `solve_bvp` — SciPy's two-point boundary-value solver (Lobatto IIIA collocation, damped Newton, 5-point residual estimate and its mesh rule), returning a `BVPResult` with `sol(xq)`; every phase a device kernel at `gpu=True`, the Newton system a dense run-time-order LU | 2 | [`integrate/bvp.mojo`](../numax/integrate/bvp.mojo) |
| `quad`, `quad_vec` — adaptive quadrature to a tolerance, returning `QuadResult` | 2 | [`integrate/integrate.mojo`](../numax/integrate/integrate.mojo) |
| `solve_ivp` (scalar state) — adaptive step-size control, returning `ScalarIVPResult` | 2 | [`integrate/integrate.mojo`](../numax/integrate/integrate.mojo) |
| `solve_ivp_stiff` — A-stable implicit trapezoid, for the problem whose step size stability rather than accuracy decides | 2 | [`integrate/integrate.mojo`](../numax/integrate/integrate.mojo) |

Because the integrand is a `FloatLike` kernel, differentiating through an
integral is just calling the same quadrature at `Dual`. 1024 ODE trajectories
run one per GPU thread with solution sensitivities from the same integrator.

> Run it: `pixi run example-quadrature` ·
> [`quadrature.mojo`](../examples/intermediate/quadrature.mojo) ·
> `pixi run example-ode` (needs a GPU) ·
> [`ode.mojo`](../examples/advanced/ode.mojo)

## `numax.interpolate`

The `Tensor` tier takes its nodes, coefficients and query points through the `TensorLike` bound, by borrow, so `interp(TensorView(...), xp, fp)` is one `interp`.

Two tiers, one import each, on the `numax.linalg` pattern. MAX has no
interpolation at arbitrary points — its `nn.resize_*` kernels resample a
whole image onto a fixed grid by a scale factor — so both tiers are
numax's own.

| Surface — over `Tensor`, from `numax.interpolate` | Where |
|---|---|
| `interp` — `numpy.interp`: linear lookup of `(xp, fp)` at a tensor of points, with `left`/`right`; one launch, a bisection per query | [`interpolate/interp.mojo`](../numax/interpolate/interp.mojo) |
| `horner` — `numpy.polynomial.polynomial.polyval`: ascending coefficients at a tensor of points | [`interpolate/interp.mojo`](../numax/interpolate/interp.mojo) |
| `CubicSpline` — `scipy.interpolate.CubicSpline` on knots that need not be uniform, `bc_type` `"not-a-knot"` (default), `"natural"`, `"clamped"`, the slopes from SciPy's own tridiagonal rows through `numax.linalg.solve_banded`, or on the device by cyclic reduction when the knots live there; `spline[nu=k](points)` is the `k`-th derivative, `integrate(a, b)` the exact integral; extrapolates by default | [`interpolate/spline.mojo`](../numax/interpolate/spline.mojo) |
| `BSpline`, `make_interp_spline` — any degree to 15 in the B-spline basis, SciPy's `(t, c, k)`; Cox-de Boor evaluation one lane per point, `derivative`/`antiderivative`/`integrate` by SciPy's coefficient maps, and the interpolant with SciPy's default knots, its collocation system banded on the host and dense on the device | [`interpolate/bspline.mojo`](../numax/interpolate/bspline.mojo) |
| `PchipInterpolator`, `Akima1DInterpolator`, `CubicHermiteSpline` — shape-preserving, Akima's, and prescribed-slope cubics; all four share one `PPoly` form and one evaluation kernel. Akima is NaN outside the knots by default, as SciPy's is | [`interpolate/spline.mojo`](../numax/interpolate/spline.mojo) |
| `Chebyshev.fit(x, y)`, `chebval` — `numpy.polynomial.chebyshev`'s least-squares fit to *data* on `[min x, max x]`, the Chebyshev Vandermonde solved by `numax.linalg.lstsq`, and Clenshaw evaluation per lane | [`interpolate/chebyshev.mojo`](../numax/interpolate/chebyshev.mojo) |
| `RegularGridInterpolator` — `scipy.interpolate`'s, in two dimensions: a `rows x cols` value matrix on rectilinear axes, `"linear"` or `"nearest"`, with `bounds_error`, `fill_value` and `extrapolate` (SciPy's `fill_value=None`) | [`interpolate/grid.mojo`](../numax/interpolate/grid.mojo) |
| `interpn` — `scipy.interpolate.interpn` in up to eight dimensions, linear (the `2^d` cell corners) or nearest, SciPy's out-of-range settings; the axes concatenated in one vector, their lengths read off `values`' shape; one lane per point on the inputs' device, the bounds check a device reduction | [`interpolate/grid.mojo`](../numax/interpolate/grid.mojo) |
| `RBFInterpolator`, `NearestNDInterpolator`, `griddata` — scattered data in any dimension: SciPy's radial basis interpolant (eight kernels, polynomial tail, smoothing) assembled and factored on the device, the nearest site through `KDTree`, and `griddata(method="nearest")` | [`interpolate/scattered.mojo`](../numax/interpolate/scattered.mojo) |

Tier 2: one `elementwise` launch over the queries, and inside it a lane
bisects the knots — the data-dependent branch the `Array` tier cannot make.
The grid is borrowed (`mut`), not consumed, since it is queried many times.

| Surface — over `Array[T, n]`, from `numax.interpolate`'s `Array` tier | Where |
|---|---|
| `horner` — polynomial evaluation at one `FloatLike` value | [`interpolate/_array/interp.mojo`](../numax/interpolate/_array/interp.mojo) |
| `ArrayCubicSpline`, `ArrayChebyshev` — the `scipy.interpolate`-shaped objects: built once, called many times, `__call__` evaluates. `ArrayChebyshev[T, n].fit[f](a, b)` fits and keeps the coefficients | [`interpolate/_array/interp.mojo`](../numax/interpolate/_array/interp.mojo) |
| `cubic_spline_moments`, `cubic_spline_eval` — natural cubic splines over `numax.linalg`'s `Array` tier's tridiagonal solve, on a uniform grid (`x0`, `h`) or on the knots `x` themselves. The uniform pair is what the `CubicSpline` object wraps; both stay public because they are what a GPU-launchable kernel calls | [`interpolate/_array/interp.mojo`](../numax/interpolate/_array/interp.mojo) |
| `chebyshev_fit`, `chebyshev_eval` — Chebyshev fit of a `FloatLike` function at its nodes, and Clenshaw evaluation | [`interpolate/_array/interp.mojo`](../numax/interpolate/_array/interp.mojo) |

Tier 1, 1-D, and the tier that differentiates: a spline or a Chebyshev fit
at `Dual` carries derivatives with respect to whatever the knots or the
interval depend on.

## `numax.fft`

The transforms that *consume* their argument (`fft`, `rfft`, `irfft`, `fftshift`, `dct` and their siblings, all spelled `var x`) still take an owned `Tensor` or `Spectrum`: they reuse its storage and hand it back, which a borrowed `TensorView` has no storage to give. Their `[dtype, n]` parameters are inferred from the argument as before.

Radix-2 Cooley-Tukey at a power of two; over `Tensor`, Bluestein's chirp-z
at every other length, so the `Tensor` tier takes any `n > 0` and the
`Array` tier stays power-of-two (Bluestein triples the register footprint
that tier is built around). MAX ships **no forward FFT at all** — its only transform is `nn.irfft`, inverse-only,
last-axis-only and NVIDIA-only over the private `_cufft` — so there is
nothing to route to and both tiers here are numax's own.

Two tiers, one import each, the same split `numax.linalg` makes. The size
is what chooses: an `Array` holds its data in registers and a `Tensor` does
not.

| Surface — over `Tensor`, from `numax.fft` | Where |
|---|---|
| `fft`, `ifft` — complex forward and inverse, travelling as a `Spectrum` real/imaginary pair, since a `dtype`-monomorphic tensor cannot hold a `Complex` | [`fft/fft.mojo`](../numax/fft/fft.mojo) |
| `rfft`, `irfft` — real input, half spectrum, and back (`irfft[n=...]`, since `n` cannot be read off the half) | [`fft/fft.mojo`](../numax/fft/fft.mojo) |
| `fft2`, `ifft2`, `rfft2` — rectangular 2-D transforms: the same lane engine along the rows, then along the columns through a zero-copy transposed view | [`fft/fft.mojo`](../numax/fft/fft.mojo) |
| `hfft`, `ihfft` — the Hermitian pair, as `irfft`/`rfft` of a conjugate with the scaling mirrored; and `norm=` (`"backward"`, `"ortho"`, `"forward"`, NumPy's three) on every `Tensor`-tier transform, one scaling launch per half when it is not the default | [`fft/fft.mojo`](../numax/fft/fft.mojo) |
| `fftn`, `ifftn` at any rank; `rfftn`, `irfftn` at ranks 1 to 3; `irfft2` — one engine pass per axis, each writing through a transposed view so the next axis is last, with no transpose pass | [`fft/fft.mojo`](../numax/fft/fft.mojo) |
| `fftshift`, `ifftshift` — centring, at rank 1 and over both axes of a matrix; the two differ for odd `n` | [`fft/fft.mojo`](../numax/fft/fft.mojo) |
| `fftfreq`, `rfftfreq` — frequency grids, filled on the device when `ctx` is one | [`fft/fft.mojo`](../numax/fft/fft.mojo) |
| `next_fast_len` — the next power of two, the length this engine is fast at; a non-power-of-two `n` costs three transforms of `next_fast_len(2n - 1)` | [`fft/fft.mojo`](../numax/fft/fft.mojo) |
| `dct`, `idct`, `dst`, `idst` — types I-IV, `norm` `"backward"`/`"ortho"`/`"forward"`, SciPy's definitions; each is one complex DFT of length `2N` (`2(N∓1)` for type I) between a gather-and-weight pass and a twiddle-and-project pass, so all eight are three host tables over one kernel pair | [`fft/trig.mojo`](../numax/fft/trig.mojo) |
| `dctn`, `idctn`, `dstn`, `idstn` — the same transforms along every axis at any rank: one batched pass per axis, each writing bin-major so the axes rotate into place with no transpose pass | [`fft/trig.mojo`](../numax/fft/trig.mojo) |

Tier 2: the stage loop is on the host and every launch it makes is a
device kernel, so the data stays device-resident between them but nothing
here runs *inside* a kernel body. Per axis that is
`1 + ceil((log2(n) - 6) / 2)` launches -- one fused kernel that does the
bit-reversal gather and the first six stages in registers, then one
radix-4 kernel per remaining pair of stages, then a radix-2 kernel when an
odd stage is left. `gpu=True` is `float32` on Apple
silicon, which is Metal's limit on `double` rather than this module's.

| Surface — over `Array[Complex[T], n]`, from `numax.fft`'s `Array` tier | Where |
|---|---|
| `fft`, `ifft` — complex forward and inverse | [`fft/_array/fft.mojo`](../numax/fft/_array/fft.mojo) |
| `rfft`, `irfft` — real input, half spectrum | [`fft/_array/fft.mojo`](../numax/fft/_array/fft.mojo) |
| `fft2`, `ifft2` — square 2-D transforms | [`fft/_array/fft.mojo`](../numax/fft/_array/fft.mojo) |
| `fftfreq`, `rfftfreq`, `fftshift` — frequency grids and centring | [`fft/_array/fft.mojo`](../numax/fft/_array/fft.mojo) |
| `circular_convolve` — convolution in the transform domain | [`fft/_array/fft.mojo`](../numax/fft/_array/fft.mojo) |

Tier 1, and the only tier that differentiates: the butterfly is `Complex`
arithmetic over `FloatLike`, so `fft` at `Complex[Dual[Float64]]` returns the
transform and its derivative with no adjoint rule written anywhere.

## `numax.signal`

Every routine takes its signals through the `TensorLike` bound, by borrow, with the filter taps and the signal as separate conformers, so `lfilter(b, a, TensorView(...))` filters a sub-block of a recording in place of a copy.

Two tiers, one import each, on the `numax.linalg` pattern. MAX ships the
neural-network convolution (`nn.conv`: NHWC, channels and filters,
GPU-only with a pack-the-filter CPU sibling) and no signal-processing one;
`signal/convolution.mojo` records why the 1-D sum is written rather than
routed.

| Surface — over `Tensor`, from `numax.signal` | Where |
|---|---|
| `convolve`, `correlate` — `numpy.convolve`/`numpy.correlate` in `MODE_FULL` (default), `MODE_SAME` and `MODE_VALID`, one `elementwise` launch of dot products over the overlap | [`signal/convolution.mojo`](../numax/signal/convolution.mojo) |
| `convolve2d`, `correlate2d` — the direct 2-D forms in `MODE_FULL`/`MODE_SAME`/`MODE_VALID` with SciPy's `"fill"`/`"wrap"`/`"symm"` boundaries and `fillvalue`, one device lane per output element; `MODE_SAME` windows are SciPy's for each operation | [`signal/convolution.mojo`](../numax/signal/convolution.mojo) |
| `fftconvolve` — the same answer through `numax.fft`: pad to `next_fast_len(m + k - 1)`, multiply the `rfft`s, `irfft`, slice; the route for a long kernel | [`signal/convolution.mojo`](../numax/signal/convolution.mojo) |
| `boxcar`, `hann`, `hamming`, `blackman`, `bartlett`, `kaiser`, `tukey`, `gaussian`, `flattop`, `nuttall`, `chebwin`, `get_window` — `scipy.signal.windows` as `Tensor` factories, symmetric (`sym=True`, the factories' default) or periodic (`get_window`'s default `fftbins=True`); a device `ctx` fills on the device in one launch | [`signal/windows.mojo`](../numax/signal/windows.mojo) |
| `sawtooth`, `square`, `chirp` (linear, quadratic, logarithmic, hyperbolic) — SciPy's generators, one launch over the sample times each with `gpu: Bool`; the square wave is `numax.signal.square`, since the root `square` is `x * x` | [`signal/waveforms.mojo`](../numax/signal/waveforms.mojo) |
| `upfirdn`, `resample_poly` — polyphase upsample-filter-downsample in one pass (one device lane per output, `len(h) / up` taps each), and SciPy's rational resampler over it with its Kaiser-window lowpass; `firwin` takes a Kaiser `beta` | [`signal/filters.mojo`](../numax/signal/filters.mojo) |
| `lfilter`, `lfilter_zi`, `filtfilt`, `sosfilt` — the recursive filters, SciPy's transposed direct form II, odd-padded forward-backward pass, second-order cascade. **Host-side by nature**: a recurrence has no lanes to launch. It reads and writes through the tensor's own host mapping rather than a `List` copy, computes at `dtype` (where SciPy computes), and runs its passes in place — `filtfilt` filters one extension buffer forwards then backwards over itself, `sosfilt` chains sections through one | [`signal/filters.mojo`](../numax/signal/filters.mojo) |
| `medfilt`, `detrend`, `savgol_filter` — a window per lane, one launch each; `savgol_filter` in all five of SciPy's edge modes and any derivative order, `detrend` linear or constant through two reductions | [`signal/filters.mojo`](../numax/signal/filters.mojo) |
| `resample`, `firwin` — Fourier resampling with SciPy's Nyquist-bin rule, and the window-method design for lowpass, highpass, bandpass, bandstop and multiband responses | [`signal/filters.mojo`](../numax/signal/filters.mojo) |
| `periodogram`, `welch`, `spectrogram`, `stft` — SciPy's conventions (density/spectrum scaling, one-sided doubling, constant detrend, `stft`'s zero boundary and `sum(w)` scale); every frame is one row of one batched transform on `numax.fft`'s lane engine; results are the `Periodogram`/`Spectrogram`/`STFT` structs | [`signal/spectral.mojo`](../numax/signal/spectral.mojo) |
| `hilbert` — the analytic signal as a real/imaginary pair | [`signal/spectral.mojo`](../numax/signal/spectral.mojo) |
| `find_peaks` — local maxima with `height`, `threshold`, `distance`, as an `int64` index tensor like `nonzero`, found on the device at `gpu=True` | [`signal/peaks.mojo`](../numax/signal/peaks.mojo) |
| `peak_widths` (`PeakWidths`), `argrelextrema`, `argrelmax`, `argrelmin` — SciPy's width at a relative height of the prominence with interpolated crossings, one device thread per peak; relative extrema over `order` neighbors under `"clip"` or `"wrap"`, one flag launch and the device compaction | [`signal/peaks.mojo`](../numax/signal/peaks.mojo) |
| `butter`, `cheby1`, `cheby2`, `ellip`, `iirfilter`, `freqz` — IIR design on SciPy's exact route (analog prototype, warped edge, `lp2lp`/`lp2hp`/`lp2bp`/`lp2bs`, bilinear at `fs = 2`, `zpk2tf`) into a `TransferFunction`, and the response on the unit circle. Each family takes a single `wn` for `"lowpass"`/`"highpass"` at `order`, or a `(low, high)` tuple for `"bandpass"`/`"bandstop"` at `2 * order` — the band forms double the order and a `StaticString` cannot steer a return type, so the tuple is the dispatch. `iirfilter` is the named-`ftype` front door over all four; an unknown name raises. `ellip` takes its complete `K(m)` from an arithmetic-geometric mean local to the module rather than the tier-1 `elliptic_k`, whose `2e-8` would show up in the coefficients | [`signal/design.mojo`](../numax/signal/design.mojo) |
| `output=OUTPUT_BA`/`OUTPUT_ZPK`/`OUTPUT_SOS` on every design (SciPy's `output=`), `ZerosPolesGain`, `tf2zpk`, `zpk2sos`, `tf2sos`, `sos2tf`, `sosfreqz`, `sosfilt_zi`, `sosfiltfilt` — second-order sections paired by SciPy's `"nearest"` algorithm, transcribed branch for branch, so a design's sections are SciPy's; `tf2zpk`'s roots are the balanced companion matrix's eigenvalues by host Francis QR, `numpy.roots`' route; `sosfreqz` multiplies the sections' own responses and `sosfiltfilt` runs each section's device recurrence forward and back, both with `gpu: Bool` | [`signal/design.mojo`](../numax/signal/design.mojo) |
| `buttord`, `cheb1ord`, `cheb2ord`, `ellipord` (`FilterOrder`) — the lowest order meeting a passband loss and stopband attenuation, and the edge to design it at, SciPy's computation step for step including its bounded Brent search for a bandstop; the order is a run-time answer to write into the design's compile-time `order` | [`signal/design.mojo`](../numax/signal/design.mojo) |
| `iirnotch`, `iirpeak`, `bilinear`, `group_delay` (`GroupDelay`), `lfiltic` — SciPy's second-order notch and peak, the analog-to-digital bilinear transform, the group delay by SciPy's `C'/C` method with one device lane per frequency, and the state that continues a filter from past outputs and inputs; `lfilter(b, a, x, zi)` starts from that state and returns `LfilterResult(y, zf)`, SciPy's `(y, zf)`, so a signal filters in blocks | [`signal/design.mojo`](../numax/signal/design.mojo), [`signal/filters.mojo`](../numax/signal/filters.mojo) |

Tier 2: host-driven, device-resident; the windows fill on the device for a
device `ctx`. `apply_window` has no `Tensor` spelling because `multiply` already is
one.

| Surface — over `Array[T, n]`, from `numax.signal`'s `Array` tier | Where |
|---|---|
| `convolve` (`mode=MODE_FULL`, the default, or `same`), `correlate` — direct sums over comptime-sized `Array`s | [`signal/_array/signal.mojo`](../numax/signal/_array/signal.mojo) |
| `hann`, `hamming`, `blackman`, `apply_window` — compile-time tables, so they work inside a GPU kernel body | [`signal/_array/signal.mojo`](../numax/signal/_array/signal.mojo) |
| `lfilter` — the recursive difference equation a convolution cannot express; `firwin` — lowpass taps by the window method | [`signal/_array/signal.mojo`](../numax/signal/_array/signal.mojo) |

Tier 1; `numax.fft.circular_convolve` is that tier's transform-domain
route.

## `numax.stats`

Every routine here takes its tensor arguments through the `TensorLike`
bound (`sum(v)` on a `TensorView` is `sum(a)` on its tensor, checked by
`tests/stats/test_statistics.mojo`), reads extents from the argument's
layout (`cov(m)` rather than `cov[dtype, rows, n](m)`), and takes them by
borrow. Reductions that flatten carry `where is_row_major[T]`.

| Area | Surface | Where |
|---|---|---|
| Reductions | `sum`, `prod`, `mean`, `median`, `mode`, `min`, `max`, `argmin`, `argmax`, `cumsum`, `cumprod`, `variance`, `stddev` — every one takes a `Tensor` and covers all of it. `sum`, `prod`, `min`, `max`, `argmax`, `argmin`, `mean`, `variance` and `stddev` fold through a MAX monoid (`ReduceSum`, `ReduceProduct`, `ReduceMin`, `ReduceMax`, `ArgMax`, `ArgMin`, `Welford`) on either target under a `gpu: Bool` parameter, and never download the tensor; a mismatched target falls back to the host walk and says so on `stderr`. `sum` and `prod` are reassociated by the monoid. `median`, `mode`, `cumsum` and `cumprod` need a whole slice or a running prefix rather than a fold: `cumsum`/`cumprod` are a device scan at `gpu=True`, the whole-tensor `median` is a device sort and a two-element gather at `gpu=True` and an `O(n)` quickselect on the host (sharing `stats/quantiles.mojo`'s), and `mode` and the axis-wise `median` and `mode` sort every slice on the device at once at `gpu=True`. `mean`, `variance`, `stddev` and `cumsum` also have a `FloatLike`-generic `List[T]` form | [`stats/statistics.mojo`](../numax/stats/statistics.mojo) |
| Reductions along one axis | `sum[axis=k](a)`, and the same second overload on `prod`, `min`, `max` and `mean`, plus `variance_axis[axis=k](a)` returning mean and variance from one traversal — `numpy.sum(a, axis=k)` and friends, at any rank above 1. The axis is a compile-time parameter and drops from the result, whose remaining extents are run-time values -- or, with `keepdims=True` (on `sum`, `prod`, `min`, `max`, `mean`, `median`, `mode`, `argmax` and `argmin`), stays at extent 1 so the result broadcasts back against `a`. These fold through `numax.core.rowwise`'s `sum_axis`/`prod_axis`/`min_axis`/`max_axis` and carry the same `gpu: Bool`; the axis-wise `argmin`/`argmax` route to `nn.argmaxmin` instead, MAX's only axis-taking entry point | [`stats/statistics.mojo`](../numax/stats/statistics.mojo) |
| Order statistics | `quantile`, `percentile` — under all thirteen `numpy.quantile` methods, one value or a tensor of probabilities; `nanquantile`, `nanpercentile`, `nanmedian`; `scipy.stats.iqr` with `interpolation` and `nan_policy`. On the host by **selection, not a sort**: all thirteen methods read one or two order statistics, so a three-way quickselect places exactly those in `O(n)`; the vector-`q` overloads sort once instead when `3 m >= log2 n`. At `gpu=True`, a device sort and one gather of just those order statistics, value for value the host's answer | [`stats/quantiles.mojo`](../numax/stats/quantiles.mojo) |
| Binning | `histogram` — ten uniform bins by default, or a fixed range, explicit edges, `density`, `weights`; `histogram2d`, `histogramdd` with one bin count per dimension as parameters; `bincount` with `minlength` and weights; `digitize` on increasing or decreasing edges. NumPy's edge rules: last edge inclusive, out-of-range dropped | [`stats/histograms.mojo`](../numax/stats/histograms.mojo) |
| Correlation | `cov`, `corrcoef` for a pair or a variables-by-observations matrix — centering through MAX's `Welford` monoid, then `C C^T` as one `linalg.matmul` with `transpose_b=True`, so both take `gpu: Bool = False` and run where the tensor lives (the pair form stacks into a `2 x n` and reuses the matrix path); `pearsonr`, `spearmanr`, `kendalltau` (tau-b, asymptotic p) with two-sided p-values through `t.sf`/`norm.sf`; `linregress` with both standard errors (`pearsonr`, `spearmanr`, `kendalltau`, `linregress`, `rankdata` and `zscore` take `gpu: Bool = False` and run on the device, reading back only scalars or keeping the ranks there); `rankdata` under all five tie methods; `zscore` | [`stats/correlation.mojo`](../numax/stats/correlation.mojo) |
| Shape and summary | `skew`, `kurtosis` (Fisher by default, `bias=False` for `G1`/`G2`), `sem`, `gmean` (weighted too), `hmean`, `entropy` (Shannon, or relative to `qk`, any `base`), `trim_mean`, `describe` — `scipy.stats`' conventions | [`stats/descriptive.mojo`](../numax/stats/descriptive.mojo) |
| Hypothesis tests | `ttest_1samp`, `ttest_ind` (Student or Welch), `ttest_rel`, `chisquare`, `ks_1samp` (a compile-time `cdf`), `f_oneway`, `mannwhitneyu`, the `k`-group `kruskal` (tie-corrected), `levene` (median or mean center) and `bartlett`, and the normality tests `skewtest`, `kurtosistest`, `normaltest` (D'Agostino-Pearson) and `jarque_bera`, and the exact and contingency tests `fisher_exact`, `binomtest` and `chi2_contingency` (Yates-corrected, returning the expected table) — SciPy's `alternative`s, statistics, p-values and degrees of freedom through `t.sf`/`chi2.sf`/`f.sf`/`norm.sf`, every test but `ks_1samp` running its sums, ranks and counts on the device at `gpu=True`; `ks_1samp`'s two-sided p is the asymptotic Kolmogorov law, and `mannwhitneyu` is always asymptotic | [`stats/hypothesis.mojo`](../numax/stats/hypothesis.mojo) |
| NaN-ignoring reductions | `nansum`, `nanprod`, `nanmean`, `nanvar`, `nanstd`, `nanmin`, `nanmax`, `nanargmin`, `nanargmax` — `isnan`, a `select` against a fill, and the plain reduction or `argmin`/`argmax`; every piece takes `gpu: Bool = False` and each of these forwards it, so at `gpu=True` the call stays on the device and only the answer comes back. An all-NaN input raises where NumPy warns (and where NumPy also raises, for the two `nanarg`s) | [`stats/nanfunctions.mojo`](../numax/stats/nanfunctions.mojo) |
| Range, weighted mean, moments | `ptp`, `average(x, weights)`, `scipy.stats.moment(x, order, center)` — compositions of the existing reductions | [`stats/statistics.mojo`](../numax/stats/statistics.mojo) |
| Distributions | `scipy.stats`-shaped namespaces — `norm`, `expon`, `gamma`, `chi2`, `beta`, `t`, `f`, `poisson`, `binom`, and the closed-form `lognorm`, `weibull_min`, `cauchy`, `laplace`, `rayleigh`, `logistic`, `pareto` and `uniform_dist` (SciPy's `uniform`; `numax.stats.uniform` is the sampler), and the discrete `bernoulli`, `geom`, `nbinom` and `hypergeom` (whose `cdf`/`ppf` are fixed-count sums capped at a compile-time `max_k`) — each with the eight `scipy.stats` methods: `.pdf` (`.pmf`) and `.logpdf` (`.logpmf`), `.cdf` and `.logcdf`, `.sf` and `.logsf`, `.ppf` and `.isf` -- plus `.rvs` from a `Generator` (its exact samplers, or `ppf` inversion for `t` and `f`, on the device at `gpu=True`) and the `Float64` summaries `.mean`, `.var`, `.std`, `.interval` and `.entropy`. The discrete `.ppf`s return SciPy's smallest integer `k` with `cdf(k) >= p`, by a fixed-count branchless scan capped at a compile-time `max_k`. `.pdf`/`.pmf`, `.cdf` and `.ppf` each also take a `Tensor` with the parameters as scalars -- `norm.cdf(samples, mu, sigma)` -- driven by `map` at SIMD width on the host or one thread per element at `gpu=True`, so a batch of p-values or quantiles never leaves the device. Reached as `numax.stats.norm.cdf(...)`; not re-exported at the root, where `gamma` and `beta` are the special functions | [`stats/distributions.mojo`](../numax/stats/distributions.mojo) |
| Multivariate normal | `multivariate_normal.logpdf`/`pdf` of each row through the Cholesky factor and one triangular solve against every centered row at once, `rvs` through `Generator.multivariate_normal`, `entropy` -- `scipy.stats.multivariate_normal`, on the device at `gpu=True` | [`stats/multivariate.mojo`](../numax/stats/multivariate.mojo) |
| Density and spread | `ecdf` (distinct values and the empirical CDF, `ECDFResult`), a 1-D `gaussian_kde` (Scott's or Silverman's rule, or an explicit factor; one lane per query point), `median_abs_deviation` — each on the input's device at `gpu=True` | [`stats/density.mojo`](../numax/stats/density.mojo), [`stats/descriptive.mojo`](../numax/stats/descriptive.mojo) |
| Resampling inference | `bootstrap` (`"percentile"`, `"basic"`, `"BCa"`; one- or two-sided; `BootstrapResult`), `permutation_test` (`"independent"`, `"samples"`, `"pairings"`; exact enumeration when there are at most `n_resamples` rearrangements; `PermutationTestResult`) — the statistic is a batched compile-time function, one value per row, and the draw, gather and statistic run on the data's device at `gpu=True` | [`stats/resampling.mojo`](../numax/stats/resampling.mojo) |
| Sampling | `uniform`, `normal`, `exponential`, `randint`, `randbool`, `seed`, and `Generator` (which also draws `gamma`, `beta`, `lognormal`, `poisson`, `binomial`, `negative_binomial` and `hypergeometric` by fixed-attempt rejection within each element's own block of the stream, so they fill on the device too; and `permutation`, `shuffle`, `choice` with or without replacement or at weights, `multivariate_normal` by Cholesky, and `spawn` for independent children) — a named stream, so two generators built from one seed agree and neither is disturbed by what else touched the global RNG (`numpy.random.Generator`'s shape). Every draw is Philox word `i` for element `i`, so `gpu=True` with a device context fills the tensor on the device, one thread per element and no host round trip, and produces the same tensor the host does | [`stats/random.mojo`](../numax/stats/random.mojo) |

`mean`/`variance`/`stddev`/`cumsum` also have a `FloatLike`-generic form over
`List[T]`, so calling them at `Compensated` matches a float64 reference where
`SIMD` drifts — the one place the parity surface and the composable-type spine
meet. The distributions are built on `numax.special`'s incomplete gamma and
beta, so they inherit its accuracy bounds. There is no `Random[FloatLike]`
conformer: sampling is not differentiable, so the trait contract does not fit.

> Run it: `pixi run example-statistics` ·
> [`statistics.mojo`](../examples/intermediate/statistics.mojo) ·
> `pixi run example-random-ensemble` (needs a GPU) ·
> [`random_ensemble.mojo`](../examples/intermediate/random_ensemble.mojo)

## `numax.sparse`

| Surface | Tier | Where |
|---|---|---|
| `CSRMatrix`, `CSCMatrix`, `COOMatrix` — CPU- and GPU-resident sparse formats with `tocsr`/`tocsc`/`tocoo`/`todense`/`from_dense`/`transpose`/`diagonal`/`eliminate_zeros`/`sum_duplicates`/`sort_indices`, sparse arithmetic (`+`, `-`, scalar `*`), Gustavson `CSR @ CSR`, and `eye_sparse`/`diags_sparse`/`spdiags`/`random_sparse` constructors | 2 | [`sparse/formats.mojo`](../numax/sparse/formats.mojo) |
| `spmv`, `spmv_into`, `spmm`, `spsolve_triangular` — parallel CPU and warp-cooperative GPU CSR SpMV/SpMM plus level-scheduled triangular solve with residency-aware auto-device dispatch | 2 | [`sparse/ops.mojo`](../numax/sparse/ops.mojo) |
| `LinearOperator`, `cg`, `minres`, `bicgstab`, `gmres`, `lsqr`, `eigsh`, `eigs`, `svds`, `splu`/`SparseLU`, `spsolve` — device-resident Krylov solvers (Jacobi/ILU(0) preconditioning), Lanczos/Arnoldi sparse eigen/SVD, and direct RCM-ordered sparse LU | 2 | [`sparse/linalg.mojo`](../numax/sparse/linalg.mojo) |

## `numax.spatial`

| Surface | Tier | Where |
|---|---|---|
| `cdist`, `pdist`, `squareform` — euclidean, squared euclidean, cityblock, chebyshev, minkowski, cosine and correlation, SciPy's definitions; one lane per pair on the inputs' device, the direct differences rather than the cancelling GEMM expansion | 2 | [`spatial/distance.mojo`](../numax/spatial/distance.mojo) |
| `KDTree` — median-split build on the host, then `query[k]` (`KDQuery`, nearest first), `query_ball_point` (`BallPoints`), `query_pairs`, and `count_neighbors` with Minkowski `p`-norms (`p = 1`, `2`, `inf`, general `p`) | 2 | [`spatial/kdtree.mojo`](../numax/spatial/kdtree.mojo) |
| `ConvexHull`, `Delaunay` (with `find_simplex` and simplex adjacency), `Voronoi` — 2-D/3-D computational geometry backing `LinearNDInterpolator`, `CloughTocher2DInterpolator`, and `griddata(method="linear"|"cubic")` | 2 | [`spatial/geometry.mojo`](../numax/spatial/geometry.mojo) |
| `Rotation`, `Slerp` — 3-D rotations (`from_quat`/`as_quat`, `from_matrix`/`as_matrix`, `from_euler`/`as_euler`, `from_rotvec`/`as_rotvec`, `*`, `.inv()`, CPU+GPU `.apply`) and spherical linear interpolation | 2 | [`spatial/transform.mojo`](../numax/spatial/transform.mojo) |

## `numax.ndimage`

| Surface | Tier | Where |
|---|---|---|
| `correlate`, `convolve`, `correlate1d`, `convolve1d`, `uniform_filter`, `gaussian_filter`, `gaussian_filter1d` (derivative order to 3), `median_filter`, `minimum_filter`, `maximum_filter` — rank 1 to 8, SciPy's five boundary modes (`reflect`, `mirror`, `nearest`, `wrap`, `constant`), scalar or per-axis `sigma`/`size` lists | 2 | [`ndimage/filters.mojo`](../numax/ndimage/filters.mojo) |
| `map_coordinates`, `shift`, `zoom` (both `grid_mode`s), `affine_transform`, `rotate` (CPU+GPU, `reshape=True/False`), `spline_filter`, `spline_filter1d` — B-spline interpolation of order 0 to 5 in all seven SciPy interpolation modes | 2 | [`ndimage/interpolation.mojo`](../numax/ndimage/interpolation.mojo) |
| `label` (`Labeled`), `sum_labels`, `center_of_mass`, `find_objects` (`BoundingBox`), `binary_erosion`, `binary_dilation`, `binary_opening`, `binary_closing`, `binary_fill_holes`, `grey_erosion`, `grey_dilation`, `distance_transform_edt` — connected components, measurements, binary & greyscale morphology, and exact Euclidean distance transform | 2 | [`ndimage/measurements.mojo`](../numax/ndimage/measurements.mojo), [`ndimage/morphology.mojo`](../numax/ndimage/morphology.mojo) |

## `numax.cluster`

| Surface | Tier | Where |
|---|---|---|
| `whiten`, `vq`, `kmeans`, `kmeans2` — SciPy's Lloyd loops (`kmeans` drops emptied codes and measures the final codebook, `kmeans2` keeps an empty cluster's centroid), from a given codebook or random distinct observations; the fused assignment and the centroid update one lane per observation or per (code, feature) on the device | 2 | [`cluster/vq.mojo`](../numax/cluster/vq.mojo) |
| `linkage` (all seven methods, from condensed distances or observations), `inconsistent`, `fcluster` (`inconsistent`, `distance`, `maxclust`) — the merges' distance matrix and its Lance-Williams updates on the device, SciPy's row sorting, union-find relabeling and depth-first cluster numbering on the host | 2 | [`cluster/hierarchy.mojo`](../numax/cluster/hierarchy.mojo) |

## `numax.io`

`nmx.save` and `numpy.save` take any `TensorLike`, so a `TensorView` of a sub-block writes as a file of that block's shape.

| Surface | Where |
|---|---|
| `numpy.load`, `numpy.load_dyn`, `numpy.save` — read/write `.npy` files byte-identical to NumPy (`numpy.save`/`numpy.load`) with zero Python dependency | [`io/npy.mojo`](../numax/io/npy.mojo), [`npy_interop.mojo`](../examples/basic/npy_interop.mojo) |
| `savez`, `loadz`, `NpzArchive`, `NpzFile` — pure-Mojo `.npz` uncompressed ZIP archive writer and reader, byte-compatible with `numpy.savez` / `numpy.load` | [`io/npz.mojo`](../numax/io/npz.mojo), [`test_npz.mojo`](../tests/io/test_npz_text.mojo) |
| `savetxt`, `loadtxt`, `loadtxt_1d` — delimited text I/O with `delimiter`, `comments`, `skiprows` and `fmt` support | [`io/text.mojo`](../numax/io/text.mojo), [`test_text.mojo`](../tests/io/test_npz_text.mojo) |
| `nmx.save`, `nmx.load` — numax's own `NMX1` binary format: little-endian, dtype/rank/shape in the header and checked on load | [`io/io.mojo`](../numax/io/io.mojo) |


`numpy.load` and `nmx.load` are *typed*: `dtype` and `dims` are compile-time
parameters the caller supplies, matching every other `numax.core.tensor`
factory, and the load raises if the file disagrees rather than inferring a
shape from it. `numpy.load_dyn[dtype, rank]` is the other way round, for a
file whose extents you do not know in advance: it reads them from the header
into the layout and hands back a `Dynamic`. The rank still has to be right,
since it is the tensor's type.

`numpy.load` rejects, with a message naming the fix: `fortran_order: True`
(column-major, so the payload order is not numax's), a big-endian `descr` like
`'>f4'` (nothing in numax byte-swaps), and a `descr` naming a different dtype.
For `.npz` archives use `savez`/`loadz` (`NpzArchive`/`NpzFile`) in
`numax.io.npz`. `bfloat16` and the float8 formats have no NumPy dtype at all,
so both directions raise for them.

Tier 2, `SIMD`-only, host-side.

> Run it: `pixi run example-npy-interop` ·
> [`npy_interop.mojo`](../examples/basic/npy_interop.mojo)

## Where rank stops

Rank is a compile-time variadic and `map`/`reduce` coalesce any contiguous
row-major tensor, but the surface above it is not uniformly rank-generic yet:

- `numax.stats`'s `sum`, `prod`, `min`, `max`, `mean`, `median`, `mode`,
  `argmin`, `argmax`, `cumsum` and `cumprod` each take an `axis=` through a
  second overload of its own name (`sum(a)` folds everything,
  `sum[axis=k](a)` folds one axis), and `numax.core.functional.reduce_axis`
  folds an arbitrary `combine` the same way.
- `numax.core.sorting` flattens, except `take`/`take_along_axis`, which
  gather along an axis at any rank, and `searchsorted`, which takes a whole
  tensor of queries.
- `transpose` permutes any rank (`transpose(a, 2, 0, 1)`), with `swapaxes`
  and `moveaxis` beside it; `concatenate`/`split`/`stack` join or cut along
  any axis at any rank through a second overload taking `axis`, keeping the
  rank-1 ones for when the result length should stay compile-time;
  `expand_dims`, `roll`, `tile` and `repeat` take an axis at any rank;
  `reshape` targets rank 2 or 3.
- The SciPy-shaped algorithms are fixed-size `Array` kernels: `linalg` is
  matrices, `fft2` a square transform, `rk4_system` an `n`-component state,
  while `quad`, `solve_ivp`, the splines and the distributions are 1-D.
- Binary operations broadcast between two arbitrary shapes under NumPy's
  rules (`broadcast_shapes`), but there is no fancy indexing.
  `broadcast_op_axis` broadcasts only in the direction that pairs with a
  reduction, which is the route that avoids a copy.

An extent that depends on a value has somewhere to live: each dimension of a
`Tensor` is independently compile-time or run-time, so `unique`, `extract` and
`take` return a right-sized result. A transposed or sliced view is walked by
`map_strided` / `reduce_strided`, which address elements through their own
strides; those two and `map`/`reduce`'s run-time overloads are CPU-only
because they launch through `enqueue_function`, which needs the extent in the
type. A run-time shape is not off the device: `numax.core._drive` launches it
through `max.algorithm.elementwise`.

## Accuracy

Every approximation documents an error bound, and `pixi run accuracy` measures
it against checked-in [mpmath](https://mpmath.org/) references at 50 digits.
`SIMD`'s float64 `exp`, `ln` and `erf` are numax's own
([`numax/core/libm.mojo`](../numax/core/libm.mojo), fdlibm's algorithms in
SIMD form, within one ulp) because Mojo's `std.math` versions are not
correctly rounded at `float64`; with them in place the special functions
measure at `1e-15` to `1e-13` relative, and the A&S polynomial families
(`j0`..`y1`, the elliptic integrals, `default_erf_approx`) at the bounds
their sources quote. Details:
[`bench/accuracy/README.md`](../bench/accuracy/README.md).
