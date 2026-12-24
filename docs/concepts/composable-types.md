---
title: Composable numeric types
section: Core Concepts
order: 2
summary: The FloatLike trait, all seven conformers, type nesting for Hessians and holomorphic derivatives, Tier 1 vs Tier 2 execution, and complete worked examples.
---

# Composable numeric types

Every algorithm in νMAX's register tier (`special`, `Array`-tier `linalg`, `optimize`, `integrate`, `interpolate`, `fft`, `signal`) is written once against the `FloatLike` trait in `numax.core.numeric`. The conformer you pass at the call site determines what the algorithm computes.

![One kernel through the FloatLike conformers](../diagrams/composable-types-pipeline.excalidraw.svg)

## The seven `FloatLike` conformers

| Conformer | What it computes | Typical use |
|---|---|---|
| `SIMD[dtype, width]` | Hardware `SIMD[dtype, width]` value | Baseline speed; compiles away to raw SIMD (0.998x hand-rolled loop) |
| `Dual[Inner]` | Value $f(x)$ and exact derivative $f'(x)$ via forward-mode AD | Sensitivities through `eigh`, `cholesky`, `rk4`, `gauss_legendre`, special functions |
| `Gradient[Inner, n]` | Value $f(x)$ and all $n$ partials $\nabla f(x)$ in one pass | Gradients for optimization and nonlinear least squares ($n \lesssim 32$) |
| `Compensated[dtype, width]` | Double-double pair $a + b$ carrying rounding error | Eliminating catastrophic cancellation in long sums and variances at `f32` |
| `Complex[Inner]` | Complex arithmetic $a + bi$ over any inner conformer | FFTs, roots, holomorphic functions |
| `Interval[Inner]` | Enclosure $[lo, hi]$ bounding $f(x)$ over an input interval | Validated bounds for monotone and polynomial kernels |
| `Decimal[width, scale]` | Exact base-10 fixed point (`0.1 + 0.2 == 0.3`) | Exact decimal accounting and fixed-scale transcendentals |

All seven conformers are built purely from `SIMD` fields with no heap pointers or allocations, so any of them can execute inside a GPU thread unmodified.

## One kernel, three meanings: `SIMD`, `Dual`, `Compensated`

**Source:** [`examples/basic/gaussian.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/basic/gaussian.mojo)
**Run:** `pixi run example-gaussian`

`numax.gaussian` is one line: `return (-(x * x)).exp()`. Calling it across 4,096 elements at native SIMD width with three different conformers computes the `float32` value, the exact derivative $-2x e^{-x^2}$, and a double-double `Compensated` value approaching `float64` accuracy from the exact same function:

```mojo
from std.math import exp
from std.sys.info import simd_width_of

from numax import Compensated, gaussian, map_deriv, map_kernel, zeros
from numax.core.functional import map

comptime dtype = DType.float32
comptime n = 4096
comptime width = simd_width_of[dtype]()


def gaussian_comp_val[w: Int](x: SIMD[dtype, w]) -> SIMD[dtype, w]:
    return gaussian(Compensated[dtype, w](x, 0)).value


def gaussian_comp_err[w: Int](x: SIMD[dtype, w]) -> SIMD[dtype, w]:
    return gaussian(Compensated[dtype, w](x, 0)).error


def main() raises:
    var xs = zeros[dtype, n]()
    for i in range(n):
        xs[i] = Scalar[dtype](i) * 0.001 - 2.0

    var precise_val = zeros[dtype, n]()
    var precise_err = zeros[dtype, n]()

    # 1. `SIMD` at native CPU width
    var ys = map_kernel[gaussian](xs)
    # 2. Exact derivative via Dual
    var dydx = map_deriv[gaussian](xs)[1].copy()
    # 3. Double-double precision via Compensated: two results per element, so
    #    this one drops to `map`, the primitive under the other two
    map[width=width, step=gaussian_comp_val](xs, precise_val)
    map[width=width, step=gaussian_comp_err](xs, precise_err)

    var max_err_plain = Float64(0)
    var max_err_comp = Float64(0)
    for i in range(n):
        var exact = exp(-(Float64(xs[i]) ** 2))
        max_err_plain = max(max_err_plain, abs(Float64(ys[i]) - exact))
        max_err_comp = max(
            max_err_comp,
            abs(Float64(precise_val[i]) + Float64(precise_err[i]) - exact),
        )
    print("max |plain f32 - f64 ref|   =", max_err_plain)
    print("max |compensated - f64 ref| =", max_err_comp)
```

For the GPU version of this exact program (including Metal-safe `Compensated.exp()`), see [Batched GPU solves and custom kernels](../examples/batched-gpu-solves.md#gpu-map-coarsening-binary-kernels-and-compensated-precision).

## Complex arithmetic and holomorphic derivatives

**Source:** [`examples/basic/complex.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/basic/complex.mojo)
**Run:** `pixi run example-complex`

Because `Complex[Inner]` is parameterized by `Inner: FloatLike`, `Complex[Float64]` gets complex-analytic `exp`, `ln`, `sin`, and `cos` automatically, and nesting `Complex[Dual[Float64]]` computes holomorphic derivatives $df/dz$ with zero specialized complex-autodiff code:

```mojo
from numax import Complex, Dual

comptime dtype = DType.float64
comptime CT = Complex[Scalar[dtype]]
comptime DCT = Complex[Dual[Scalar[dtype]]]


def main():
    var a = CT(Scalar[dtype].constant(3.0), Scalar[dtype].constant(4.0))
    var b = CT(Scalar[dtype].constant(1.0), Scalar[dtype].constant(-2.0))
    print("a * b      =", a * b)
    print("exp(a)     =", a.exp())
    print("exp(ln(a)) =", a.ln().exp())

    # Complex[Dual[Float64]]: d/dz [z^2] at z = 3 + 4i is 2z = 6 + 8i
    var re = Dual[Scalar[dtype]](
        Scalar[dtype].constant(3.0), Scalar[dtype].constant(1.0)
    )
    var im = Dual[Scalar[dtype]](
        Scalar[dtype].constant(4.0), Scalar[dtype].constant(0.0)
    )
    var z = DCT(re^, im^)
    var w = z * z
    print("z^2     =", w.re.value, "+", w.im.value, "i")
    print("d(z^2)/dz =", w.re.deriv, "+", w.im.deriv, "i")
```

## Multi-variable gradients and full Hessians

**Sources:** [`examples/basic/gradient.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/basic/gradient.mojo) and [`examples/basic/hessian.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/basic/hessian.mojo)
**Run:** `pixi run example-gradient` and `pixi run example-hessian`

`Gradient[Float64, n]` computes all $n$ partial derivatives of $f(x_0, \dots, x_{n-1})$ in one pass by seeding each input with `Gradient.variable(val, index)`.

Nesting `Gradient[Dual[Float64], n]` goes one order further without a single line of second-order code in either type. Seeding variable $i$ with `Dual(x_i, u_i)` for a direction vector $u$ makes `grad[i].deriv` return $(H u)_i = \sum_j H_{ij} u_j$:
- Setting $u = e_k$ reads off column $k$ of the full Hessian $H$.
- Setting an arbitrary direction $u$ computes the matrix-free Hessian-vector product $H u$ in a single pass.

```mojo
from numax import Dual, Gradient

comptime P = Float64
comptime DP = Dual[P]
comptime G = Gradient[DP, 2]


def seed(value: Float64, direction: Float64, index: Int) -> G:
    return G.variable(DP(P.constant(value), P.constant(direction)), index)


def main():
    # f(x, y) = x^2 * y + sin(x * y) at (2, 3)

    # Column 0 of the Hessian: u = (1, 0)
    var x0 = seed(2.0, 1.0, 0)
    var y0 = seed(3.0, 0.0, 1)
    var f0 = x0 * x0 * y0 + (x0 * y0).sin()

    # Column 1 of the Hessian: u = (0, 1)
    var x1 = seed(2.0, 0.0, 0)
    var y1 = seed(3.0, 1.0, 1)
    var f1 = x1 * x1 * y1 + (x1 * y1).sin()

    print("f        =", f0.value.value)
    print("df/dx    =", f0.grad[0].value)
    print("df/dy    =", f0.grad[1].value)
    print("d2f/dx2  =", f0.grad[0].deriv)
    print("d2f/dxdy =", f0.grad[1].deriv)
    print("d2f/dydx =", f1.grad[0].deriv)
    print("d2f/dy2  =", f1.grad[1].deriv)

    # Matrix-free Hessian-vector product H @ u for u = (0.6, -1.4) in one pass
    var xv = seed(2.0, 0.6, 0)
    var yv = seed(3.0, -1.4, 1)
    var fv = xv * xv * yv + (xv * yv).sin()
    print("(H @ u)  =", fv.grad[0].deriv, fv.grad[1].deriv)
```

Other useful nestings follow the same pattern: `Dual[Dual[P]]` yields scalar second derivatives $f''(x)$ (used internally by `root_scalar(..., method="halley")`), and `Dual[Compensated[f32, 1]]` differentiates in extended precision.

## Writing your own `FloatLike` kernel

Keep two rules in mind when authoring a generic `FloatLike` function:

1. Construct constants with `T.constant(...)` or `T.one()` rather than raw `Float64`.
2. Avoid per-lane `if` branches on `T` values. A `T` may hold a multi-lane SIMD vector whose lanes disagree on a branch. Use the branchless helpers in `numax.core.numeric` (`min_of`, `max_of`, `ge_indicator`, `blend`), which evaluate both sides and select arithmetically via `copysign`. Always clamp inputs before `ln` or `sqrt` so the unselected branch remains finite.

```mojo
from numax import Dual, FloatLike, f64
from numax.core.numeric import max_of

comptime P = Float64


def softplus_clamped[T: FloatLike](x: T) -> T:
    var z = max_of(x, T.constant(-20.0))
    return (T.one() + z.exp()).ln()


def main():
    var d = softplus_clamped(Dual[P].seed(0.5))
    print(d)
```

## Projecting conformers back to `Tensor`

A `Tensor` is monomorphic in a hardware `DType` (`f32`, `f64`, etc.), so it cannot store a `Dual` or `Gradient` struct per element. `to_tensor` projects each conformer field into its own `Tensor`:

- `Array[Float64, n]` lowers to one `Tensor`.
- `Array[Dual[Float64], n]` lowers to a `(value, deriv)` pair of `Tensor`s.
- `Array[Gradient[Float64, k], n]` lowers to a value `Tensor` plus its partial-derivative `Tensor`s.

## Tier 1 vs Tier 2

Every module docstring in νMAX declares its execution tier so you never have to audit an implementation before launching it on a GPU.

| Property | Tier 1 (`FloatLike`-generic) | Tier 2 (`SIMD`-only, host-orchestrated) |
|---|---|---|
| Iteration count | Fixed at compile time | May loop to a convergence tolerance |
| Data-dependent branching | None per lane (arithmetic blends only) | Permitted |
| GPU thread launchable | Yes, unmodified inside `map` / `map_blocks` | No (though `Tensor` routines still call MAX GPU kernels) |
| Conformer support | All 7 conformers and their nestings | `SIMD` / hardware `DType` only |
| Examples | `special.*`, `Array`-tier `cholesky`/`eigh`/`qr`/`rk4`, `newton` | `quad`, `solve_ivp`, `minimize`, `sorting`, `Tensor`-tier `linalg` |

Tier 1 never calls Tier 2. Where both styles are useful, νMAX provides siblings and cross-references them in their docstrings, such as fixed-iteration `newton` alongside converge-to-tolerance `newton_tol`.

## Honest limits of `Interval`, `Gradient`, and `Array`

- **`Gradient` is forward-mode AD.** Its cost grows with the number of input variables. `grad`, `value_and_grad`, `jacobian`, `hvp` and `hessian` avoid that: the compiler records the kernel, differentiates it in reverse and unrolls the result. They run at `Gradient` only when the derivative takes more than 512 operations, or when the kernel takes `sin`, `cos` or `erfc` of a literal.
- **`Interval` enclosures depend on expression structure.** Monotone kernels (`erf`, `exp`) enclose tightly; polynomials (`j0`) suffer from the dependency problem and tighten quadratically under subdivision; alternating rational sums like Lanczos `gamma` can wrap zero and return `[nan, nan]`. See [Interval enclosures and exact Decimal arithmetic](../guides/special-functions-and-precision.md#interval-enclosures-and-exact-decimal-arithmetic).
- **Compile-time unrolling caps `Array` size.** Register-tier `Array[T, n]` routines unroll in $n$. Past $n = 64$, compile time dominates and routines stop with a compile-time error pointing to the `Tensor` tier.
