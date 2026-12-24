---
title: Integration and differential equations
section: Use-Case Guides
order: 3
summary: Sampled quadrature, adaptive 1-D/2-D/3-D integration, differentiating through integrals, stiff and non-stiff ODEs, BVPs, and GPU ODE ensembles with exact sensitivities.
---

# Integration and differential equations

`numax.integrate` covers numerical quadrature (both sampled data and callable functions), adaptive initial-value ODE solvers from explicit `RK45` to implicit `Radau` and `BDF`, two-point boundary value problems (`solve_bvp`), and Tier 1 fixed-step integrators that differentiate with `Dual` inside GPU threads.

## Quadrature: sampled data vs callable functions

| Input | Function | Properties |
|---|---|---|
| Sampled values in a `Tensor` | `trapezoid(y, dx=...)`, `simpson`, `cumulative_trapezoid`, `cumulative_simpson`, `romb` | Mirrors SciPy's sampled integration API |
| Callable function, adaptive 1-D | `quad[f](a, b)`, `quad_vec` | Adaptive Gauss-Kronrod on host (`Float64`); returns `(value, error)` |
| Callable function, 2-D and 3-D | `dblquad`, `tplquad` | Supports variable inner integration limits $g(x), h(x)$ |
| Callable `FloatLike` kernel, fixed nodes | `gauss_legendre[f=..., n=...](a, b)`, `fixed_quad` | Tier 1: GPU-launchable and differentiable with `Dual` |

## Quadrature and differentiating through an integral

**Source:** [`examples/intermediate/quadrature.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/intermediate/quadrature.mojo)
**Run:** `pixi run example-quadrature`

Gauss-Legendre quadrature nodes in νMAX are themselves computed at compile time by running νMAX's own Newton solver through `Dual` on `numax.special.legendre_p`. And because `gauss_legendre` is written against `FloatLike`, calling it at `Dual[Float64]` differentiates right through the integral with no Leibniz rule written by hand:

$$F(b) = \int_0^b e^{-t^2}\,dt \implies F'(b) = e^{-b^2}$$

The example below compares 8-point Gauss-Legendre against 64-point Simpson and Trapezoid rules on $\int_0^\pi \sin(x)\,dx = 2$, differentiates $F(b)$ at $b = 1.25$ via `Dual`, and evaluates the orthogonal polynomial families ($P_5, H_5, L_5, T_5$):

```mojo
from std.math import cos as cos_f64
from std.math import exp as exp_f64

from numax import (
    Dual, FloatLike,
    chebyshev_t, hermite_h, laguerre_l, legendre_p,
)
from numax.integrate import gauss_legendre, simpson, trapezoid
from numax.optimize import newton

comptime P = Float64
comptime D = Dual[P]


def cos_minus_x[U: FloatLike](x: U) -> U:
    return x.cos() - x


def bell[U: FloatLike](x: U) -> U:
    return (-(x * x)).exp()


def sine[U: FloatLike](x: U) -> U:
    return x.sin()


def main() raises:
    # 1. Derivative-free Newton root of cos(x) - x (Dottie number)
    var dottie = newton[f=cos_minus_x](P.constant(1.0))
    print("root of cos(x) - x =", dottie)

    # 2. 8-point Gauss-Legendre vs 64-point Simpson and Trapezoid on int_0^pi sin(x) dx = 2
    var pi = 3.141592653589793
    var g8 = Float64(gauss_legendre[f=sine, n=8](P.constant(0.0), P.constant(pi)))
    var s64 = Float64(simpson[f=sine, num_panels=32](P.constant(0.0), P.constant(pi)))
    var t64 = Float64(trapezoid[f=sine, num_intervals=64](P.constant(0.0), P.constant(pi)))
    print("gauss-legendre (8 pts)  err =", abs(g8 - 2.0))
    print("simpson        (64 pts) err =", abs(s64 - 2.0))
    print("trapezoid      (64 pts) err =", abs(t64 - 2.0))

    # 3. Differentiating through the integral: F(b) = int_0^b exp(-t^2) dt
    var b = 1.25
    var seeded = gauss_legendre[f=bell, n=16](
        D.constant(0.0), D(P.constant(b), P.constant(1.0))
    )
    print("F(b)      =", seeded.value)
    print("F'(b)     =", seeded.deriv)
    print("exp(-b^2) =", exp_f64(-b * b))

    # 4. Orthogonal polynomials at x = 0.6 and Chebyshev identity T_5(cos theta) = cos(5 theta)
    var x = P.constant(0.6)
    print("P_5, H_5, L_5, T_5 =", legendre_p(5, x), hermite_h(5, x), laguerre_l(5, x), chebyshev_t(5, x))
    print("T_5(cos 0.9) =", chebyshev_t(5, P.constant(cos_f64(0.9))), "vs cos(4.5) =", cos_f64(4.5))
```

## Choosing an ODE solver

![ODE solver decision tree](../diagrams/ode-solver-decision.excalidraw.svg)

- **Non-stiff IVPs (`solve_ivp`, `RK45`, `dopri5`):** adaptive Dormand-Prince step control with dense output interpolation (`DenseOutput`) so you can sample $y(t)$ at arbitrary times without forcing tiny steps.
- **Stiff IVPs (`solve_ivp_radau`, `solve_ivp_bdf`, `solve_ivp_stiff`):** implicit stepping keeps step size governed by accuracy instead of the fastest decaying eigenvalue. `Radau` is A-stable and L-stable at order 5; `BDF` adapts order from 1 to 5 and supports dense output.
- **Boundary value problems (`solve_bvp`):** solves two-point BVPs $y'(x) = f(x, y)$ with boundary conditions $bc(y(a), y(b)) = 0$ via collocation and runtime-order LU factorization.

```mojo
from max.gpu.host import DeviceContext
from numax.core.tensor import Static
from numax.integrate import solve_ivp

comptime dtype = DType.float64


def oscillator(
    t: Scalar[dtype], y: Static[dtype, 2], ctx: DeviceContext.Unknown
) raises -> Static[dtype, 2]:
    """The system y'' = -y, written as y0' = y1, y1' = -y0."""
    var h = y.to_host()
    return Static[dtype, 2]([h[1], -h[0]], ctx)


def main() raises:
    var ctx = DeviceContext.cpu()
    var y0 = Static[dtype, 2]([1.0, 0.0], ctx)
    var res = solve_ivp[f=oscillator](0.0, y0, 3.0, rtol=1e-8, atol=1e-10)
    print("converged:", res.converged, "y(3.0) =", res.y, "(exact cos 3 =", -0.9899924966, ")")
```

## GPU ODE ensembles with exact sensitivities

**Source:** [`examples/advanced/ode.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/advanced/ode.mojo)
**Run:** `pixi run example-ode` (requires a Metal or CUDA GPU)

Because fixed-step `rk4` is Tier 1 (fixed step count, no data-dependent branching), an entire trajectory integration fits inside a `map` kernel body: on CPU each SIMD lane integrates an independent trajectory, and on GPU each thread integrates one trajectory to completion.

Evaluating the same `rk4` kernel at `Dual[SIMD[f32, w]]` returns the trajectory sensitivity $\partial y(T)/\partial y_0$ alongside the state. For Newton cooling toward a drifting ambient temperature,

$$\frac{dy}{dt} = -1.5\bigl(y - \sin(t)\bigr)$$

the equation is linear in $y$, so the exact sensitivity is $\partial y(1)/\partial y_0 = e^{-1.5} \approx 0.22313$ for every initial condition $y_0 \in [-2, 2]$, a closed form `rk4` was never told about:

```mojo
from max.gpu.host import DeviceContext
from std.math import exp as exp_f64

from numax import Dual, FloatLike, Static
from numax.integrate import rk4
from numax.core.functional import map

comptime dtype = DType.float32
comptime n = 1024
comptime num_steps = 64
comptime t_final = 1.0


def cooling[U: FloatLike](t: U, y: U) -> U:
    return -(U.constant(1.5) * (y - t.sin()))


def trajectory_step[w: Int](y0: SIMD[dtype, w]) -> SIMD[dtype, w]:
    comptime P = SIMD[dtype, w]
    return rk4[f=cooling, num_steps=num_steps](
        P.constant(0.0), P(y0), P.constant(t_final)
    )


def sensitivity_step[w: Int](y0: SIMD[dtype, w]) -> SIMD[dtype, w]:
    """The sensitivity dy(t_final)/dy0 from the same integrator by swapping SIMD for Dual."""
    comptime P = SIMD[dtype, w]
    comptime D = Dual[P]
    return rk4[f=cooling, num_steps=num_steps](
        D.constant(0.0), D(P(y0), P.constant(1.0)), D.constant(t_final)
    ).deriv


def main() raises:
    var ctx = DeviceContext()
    comptime Ensemble = Static[dtype, n]

    var host_y0 = List[Scalar[dtype]](capacity=n)
    for i in range(n):
        host_y0.append(Scalar[dtype](i) * (4.0 / Scalar[dtype](n)) - 2.0)

    var y0 = Ensemble(host_y0.copy(), ctx)
    var yt = Ensemble(ctx)
    var dydy0 = Ensemble(ctx)

    comptime block_size = 256
    comptime num_blocks = (n + block_size - 1) // block_size
    ctx.enqueue_function[map[LayoutType=Ensemble.LayoutType, step=trajectory_step, gpu=True]](
        y0, yt, grid_dim=num_blocks, block_dim=block_size
    )
    ctx.enqueue_function[map[LayoutType=Ensemble.LayoutType, step=sensitivity_step, gpu=True]](
        y0, dydy0, grid_dim=num_blocks, block_dim=block_size
    )
    ctx.synchronize()

    # Compare against CPU native SIMD
    var cpu = DeviceContext.cpu()
    var cpu_in = Ensemble(host_y0.copy(), cpu)
    var cpu_out = Ensemble(cpu)
    map[step=trajectory_step](cpu_in, cpu_out)

    print("GPU dy(1)/dy0 =", dydy0.to_host()[0], "exact exp(-1.5) =", exp_f64(-1.5))
```

## Monte Carlo ODE ensembles with bit-identical CPU and GPU RNG

**Source:** [`examples/intermediate/random_ensemble.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/intermediate/random_ensemble.mojo)
**Run:** `pixi run example-random-ensemble` (requires a Metal or CUDA GPU)

For Monte Carlo ensembles rather than fixed grids, `Generator(seed=2026).uniform[dtype, n, gpu=True](-2, 2, ctx=gpu)` fills initial conditions directly on the GPU using counter-based Philox RNG (one independent thread per sample), producing bit-for-bit identical draws to `Generator(seed=2026).uniform[dtype, n](-2, 2, ctx=cpu)` on the host:

```mojo
from max.gpu.host import DeviceContext
from numax import Static
from numax.core.numeric import FloatLike
from numax.integrate import rk4
from numax.stats import Generator
from numax.core.functional import map

comptime dtype = DType.float32
comptime n = 4096


def cooling[U: FloatLike](t: U, y: U) -> U:
    return -(U.constant(1.5) * (y - t.sin()))


def trajectory_step[w: Int](y0: SIMD[dtype, w]) -> SIMD[dtype, w]:
    comptime P = SIMD[dtype, w]
    return rk4[f=cooling, num_steps=32](P.constant(0.0), P(y0), P.constant(1.0))


def main() raises:
    comptime Ensemble = Static[dtype, n]
    var cpu = DeviceContext.cpu()
    var gpu = DeviceContext()

    # Identical Philox stream drawn on CPU and directly on GPU
    var cpu_rng = Generator(seed=2026)
    var gpu_rng = Generator(seed=2026)
    var y0_cpu = cpu_rng.uniform[dtype, n](-2, 2, ctx=cpu)
    var y0_gpu = gpu_rng.uniform[dtype, n, gpu=True](-2, 2, ctx=gpu)

    var yt_cpu = Ensemble(cpu)
    var yt_gpu = Ensemble(gpu)
    map[step=trajectory_step](y0_cpu, yt_cpu)
    gpu.enqueue_function[map[LayoutType=Ensemble.LayoutType, step=trajectory_step, gpu=True]](
        y0_gpu, yt_gpu, grid_dim=n // 256, block_dim=256
    )
    gpu.synchronize()

    # Verify all 4096 initial conditions match bit-for-bit across host and device
    var h_cpu = y0_cpu.to_host()
    var h_gpu = y0_gpu.to_host()
    var matches = 0
    for i in range(n):
        if h_cpu[i] == h_gpu[i]:
            matches += 1
    print("bit-identical initial conditions:", matches, "of", n)
```
