---
title: Optimization and root finding
section: Use-Case Guides
order: 2
summary: Unconstrained and constrained minimization, LP/MILP, assignment, GPU-batched global optimization, least squares, and exact-AD solvers with full examples.
---

# Optimization and root finding

`numax.optimize` mirrors `scipy.optimize` across both tiers: the `Tensor` tier handles large parameter vectors, linear and nonlinear constraints, LP/MILP, and GPU-batched global search, while the `Array` tier differentiates `FloatLike` objectives automatically with `Dual` and `Gradient` so you never supply finite-difference Jacobians.

## Selecting an optimizer

| Problem class | Entry point | Methods / options |
|---|---|---|
| Smooth unconstrained (small $n$, automatic gradient) | `minimize[n, f](x0)` (`Array` tier) | `bfgs`, `cg`, `nelder-mead` (exact gradient via `Gradient`) |
| Smooth unconstrained (large $n$, explicit `jac`) | `minimize[f=f, jac=jac](x0)` (`Tensor` tier) | `bfgs`, `l-bfgs`, `cg`, `powell` |
| Box-constrained smooth | `minimize[...](x0, lower, upper)` or `Bounds(lb, ub)` | Projected-gradient `l-bfgs` (`L-BFGS-B` equivalent) |
| General linear/nonlinear constraints | `minimize[...](x0, constraints=...)` | `slsqp` (with `LinearConstraint`, `NonlinearConstraint`) or derivative-free `cobyla` |
| Linear programming | `linprog(c, ...)` | Homogeneous self-dual interior point (normal matrix factored on device) |
| Mixed-integer linear programming | `milp(c, integrality, ...)` | Branch-and-bound over `linprog` |
| Bipartite assignment | `linear_sum_assignment(cost)` | Rectangular Jonker-Volgenant Hungarian algorithm |
| Global non-convex optimization | `differential_evolution`, `differential_evolution_batched`, `dual_annealing` | `differential_evolution_batched` evaluates candidate populations on GPU |
| Scalar 1-D minimization | `minimize_scalar[f]()` | `brent`, `golden`, `bounded` |
| Scalar root finding | `root_scalar[f](bracket=(a, b))`, `newton`, `halley`, `bisection` | Fixed-iteration `newton`/`halley`/`bisection` are Tier 1 (GPU-launchable) |
| Nonlinear systems $F(x) = 0$ | `root[n, f](x0)` or `root[f=f, jac=jac](x0)` | `newton`, `lm` (Levenberg-Marquardt) |
| Nonlinear least squares and curve fitting | `least_squares`, `curve_fit` | Exact Jacobian via `Gradient` on `Array` tier; damped normal equations |
| Linear least squares with bounds | `nnls(A, b)`, `lsq_linear(A, b, lo, hi)` | Active-set box-constrained QP |

## Exact gradients vs finite differences

**Source:** [`examples/advanced/optimize.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/advanced/optimize.mojo)
**Run:** `pixi run example-optimize`

A central difference $\frac{f(x+h) - f(x-h)}{2h}$ balances $O(h^2)$ truncation error against $O(\varepsilon / h)$ cancellation error, producing a U-shaped error curve whose floor sits near $\varepsilon^{2/3} \approx 5 \times 10^{-11}$ in `float64`. Writing your objective once against `FloatLike` eliminates both error terms: `bfgs` instantiates your objective at `Plain` during line searches and at `Gradient[Plain, n]` when it needs all $n$ partials simultaneously.

The complete example below evaluates the Rosenbrock banana function $f(x, y) = (1 - x)^2 + 100(y - x^2)^2$ at `Plain`, `Dual`, and `Gradient`, compares Tier 1 `newton`, Tier 2 `newton_tol`, and `brentq` on $\cos x - x = 0$, minimizes Rosenbrock from $(-1.2, 1.0)$ with `bfgs`, and sweeps 12 step sizes $h = 10^{-1}, \dots, 10^{-12}$ to measure central differences directly against exact AD:

```mojo
from std.collections import Array

from numax import Dual, FloatLike, Gradient, Plain
from numax.optimize import bfgs, brentq, newton, newton_tol

comptime P = Plain[DType.float64, 1]
comptime G = Gradient[P, 2]


def cos_minus_x[U: FloatLike](x: U) -> U:
    return x.cos() - x


def rosenbrock[U: FloatLike](v: Array[U, 2]) -> U:
    var a = U.one() - v[0]
    var b = v[1] - (v[0] * v[0])
    return a * a + U.constant(100.0) * b * b


def value_at(x: Float64, y: Float64) -> Float64:
    var v = Array[P, 2](fill=P.constant(0.0))
    v[0] = P.constant(x)
    v[1] = P.constant(y)
    return Float64(rosenbrock[P](v^).v)


def main() raises:
    # 1. Exact gradient at (0.5, 0.5) where analytic grad = (-51.0, 50.0)
    var gv = Array[G, 2](fill=G.constant(0.0))
    gv[0] = G.variable(0.5, 0)
    gv[1] = G.variable(0.5, 1)
    var g = rosenbrock[G](gv^)
    print("Gradient [df/dx, df/dy] =", g.grad[0], g.grad[1])

    # 2. Tier 1 fixed-iteration Newton (GPU-safe) vs Tier 2 newton_tol vs bracketed brentq
    var t1 = newton[P, cos_minus_x](P.constant(0.5))
    var t2 = newton_tol[cos_minus_x](0.5)
    var br = brentq[cos_minus_x](0.0, 2.0)
    print("newton (Tier 1) =", t1, " newton_tol =", t2.x, " brentq =", br.x)

    # 3. BFGS on Rosenbrock from classic (-1.2, 1.0) -> (1.0, 1.0), no jac= supplied
    var start = Array[Float64, 2](fill=0.0)
    start[0] = -1.2
    start[1] = 1.0
    var minimized = bfgs[2, rosenbrock](start)
    print("BFGS x =", minimized.x[0], minimized.x[1], "iters =", minimized.iterations)

    # 4. Sweep central-difference step sizes h = 1e-1 .. 1e-12 vs exact AD
    comptime analytic = -51.0
    var best_err = 1e30
    var h = 1e-1
    for _ in range(12):
        var fd = (value_at(0.5 + h, 0.5) - value_at(0.5 - h, 0.5)) / (2.0 * h)
        best_err = min(best_err, abs(fd - analytic))
        h /= 10.0
    print("best finite-difference error:", best_err)
    print("forward-mode AD error       :", abs(Float64(g.grad[0].v) - analytic))
```

## SciPy-style entry points and method selection

**Source:** [`examples/intermediate/scipy_surface.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/intermediate/scipy_surface.mojo)
**Run:** `pixi run example-scipy-surface`

The SciPy dispatcher names (`minimize`, `minimize_scalar`, `root_scalar`, `root`, `nnls`) take the same `method=` strings you already use in Python, with `halley` automatically reading both $f'$ and $f''$ off `Dual[Dual[Plain]]`:

```mojo
from std.collections import Array
from max.gpu.host import DeviceContext
from numax import FloatLike
from numax.core.tensor import Static
from numax.optimize import minimize, minimize_scalar, nnls, root, root_scalar


def rosenbrock[U: FloatLike](v: Array[U, 2]) -> U:
    var a = U.one() - v[0]
    var b = v[1] - (v[0] * v[0])
    return a * a + U.constant(100.0) * b * b


def shifted_parabola[U: FloatLike](x: U) -> U:
    var d = x - U.constant(3.0)
    return d * d + U.constant(2.0)


def cos_minus_x[U: FloatLike](x: U) -> U:
    return x.cos() - x


def circle_and_line[U: FloatLike](v: Array[U, 2]) -> Array[U, 2]:
    """x^2 + y^2 = 4, x = y -> root at (sqrt(2), sqrt(2))."""
    var out = Array[U, 2](fill=U.constant(0.0))
    out[0] = v[0] * v[0] + v[1] * v[1] - U.constant(4.0)
    out[1] = v[0] - v[1]
    return out^


def main() raises:
    var x0 = Array[Float64, 2](fill=0.0)
    x0[0] = -1.2
    x0[1] = 1.0
    print("bfgs       :", minimize[2, rosenbrock](x0).iterations, "iters")
    print("cg         :", minimize[2, rosenbrock, method="cg"](x0).iterations, "iters")
    print("nelder-mead:", minimize[2, rosenbrock, method="nelder-mead"](x0).iterations, "iters")

    # 1-D minimization: unbounded vs bounded to [-1, 1]
    print("minimize_scalar()       :", minimize_scalar[shifted_parabola]().x)
    print("minimize_scalar(bounded):", minimize_scalar[shifted_parabola, method="bounded"](bounds=(-1.0, 1.0)).x)

    # 1-D root finding: bracketed brentq vs cubic-order halley via Dual[Dual]
    print("root_scalar(brentq):", root_scalar[cos_minus_x](bracket=(0.0, 2.0)).x)
    print("root_scalar(halley):", root_scalar[cos_minus_x, method="halley"](x0=0.5).x)

    # Nonlinear system F(x) = 0 with Levenberg-Marquardt
    var v0 = Array[Float64, 2](fill=0.0)
    v0[0] = 1.0
    v0[1] = 3.0
    var sol = root[2, circle_and_line](v0^)
    print("root(lm):", sol.x[0], sol.x[1], "cost =", sol.f_x)

    # Non-negative linear least squares: min ||Ax - b||_2 s.t. x >= 0
    var ctx = DeviceContext.cpu()
    var A = Static[DType.float64, 5, 3](
        [1.0, 2.0, 0.5, 2.0, 1.0, 1.0, 0.5, 1.0, 3.0, 1.0, 0.0, 2.0, 0.0, 1.0, 0.0], ctx
    )
    var b = Static[DType.float64, 5]([1.0, 2.0, -1.0, 0.5, 3.0], ctx)
    var constrained = nnls(A, b)
    print("nnls x:", constrained.x, "residual:", constrained.residual_norm)
```

## One production plan, three ways: LP, MILP, and SLSQP

**Source:** [`examples/intermediate/constrained_optimization.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/intermediate/constrained_optimization.mojo)
**Run:** `pixi run example-constrained-optimization`

When your problem involves resource limits, integer quantities, or nonlinear constraints on `Tensor` variables, `linprog`, `milp`, and `minimize(method="slsqp")` solve the full hierarchy cleanly.

Consider allocating production quantities $x = (x_1, x_2, x_3) \ge 0$ across three products with per-unit profits $(5, 4, 3)$ under two resource capacities ($3x_1 + 2x_2 + 4x_3 \le 10$ and $2x_1 + 5x_2 + x_3 \le 9$):

1. **`linprog`** solves the continuous LP relaxation (fractional quantities, reporting slack on each constraint).
2. **`milp`** restricts $x \in \mathbb{Z}_{\ge 0}^3$ via branch-and-bound with `LinearConstraint`, reporting `mip_node_count` and `mip_gap`.
3. **`minimize(..., method="slsqp")`** maximizes diminishing returns $\sum_i w_i (\sqrt{1 + x_i} - 1)$ subject to a quadratic budget constraint $x^T x \le 4$ via `NonlinearConstraint` and `Bounds`.

```mojo
from std.math import inf, sqrt
from max.gpu.host import DeviceContext
from numax.core.tensor import Static
from numax.optimize import (
    Bounds, LinearConstraint, NonlinearConstraint, linprog, milp, minimize,
)

comptime dtype = DType.float64
comptime INF = inf[DType.float64]()


def profit() raises -> Static[dtype, 3]:
    return Static[dtype, 3]([-5.0, -4.0, -3.0])  # negated: solvers minimize


def usage() raises -> Static[dtype, 2, 3]:
    return Static[dtype, 2, 3]([3.0, 2.0, 4.0, 2.0, 5.0, 1.0])


def capacity() raises -> Static[dtype, 2]:
    return Static[dtype, 2]([10.0, 9.0])


def returns(p: Static[dtype, 3], ctx: DeviceContext.Unknown) raises -> Scalar[dtype]:
    var v = p.to_host()
    var weights: List[Float64] = [5.0, 4.0, 3.0]
    var total = Scalar[dtype](0)
    for i in range(3):
        total -= Scalar[dtype](weights[i]) * (sqrt(1 + v[i]) - 1)
    return total


def returns_grad(p: Static[dtype, 3], ctx: DeviceContext.Unknown) raises -> Static[dtype, 3]:
    var v = p.to_host()
    var weights: List[Float64] = [5.0, 4.0, 3.0]
    var g = List[Scalar[dtype]](capacity=3)
    for i in range(3):
        g.append(-Scalar[dtype](weights[i]) / (2 * sqrt(1 + v[i])))
    return Static[dtype, 3](g^, ctx)


def budget(p: Static[dtype, 3], ctx: DeviceContext.Unknown) raises -> Static[dtype, 1]:
    var v = p.to_host()
    return Static[dtype, 1]([v[0] * v[0] + v[1] * v[1] + v[2] * v[2]], ctx)


def budget_jac(p: Static[dtype, 3], ctx: DeviceContext.Unknown) raises -> Static[dtype, 1, 3]:
    var v = p.to_host()
    return Static[dtype, 1, 3]([2 * v[0], 2 * v[1], 2 * v[2]], ctx)


def main() raises:
    # 1. Continuous LP
    var lp = linprog(profit(), usage(), capacity())
    print("linprog:", lp.message, "x =", lp.x, "profit =", -lp.fun)

    # 2. Integer MILP
    var lo = Static[dtype, 2]([-INF, -INF])
    var ip = milp(
        profit(),
        integrality=[1],
        constraints=[LinearConstraint(usage(), lo, capacity())],
    )
    print("milp:", ip.message, "x =", ip.x, "profit =", -ip.fun, "nodes =", ip.mip_node_count)

    # 3. Nonlinear diminishing returns under quadratic budget x^T x <= 4
    var x0 = Static[dtype, 3]([0.1, 0.1, 0.1])
    var nl = minimize[f=returns, jac=returns_grad](
        x0,
        NonlinearConstraint[dtype, 3, 1, budget, budget_jac](-INF, 4.0),
        bounds=Bounds(0.0, INF),
    )
    var xn = nl.x.to_host()
    print("slsqp converged:", nl.converged, "x =", nl.x, "budget used =", xn[0]**2 + xn[1]**2 + xn[2]**2)
```

## Global optimization and practical tips

- **Global multimodal search:** use `differential_evolution` on CPU, `differential_evolution_batched` to evaluate whole generations on GPU, or `dual_annealing` for simulated annealing paired with local polishing.
- **Large unconstrained `Tensor` problems:** prefer `method="l-bfgs"` over `bfgs` so memory scales as $O(mn)$ instead of storing a dense $n \times n$ inverse Hessian. Use `method="powell"` or `method="cobyla"` when derivatives are unavailable.
- **Inspect `residual_norm` on `root`:** a nonlinear system with no real root can terminate when $\|F(x)\|$ stops shrinking, so always check both `res.converged` and `res.residual_norm`.
- **In-thread GPU root finding:** use Tier 1 fixed-iteration `newton`, `halley`, or `bisection` inside `map[gpu=True]` (see the 256-thread Newton inversion in [Quantum harmonic oscillator on CPU and GPU](../examples/quantum-well.md)).
