---
title: "5. Optimization, integrals and ODEs"
section: Tutorial
order: 5
summary: Minimize, fit and find roots with exact derivatives, integrate to a tolerance, and solve stiff, non-stiff and boundary value problems.
---

# Optimization, integrals and ODEs

## Minimizing and root finding

These routines take a `FloatLike` function and differentiate it themselves, so there is no `jac=` argument to write or get wrong.

```mojo
from numax.optimize import root_scalar
from numax.prelude import *


def rosenbrock[T: FloatLike](v: Array[T, 2]) -> T:
    var a = T.one() - v[0]
    var b = v[1] - v[0] * v[0]
    return a * a + T.constant(100.0) * b * b


def gap[T: FloatLike](x: T) -> T:
    return x.cos() - x


def main() raises:
    var start: Array[Float64, 2] = [-1.2, 1.0]
    var best = minimize[2, rosenbrock](start)
    print("minimum at", best.x[0], best.x[1], "after", best.iterations)

    print("bracketed:", root_scalar[gap](bracket=(0.0, 2.0)).x)
    print("halley:   ", root_scalar[gap, method="halley"](x0=0.5).x)
```

```text
minimum at 0.9999999999994507 0.9999999999989695 after 35
bracketed: 0.7390851332151607
halley:    0.7390851332151607
```

`minimize` uses BFGS here. `method="cg"` needs less memory for many variables, and `method="nelder-mead"` uses no derivatives, for functions that have none.

## Fitting a model

`curve_fit` needs only the model.

```mojo
from numax.prelude import *


def decay[T: FloatLike](t: T, p: Array[T, 2]) -> T:
    return p[0] * (-(p[1] * t)).exp()


def main() raises:
    var t: Array[Float64, 6] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
    var y = Array[Float64, 6](fill=0.0)
    var truth: Array[Float64, 2] = [2.5, 0.75]
    for i in range(6):
        y[i] = decay(t[i], truth)

    var guess: Array[Float64, 2] = [1.0, 1.0]
    var fit = curve_fit[2, 6, decay](t, y, guess)
    print("amplitude:", fit.x[0], " rate:", fit.x[1])
    print("converged:", fit.converged, "in", fit.iterations)
```

```text
amplitude: 2.4999999999974714  rate: 0.7499999999979597
converged: True in 6
```

## Constraints, integers and many minima

Linear programs, integer variables and global search live in the same package.

```mojo
from std.math import cos, pi
from numax.optimize import differential_evolution, linprog, milp
from numax.prelude import *


def bumpy(x: List[Float64]) -> Float64:
    """Rastrigin's function: a grid of local minima, the lowest at zero."""
    var total = 10.0 * Float64(len(x))
    for v in x:
        total += v * v - 10.0 * cos(2.0 * pi * v)
    return total


def main() raises:
    # Maximize 5a + 4b + 3c within two resource limits; solvers minimize.
    var cost = Static[f64, 3]([-5.0, -4.0, -3.0])
    var usage = Static[f64, 2, 3]([3.0, 2.0, 4.0, 2.0, 5.0, 1.0])
    var limit = Static[f64, 2]([10.0, 9.0])
    var plan = linprog(cost, usage, limit)
    print("best plan:", plan.x, " profit:", -plan.fun)

    var found = differential_evolution[bumpy]([-5.0, -5.0], [5.0, 5.0], seed=1)
    print("global minimum:", found.f_x < 1e-6)
```

```text
best plan: [2.9091, 0.6364, 0.0]  profit: 17.090909090905363
global minimum: True
```

`milp` adds `integrality=[1]` to require whole numbers. `minimize` also takes nonlinear constraints and bounds. Both are shown in the [optimization guide](../guides/optimization.md).

## Integrals

`quad` subdivides until it meets a tolerance and reports its error estimate. `gauss_legendre` uses a fixed number of points, which makes it usable inside a GPU kernel and lets you differentiate through it.

```mojo
from numax.integrate import gauss_legendre
from numax.prelude import *


def bell[T: FloatLike](x: T) -> T:
    return (-(x * x)).exp()


def area[T: FloatLike](b: T) -> T:
    return gauss_legendre[f=bell, n=16](T.constant(0.0), b)


def main() raises:
    var whole = quad[bell](-6.0, 6.0)
    print("quad:", whole.value, " sqrt(pi):", 3.141592653589793**0.5)

    # The derivative of an integral in its upper limit is the integrand.
    print("d/db:", deriv[area](1.25), " bell(1.25):", bell(1.25))
```

```text
quad: 1.7724538509055157  sqrt(pi): 1.772453850905516
d/db: 0.20961138715109773  bell(1.25): 0.20961138715109784
```

## Differential equations

`solve_ivp` on a tensor uses an adaptive explicit method. A right-hand side receives the time, the state and the device the state is on.

```mojo
from max.gpu.host import DeviceContext
from numax.prelude import *


def spring(
    t: Float64, y: Static[f64, 2], ctx: DeviceContext.Unknown
) raises -> Static[f64, 2]:
    """The equation y'' = -y as a first-order system."""
    var v = y.to_host()
    return Static[f64, 2]([v[1], -v[0]], ctx)


def main() raises:
    var start = Static[f64, 2]([1.0, 0.0])
    var end = solve_ivp[f=spring](0.0, start, 3.0, rtol=1e-8, atol=1e-10)
    print("y(3):", end.y, " converged:", end.converged)
```

```text
y(3): [-0.99, -0.1411]  converged: True
```

Some systems have a fast part that dies out at once and a slow part you care about. An explicit method must then take tiny steps throughout. Those are called stiff, and the `Radau` and `BDF` methods are for them.

```mojo
from numax.integrate import solve_ivp


def robertson(t: Float64, y: List[Float64]) -> List[Float64]:
    """Three reactions whose rates differ by nine orders of magnitude."""
    var slow = 0.04 * y[0]
    var back = 1e4 * y[1] * y[2]
    var fast = 3e7 * y[1] * y[1]
    return [-slow + back, slow - back - fast, fast]


def main() raises:
    var r = solve_ivp[robertson](0.0, [1.0, 0.0, 0.0], 40.0, method="BDF")
    print("reached t = 40:", r.success, "in", r.accepted, "steps")
    var last = r.t.size() - 1  # one column per time
    print(r.y[0, last], r.y[1, last], r.y[2, last])
```

```text
reached t = 40: True in 116 steps
0.7158285355648768 9.185591774777394e-06 0.28416227884336226
```

![Choosing an ODE solver: batched or sensitivity solves, then stiffness](../diagrams/ode-solver-decision.excalidraw.svg)

For an initial value problem, the first question is whether you need one solve per GPU thread or `Dual` sensitivities. If not, stiffness decides. `method="Radau"` and `method="BDF"` call the `solve_ivp_radau` and `solve_ivp_bdf` shown in the diagram.

## Conditions at both ends

`solve_bvp` handles equations whose conditions sit at two points. You give it a starting mesh and it adds points where the tolerance needs them. The example is $y'' = -y$ with $y(0) = 0$ and $y(\pi/2) = 1$, whose solution is $\sin x$.

```mojo
from max.gpu.host import DeviceContext
from numax.integrate import solve_bvp
from numax.prelude import *


def rhs(
    x: Dynamic[f64, 1], y: Dynamic[f64, 2], ctx: DeviceContext.Unknown
) raises -> Dynamic[f64, 2]:
    var m = y.dim_at(1)
    var v = y.to_host()
    var out = zeros_dyn[f64, 2](2, m)
    for j in range(m):
        out[0, j] = v[m + j]
        out[1, j] = -v[j]
    return out^


def ends(
    ya: Dynamic[f64, 1], yb: Dynamic[f64, 1], ctx: DeviceContext.Unknown
) raises -> Dynamic[f64, 1]:
    var out = zeros_dyn[f64, 1](2)
    out[0] = ya[0]
    out[1] = yb[0] - 1.0
    return out^


def main() raises:
    var mesh = linspace[5, f64](0.0, 1.5707963267948966).as_dynamic()
    var r = solve_bvp[fun=rhs, bc=ends](mesh, zeros_dyn[f64, 2](2, 5))
    var at = Static[f64, 1]([0.7853981633974483])
    print("solved:", r.success, " mesh points:", r.x.size())
    print("y(pi/4):", r.sol(at)[0, 0], " sin(pi/4):", 0.5**0.5)
```

```text
solved: True  mesh points: 5
y(pi/4): 0.70708860676209  sin(pi/4): 0.7071067811865476
```

The default tolerance is loose, so the five starting points were enough here. Pass a smaller `tol` for more digits.

## Next

[Chapter 6](06-fft-signal-stats-and-io.md) finishes with spectra, statistics and files. The guides for [optimization](../guides/optimization.md) and [differential equations](../guides/differential-equations-and-integration.md) say which solver suits which problem.
