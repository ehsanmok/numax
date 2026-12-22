"""Root finding and minimization that iterate until they converge.

**This module is tier 2.** Every function here loops until a tolerance is
met or an iteration cap is hit, and branches on data to decide. That is a
deliberate exception to the fixed-iteration invariant the rest of `numax`
holds absolutely, and it is why nothing here is `FloatLike`-generic in its
*driver*: a driver runs on `Plain` values, one problem at a time, and its
lanes cannot disagree about when to stop. See `docs/architecture.md`'s
"Two tiers".

**One problem per thread is still a device workload.** Every driver takes
`dtype` (`float64` by default), allocates nothing and raises nothing, so it
runs inside a device kernel body at `dtype=float32` -- a thread per
problem, each converging on its own schedule. Metal compiles no `double`,
so `float32` is the device spelling there; the default tolerances rise to
what `float32` can resolve (`_ROOT_TOL`, `_FLAT_TOL`) and stay exactly as
documented at `float64`. The SciPy-shaped dispatchers -- `root_scalar`,
`minimize_scalar`, `minimize`, `root` -- raise on a wrong `method` or a
missing argument, so they are host spellings; inside a kernel, name the
method (`brentq[f, dtype=float32](...)`).

The objective function is a different matter, and this is the whole point of
the module. `f` is still an ordinary `FloatLike` kernel -- written once,
generic over its own conformer -- so the *optimizer* evaluates it at `Dual`
or `Gradient` and gets exact derivatives out, to machine precision, with no
adjoint rule and no finite-difference step size to tune:

```mojo
def rosenbrock[U: FloatLike](v: Array[U, 2]) -> U:
    var a = U.one() - v[0]
    var b = v[1] - (v[0] * v[0])
    return a * a + U.constant(100.0) * b * b

# BFGS gets the exact gradient by calling that same function at
# `Gradient[Plain[float64], 2]` -- one call, both partials.
var result = bfgs[2, rosenbrock](start)
```

A finite-difference gradient has to trade truncation error against
cancellation error, and the best achievable accuracy is roughly
`sqrt(eps)` -- about 1e-8 at float64. Forward-mode AD has neither error
term: the derivative is computed by the chain rule alongside the value, so
it is as accurate as the value itself. `tests/optimize/test_optimize.mojo` measures
the difference rather than asserting it.

## Tier 1 siblings

`numax.optimize` has `newton`, `halley` and `bisection` at *fixed* iteration
counts -- same mathematics, no convergence test, launchable inside a GPU
thread. They are not superseded by anything here:

| tier 1 (`numax.optimize`) | tier 2 (here) | difference |
|---|---|---|
| `newton` | `newton_tol` | fixed 20 steps vs. loop until `\\|dx\\| < tol` |
| `bisection` | `brentq` | fixed halvings vs. inverse-quadratic interpolation to tolerance |

Reach for the tier-1 version when the iteration count has to be
predictable or every SIMD lane must do the same work; reach for these when
accuracy matters more than uniformity, on the host or one problem per
device thread.

## What converged, and what didn't

Every function returns its status rather than raising or silently
returning a wrong answer. `OptimizeResult` carries `converged` and
`iterations` alongside the value, because "Newton wandered off and hit the
cap" and "Newton converged in 4 steps" are not distinguishable from the
returned number alone, and a caller that ignores the difference will
eventually be wrong about something quiet.
"""

from numax.core._repr import write_struct
from std.collections import Array

from ...core.dual import Dual
from ...core.gradient import Gradient
from ...core.numeric import FloatLike
from ...linalg._array.cholesky import cholesky, cholesky_solve

# Every driver takes `dtype`, `float64` by default. At a narrower dtype the
# default tolerances are raised to what that dtype can resolve -- four ulps
# for a location, `sqrt(eps)` for a minimizer's `x` and a gradient -- since
# a `1e-12` step test would never pass at `float32`. `float64` keeps the
# documented defaults exactly.
comptime _EPS[dtype: DType] = (
    2.220446049250313e-16 if dtype
    == DType.float64 else (
        1.1920928955078125e-07 if dtype == DType.float32 else 9.765625e-04
    )
)
comptime _SQRT_EPS[dtype: DType] = (
    1.4901161193847656e-08 if dtype
    == DType.float64 else (
        3.4526698300124393e-04 if dtype == DType.float32 else 3.125e-02
    )
)
comptime _ROOT_TOL[dtype: DType, tol: Float64] = Scalar[dtype](
    tol if dtype == DType.float64 else max(tol, 4.0 * _EPS[dtype])
)
"""A root finder's default step tolerance at `dtype`: `tol` at `float64`,
floored at four ulps otherwise."""
comptime _FLAT_TOL[dtype: DType, tol: Float64] = Scalar[dtype](
    tol if dtype == DType.float64 else max(tol, _SQRT_EPS[dtype])
)
"""A minimizer's default tolerance on `x` or on the gradient at `dtype`:
`tol` at `float64`, floored at `sqrt(eps)` otherwise, the resolution a
quadratic minimum allows."""


@fieldwise_init
struct OptimizeResult[dtype: DType = DType.float64](Copyable, Writable):
    """The outcome of a tier-2 iteration: the answer, plus whether it is
    one.

    `converged` false means the iteration cap was reached with the
    tolerance unmet -- `x` is then the last iterate, which may be
    perfectly good or may be nonsense, and only the caller's own problem
    knows which.
    """

    var x: Scalar[Self.dtype]
    var f_x: Scalar[Self.dtype]
    var iterations: Int
    var converged: Bool

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


@fieldwise_init
struct ArrayMinimizeResult[n_vars: Int, dtype: DType = DType.float64](
    Copyable, Writable
):
    """`OptimizeResult` for a multi-variable minimization: `x` is the
    argument vector, `grad_norm` the infinity-norm of the gradient at it
    (the quantity the convergence test actually looks at)."""

    var x: Array[Scalar[Self.dtype], Self.n_vars]
    var f_x: Scalar[Self.dtype]
    var grad_norm: Scalar[Self.dtype]
    var iterations: Int
    var converged: Bool

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


def newton_tol[
    f: def[U: FloatLike](U) thin -> U,
    dtype: DType = DType.float64,
](
    x0: Scalar[dtype],
    tol: Scalar[dtype] = _ROOT_TOL[dtype, 1e-12],
    max_iter: Int = 64,
) -> OptimizeResult[dtype] where dtype.is_floating_point():
    """Newton's method on `f`, iterating until the step is smaller than
    `tol`.

    The derivative comes from evaluating `f` at `Dual` -- there is no
    second function to supply and no finite difference taken, exactly as in
    `numax.optimize.newton`. What differs is only the stopping rule: this one
    tests the step and reports whether the test was met.

    Quadratic convergence near a simple root, and no convergence guarantee
    away from one: a zero (or near-zero) derivative sends the step to
    infinity. `brentq` is the one to reach for when the root is bracketed
    but the function is not well behaved, since it cannot leave the
    bracket.
    """
    comptime _P = Scalar[dtype]

    var x = x0
    for i in range(max_iter):
        var evaluated = f[Dual[_P]](Dual[_P](x, _P.one()))
        var value = evaluated.value
        var derivative = evaluated.deriv
        if derivative == 0:
            return OptimizeResult[dtype](x, value, i + 1, False)
        var step = value / derivative
        x = x - step
        if abs(step) < tol:
            return OptimizeResult[dtype](x, f[_P](x), i + 1, True)
    return OptimizeResult[dtype](x, f[_P](x), max_iter, False)


def halley_tol[
    f: def[U: FloatLike](U) thin -> U,
    dtype: DType = DType.float64,
](
    x0: Scalar[dtype],
    tol: Scalar[dtype] = _ROOT_TOL[dtype, 1e-12],
    max_iter: Int = 32,
) -> OptimizeResult[dtype] where dtype.is_floating_point():
    """Halley's method on `f`, iterating until the step is smaller than
    `tol`.

    The tier-2 sibling of `numax.optimize.halley`, standing to it
    exactly as `newton_tol` stands to `newton`: same mathematics, a
    convergence test instead of a fixed trip count, and a status to check.

    Both derivatives come from one evaluation at `Dual[Dual[_P]]` -- the
    outer `Dual` differentiating the inner one is the second derivative --
    so the caller still writes one function and no `fprime2` is passed.
    Cubic convergence near a simple root, which is why the iteration cap is
    half `newton_tol`'s: if it is going to converge it does so in very few
    steps, and if it is not, more of them will not help.

    Reported the same way as `newton_tol`: a vanishing denominator means the
    step is undefined, and that returns `converged=False` at the last good
    iterate rather than producing an infinity.
    """
    comptime _P = Scalar[dtype]
    comptime _D = Dual[_P]
    comptime _DD = Dual[_D]

    var x = x0
    for i in range(max_iter):
        var seed = _DD(_D(x, _P.one()), _D(_P.one(), _P.constant(0.0)))
        var r = f[_DD](seed)
        var value = r.value.value
        var d1 = r.deriv.value
        var d2 = r.deriv.deriv

        var denominator = 2 * d1 * d1 - value * d2
        if denominator == 0:
            return OptimizeResult[dtype](x, value, i + 1, False)
        var step = 2 * value * d1 / denominator
        x = x - step
        if abs(step) < tol:
            return OptimizeResult[dtype](x, f[_P](x), i + 1, True)
    return OptimizeResult[dtype](x, f[_P](x), max_iter, False)


def secant[
    f: def[U: FloatLike](U) thin -> U,
    dtype: DType = DType.float64,
](
    x0: Scalar[dtype],
    x1: Optional[Scalar[dtype]] = None,
    tol: Scalar[dtype] = _ROOT_TOL[dtype, 1e-12],
    max_iter: Int = 64,
) -> OptimizeResult[dtype] where dtype.is_floating_point():
    """The secant method: Newton with the derivative replaced by the slope
    through the last two iterates.

    **This is the one root finder here that does not use a derivative, and
    it is not the default for that reason.** `newton_tol` gets `f'` exactly
    from a `Dual`, at no extra evaluation, so the usual argument for the
    secant method -- that derivatives are expensive or unavailable --
    does not apply to a `FloatLike` kernel. It converges at order 1.618
    against Newton's 2 and can divide by a vanishing difference of two
    nearly equal values, which is a cancellation Newton does not have.

    What it is for is the objective whose derivative exists but lies: the
    branchless blends numax's own kernels are built from have kinks, and a
    derivative at a kink points somewhere the step should not go. That is
    the same reason `nelder_mead` sits beside `bfgs`. SciPy reaches this as
    `newton` without an `fprime`, and it is spelled separately here because
    a caller should be choosing it rather than falling into it.

    `x1` defaults to a small relative perturbation of `x0`, SciPy's choice,
    scaled so it is nonzero even at `x0 = 0`.
    """
    comptime _P = Scalar[dtype]
    var a = x0
    var b: Scalar[dtype]
    if x1:
        b = x1.value()
    else:
        b = a * (1 + 1e-4) + (
            Scalar[dtype](1e-4) if a >= 0 else Scalar[dtype](-1e-4)
        )

    var f_a = f[_P](a)
    var f_b = f[_P](b)

    for i in range(max_iter):
        var difference = f_b - f_a
        if difference == 0:
            return OptimizeResult[dtype](b, f_b, i + 1, False)
        var step = f_b * (b - a) / difference
        a = b
        f_a = f_b
        b = b - step
        f_b = f[_P](b)
        if abs(step) < tol:
            return OptimizeResult[dtype](b, f_b, i + 1, True)
    return OptimizeResult[dtype](b, f_b, max_iter, False)


def bisect_tol[
    f: def[U: FloatLike](U) thin -> U,
    dtype: DType = DType.float64,
](
    a: Scalar[dtype],
    b: Scalar[dtype],
    tol: Scalar[dtype] = _ROOT_TOL[dtype, 1e-12],
    max_iter: Int = 128,
) -> OptimizeResult[dtype] where dtype.is_floating_point():
    """Bisection on `[a, b]`, halving until the bracket is narrower than
    `tol`.

    The tier-2 sibling of `numax.optimize.bisection`. The tier-1 one
    is branchless and blends both endpoint updates on a `0`/`1` indicator,
    because SIMD lanes bisecting different problems disagree about which
    endpoint moves; this one is on the host with one problem in hand, so it
    branches, stops on the bracket width, and can say whether the bracket
    straddled a root at all -- which a fixed-work algorithm has no channel
    to report.

    `brentq` is the better choice on the same input and is what
    `root_scalar` defaults to: it keeps the same bracket and the same
    guarantee while interpolating, so it converges superlinearly where this
    converges by exactly one bit per iteration. Bisection is here for the
    case where that one-bit-per-iteration *predictability* is the point, and
    because a caller comparing methods should be able to name it.
    """
    comptime _P = Scalar[dtype]
    var lo = a
    var hi = b
    var f_lo = f[_P](lo)
    var f_hi = f[_P](hi)

    if f_lo == 0:
        return OptimizeResult[dtype](lo, f_lo, 0, True)
    if f_hi == 0:
        return OptimizeResult[dtype](hi, f_hi, 0, True)
    if (f_lo > 0) == (f_hi > 0):
        return OptimizeResult[dtype](lo, f_lo, 0, False)

    for i in range(max_iter):
        var mid = (lo + hi) / 2
        var f_mid = f[_P](mid)
        if f_mid == 0 or (hi - lo) / 2 < tol:
            return OptimizeResult[dtype](mid, f_mid, i + 1, True)
        if (f_mid > 0) == (f_lo > 0):
            lo = mid
            f_lo = f_mid
        else:
            hi = mid
    var mid = (lo + hi) / 2
    return OptimizeResult[dtype](mid, f[_P](mid), max_iter, False)


def brentq[
    f: def[U: FloatLike](U) thin -> U,
    dtype: DType = DType.float64,
](
    a: Scalar[dtype],
    b: Scalar[dtype],
    tol: Scalar[dtype] = _ROOT_TOL[dtype, 1e-12],
    max_iter: Int = 128,
) -> OptimizeResult[dtype] where dtype.is_floating_point():
    """Brent's method: find a root of `f` in `[a, b]`, where `f(a)` and
    `f(b)` must have opposite signs.

    The workhorse root finder, and the one to prefer when a bracket is
    available. It keeps the root bracketed at every step -- so it cannot
    diverge the way `newton_tol` can -- while using inverse quadratic
    interpolation to converge superlinearly where the function is smooth,
    falling back to bisection whenever interpolation would step outside the
    bracket or fail to shrink it fast enough.

    `f` is evaluated at `Plain` only: Brent uses no derivative. Returns
    immediately with `converged=False` if the bracket does not straddle a
    sign change, since every guarantee the method has follows from that
    precondition.
    """
    comptime _P = Scalar[dtype]

    var lo = a
    var hi = b
    var f_lo = f[_P](lo)
    var f_hi = f[_P](hi)

    if f_lo == 0:
        return OptimizeResult[dtype](lo, f_lo, 0, True)
    if f_hi == 0:
        return OptimizeResult[dtype](hi, f_hi, 0, True)
    if (f_lo > 0) == (f_hi > 0):
        return OptimizeResult[dtype](lo, f_lo, 0, False)

    # Keep `hi` as the better of the two endpoints, which is what makes the
    # interpolation formulas below well-conditioned.
    if abs(f_lo) < abs(f_hi):
        var swap_x = lo
        lo = hi
        hi = swap_x
        var swap_f = f_lo
        f_lo = f_hi
        f_hi = swap_f

    var prev = lo
    var f_prev = f_lo
    var older = lo
    var used_bisection = True

    for i in range(max_iter):
        var candidate: Scalar[dtype]
        if f_hi != f_prev and f_lo != f_prev:
            # Inverse quadratic interpolation through the three points.
            var d1 = (f_hi - f_lo) * (f_hi - f_prev)
            var d2 = (f_lo - f_hi) * (f_lo - f_prev)
            var d3 = (f_prev - f_lo) * (f_prev - f_hi)
            candidate = (
                hi * f_lo * f_prev / d1
                + lo * f_hi * f_prev / d2
                + prev * f_hi * f_lo / d3
            )
        else:
            # Secant through the two current endpoints.
            candidate = hi - f_hi * (hi - lo) / (f_hi - f_lo)

        # Accept the interpolated point only inside `[(3*lo + hi)/4, hi]`
        # and only if it at least halves the previous step; bisect
        # otherwise. That pair is what makes Brent no worse than bisection
        # in the limit rather than only faster when `f` cooperates.
        var midpoint = (lo + hi) / 2
        var quarter = (3 * lo + hi) / 4
        var window_lo = min(quarter, hi)
        var window_hi = max(quarter, hi)
        var in_window = candidate > window_lo and candidate < window_hi
        var shrinking: Bool
        if used_bisection:
            shrinking = abs(candidate - hi) < abs(hi - prev) / 2
        else:
            shrinking = abs(candidate - hi) < abs(prev - older) / 2

        if in_window and shrinking:
            used_bisection = False
        else:
            candidate = midpoint
            used_bisection = True

        var f_candidate = f[_P](candidate)
        older = prev
        prev = hi
        f_prev = f_hi

        if (f_lo > 0) == (f_candidate > 0):
            lo = candidate
            f_lo = f_candidate
        else:
            hi = candidate
            f_hi = f_candidate

        if abs(f_lo) < abs(f_hi):
            var swap_x = lo
            lo = hi
            hi = swap_x
            var swap_f = f_lo
            f_lo = f_hi
            f_hi = swap_f

        if f_hi == 0 or abs(hi - lo) < tol:
            return OptimizeResult[dtype](hi, f_hi, i + 1, True)

    return OptimizeResult[dtype](hi, f_hi, max_iter, False)


def root_scalar[
    f: def[U: FloatLike](U) thin -> U,
    method: StaticString = "brentq",
    dtype: DType = DType.float64,
](
    x0: Optional[Scalar[dtype]] = None,
    x1: Optional[Scalar[dtype]] = None,
    bracket: Optional[Tuple[Scalar[dtype], Scalar[dtype]]] = None,
    tol: Optional[Scalar[dtype]] = None,
    max_iter: Optional[Int] = None,
) raises -> OptimizeResult[dtype] where dtype.is_floating_point():
    """Find a root of a one-variable `f`. `scipy.optimize.root_scalar`.

    | `method` | Runs | Wants | Uses |
    | --- | --- | --- | --- |
    | `"brentq"` (default) | `brentq` | `bracket` | no derivative |
    | `"bisect"` | `bisect_tol` | `bracket` | no derivative |
    | `"newton"` | `newton_tol` | `x0` | `f'`, exactly, from `Dual` |
    | `"halley"` | `halley_tol` | `x0` | `f'` and `f''`, from `Dual[Dual]` |
    | `"secant"` | `secant` | `x0`, optionally `x1` | no derivative |

    **The split is `bracket` against `x0`, and the wrong one raises.** The
    two families have genuinely different guarantees: a bracketed method
    cannot leave an interval known to contain a sign change, so it always
    converges to something; a guess-based one can walk into a different
    basin or diverge. Defaulting a missing `bracket` to some interval around
    `x0` would hand back the first family's name with the second family's
    behavior, so a missing argument is an error naming the one that was
    wanted.

    **`"brentq"` is the default and is what to reach for whenever a bracket
    exists** -- it keeps the bracket and interpolates inside it, so it has
    bisection's guarantee and better than bisection's rate. Reach for
    `"newton"` when only a guess is available and `f` is smooth, and for
    `"halley"` when it is smooth enough that a third order pays for the
    second derivative.

    There is no `fprime`/`fprime2` argument, and that is the tier's whole
    point: `f` is a `FloatLike` kernel, so `"newton"` evaluates it at `Dual`
    and `"halley"` at `Dual[Dual]`, and both derivatives are exact rather
    than differenced. `numax.optimize`'s `Array` tier has fixed-iteration siblings of
    all three for use inside a GPU kernel body, under `newton`, `halley` and
    `bisection`.

    See `minimize` for why an unrecognized `method` raises rather than
    failing to compile.
    """
    comptime if method == "brentq" or method == "bisect":
        if not bracket:
            raise Error(
                "root_scalar: method '",
                method,
                (
                    "' requires 'bracket', a pair straddling a sign change."
                    " Methods taking a single guess 'x0' are 'newton', 'halley'"
                    " and 'secant'."
                ),
            )
        var pair = bracket.value()
        var resolved_tol = tol.value() if tol else _ROOT_TOL[dtype, 1e-12]
        comptime if method == "brentq":
            return brentq[f, dtype=dtype](
                pair[0],
                pair[1],
                resolved_tol,
                max_iter.value() if max_iter else 128,
            )
        else:
            return bisect_tol[f, dtype=dtype](
                pair[0],
                pair[1],
                resolved_tol,
                max_iter.value() if max_iter else 128,
            )
    elif method == "newton" or method == "halley" or method == "secant":
        if not x0:
            raise Error(
                "root_scalar: method '",
                method,
                (
                    "' requires 'x0', a starting guess. Methods taking a"
                    " bracketing pair are 'brentq' and 'bisect'."
                ),
            )
        if bracket:
            raise Error(
                "root_scalar: method '",
                method,
                (
                    "' takes a guess 'x0', not a 'bracket' -- it may leave any"
                    " interval it starts in. Use 'brentq' or 'bisect' to keep"
                    " the root bracketed."
                ),
            )
        var start = x0.value()
        var resolved_tol = tol.value() if tol else _ROOT_TOL[dtype, 1e-12]
        comptime if method == "newton":
            return newton_tol[f, dtype=dtype](
                start, resolved_tol, max_iter.value() if max_iter else 64
            )
        elif method == "halley":
            return halley_tol[f, dtype=dtype](
                start, resolved_tol, max_iter.value() if max_iter else 32
            )
        else:
            return secant[f, dtype=dtype](
                start,
                x1,
                resolved_tol,
                max_iter.value() if max_iter else 64,
            )
    else:
        raise Error(
            "root_scalar: unknown method '",
            method,
            "'; expected 'brentq', 'bisect', 'newton', 'halley' or 'secant'",
        )


# The golden ratio's two useful constants. `_GOLDEN_SECTION` is `2 - phi`,
# the fraction of a bracket a golden-section step moves; `_GOLDEN_GROW` is
# `phi` itself, the factor the bracketing search expands by.
comptime _GOLDEN_SECTION = 0.3819660112501051
comptime _GOLDEN_GROW = 1.618033988749895

# `sqrt(2.22e-16)`: near a minimum `f` is quadratic, so a step `d` moves `f`
# by `O(d^2)` and below `sqrt(eps)` no progress is real. This is why the
# minimizers default eight orders looser than the root finders -- `brentq`
# locates a crossing, which has no such floor.
comptime _MINIMIZER_TOL = 1.48e-8


@fieldwise_init
struct _Bracket[dtype: DType](Copyable):
    """Three points with `f(b)` below both `f(a)` and `f(c)`, which is what
    guarantees a minimum lies between `a` and `c`. `found` is false when the
    search ran out of expansions, which means `f` decreased monotonically
    the whole way and has no minimum in that direction.

    `f_b` rides along because the caller needs a value to report on that
    failure path, where there is no interval left to refine."""

    var a: Scalar[Self.dtype]
    var b: Scalar[Self.dtype]
    var c: Scalar[Self.dtype]
    var f_b: Scalar[Self.dtype]
    var found: Bool


def _bracket_minimum[
    dtype: DType,
    //,
    f: def[U: FloatLike](U) thin -> U,
](start: Scalar[dtype], second: Scalar[dtype]) -> _Bracket[
    dtype
] where dtype.is_floating_point():
    """Expand `[start, second]` downhill until it brackets a minimum.

    Orient the interval so `f` decreases from `a` to `b`, then keep stepping
    a golden ratio further in that direction until `f` turns back up. SciPy
    accelerates this with a parabolic extrapolation and a growth limit; this
    does not, and the cost is a few extra evaluations on a long shallow
    descent rather than a different answer -- the bracket either exists in
    that direction or it does not.

    An unbounded descent is reported (`found=False`) rather than raised,
    matching how everything else in this module reports rather than throws.
    """
    comptime _P = Scalar[dtype]
    var a = start
    var b = second
    var f_a = f[_P](a)
    var f_b = f[_P](b)

    # Walk downhill: `b` must be the lower of the two. Past this point only
    # `f_b` is carried -- the expansion below compares each new outer point
    # against `b`, never against `a`.
    if f_a < f_b:
        var swap_x = a
        a = b
        b = swap_x
        f_b = f_a

    var c = b + _GOLDEN_GROW * (b - a)
    var f_c = f[_P](c)

    for _ in range(80):
        if f_c >= f_b:
            return _Bracket[dtype](a, b, c, f_b, True)
        a = b
        b = c
        f_b = f_c
        c = b + _GOLDEN_GROW * (b - a)
        f_c = f[_P](c)

    return _Bracket[dtype](a, b, c, f_b, False)


def _brent_on_interval[
    dtype: DType,
    //,
    f: def[U: FloatLike](U) thin -> U,
](
    lower: Scalar[dtype],
    upper: Scalar[dtype],
    start: Scalar[dtype],
    tol: Scalar[dtype],
    max_iter: Int,
) -> OptimizeResult[dtype] where dtype.is_floating_point():
    """Brent's minimization on `[lower, upper]`, starting from `start`.

    The shared engine under `brent` and `fminbound`; the two differ only in
    how they arrive at the interval. Parabolic interpolation through the
    three best points so far, falling back to a golden-section step whenever
    the parabola would land outside the interval, would not at least halve
    the step before last, or is simply not yet available. That fallback is
    what bounds the worst case: golden section alone converges linearly, and
    the interpolation only ever accelerates it.

    Derivative-free on purpose. `f` is evaluated at `Plain` only -- a
    minimizer with an exact gradient is `bfgs` or `cg`, and for one variable
    the bracket is the more robust structure anyway, since it cannot leave
    the interval the way a Newton step can.
    """
    comptime _P = Scalar[dtype]
    var a = lower
    var b = upper

    # `x` is the best point, `w` the second best, `v` the previous `w`.
    var x = start
    var w = start
    var v = start
    var f_x = f[_P](x)
    var f_w = f_x
    var f_v = f_x

    var step: Scalar[dtype] = 0
    var previous_step: Scalar[dtype] = 0

    for iteration in range(max_iter):
        var middle = (a + b) / 2
        var tol1 = tol * abs(x) + 1e-11
        var tol2 = 2 * tol1
        if abs(x - middle) <= tol2 - (b - a) / 2:
            return OptimizeResult[dtype](x, f_x, iteration, True)

        var take_golden = True
        if abs(previous_step) > tol1:
            # Fit a parabola through (x, f_x), (w, f_w), (v, f_v).
            var t1 = (x - w) * (f_x - f_v)
            var t2 = (x - v) * (f_x - f_w)
            var numerator = (x - v) * t2 - (x - w) * t1
            var denominator = 2 * (t2 - t1)
            if denominator > 0:
                numerator = -numerator
            denominator = abs(denominator)
            var before_last = previous_step
            previous_step = step

            # Accept the parabolic step only if it lands inside the
            # interval and is less than half the step before last --
            # otherwise the parabola is not describing this function and
            # the fallback is the honest move.
            if (
                numerator > denominator * (a - x)
                and numerator < denominator * (b - x)
                and abs(numerator) < abs(denominator * before_last / 2)
            ):
                step = numerator / denominator
                var landing = x + step
                if landing - a < tol2 or b - landing < tol2:
                    step = tol1 if middle - x >= 0 else -tol1
                take_golden = False

        if take_golden:
            # Step into the *larger* of the two sub-intervals, which is the
            # one on the far side of the midpoint from `x`. Stepping the
            # other way shrinks the side already known to be small and the
            # search stalls against the near bound.
            previous_step = (a - x) if x >= middle else (b - x)
            step = _GOLDEN_SECTION * previous_step

        # Never step by less than `tol1`: a shorter one cannot be resolved.
        var trial: Scalar[dtype]
        if abs(step) >= tol1:
            trial = x + step
        else:
            trial = x + (tol1 if step >= 0 else -tol1)
        var f_trial = f[_P](trial)

        if f_trial <= f_x:
            if trial >= x:
                a = x
            else:
                b = x
            v = w
            f_v = f_w
            w = x
            f_w = f_x
            x = trial
            f_x = f_trial
        else:
            if trial < x:
                a = trial
            else:
                b = trial
            if f_trial <= f_w or w == x:
                v = w
                f_v = f_w
                w = trial
                f_w = f_trial
            elif f_trial <= f_v or v == x or v == w:
                v = trial
                f_v = f_trial

    return OptimizeResult[dtype](x, f_x, max_iter, False)


def brent[
    f: def[U: FloatLike](U) thin -> U,
    dtype: DType = DType.float64,
](
    xa: Scalar[dtype] = 0.0,
    xb: Scalar[dtype] = 1.0,
    tol: Scalar[dtype] = _FLAT_TOL[dtype, _MINIMIZER_TOL],
    max_iter: Int = 500,
) -> OptimizeResult[dtype] where dtype.is_floating_point():
    """Minimize a one-variable `f` by Brent's method. `scipy.optimize.brent`,
    and `scipy.optimize.minimize_scalar(method="Brent")`.

    `xa` and `xb` are a *downhill direction*, not a bracket: the search
    expands from them until it finds three points that do bracket a minimum,
    then interpolates within those. That is why the defaults `(0, 1)` are
    usable on a problem whose minimum is at 300 -- they only have to say
    which way to walk. Pass a real bracket when one is known and the
    expansion phase costs nothing.

    `converged=False` means one of two different things, and the caller can
    tell them apart from `iterations`: `0` means no bracket was found at all
    (`f` decreased for 80 golden expansions, so it is unbounded below in
    that direction), and anything else means the cap was reached with the
    interval still wider than `tol`.

    The tolerance is on `x` and defaults to `sqrt(eps)` for the reason
    `_MINIMIZER_TOL` documents: asking for less is asking for digits that a
    quadratic minimum does not have.
    """
    var bracket = _bracket_minimum[f](xa, xb)
    if not bracket.found:
        return OptimizeResult[dtype](bracket.b, bracket.f_b, 0, False)
    var lower = min(bracket.a, bracket.c)
    var upper = max(bracket.a, bracket.c)
    return _brent_on_interval[f](lower, upper, bracket.b, tol, max_iter)


def golden[
    f: def[U: FloatLike](U) thin -> U,
    dtype: DType = DType.float64,
](
    xa: Scalar[dtype] = 0.0,
    xb: Scalar[dtype] = 1.0,
    tol: Scalar[dtype] = _FLAT_TOL[dtype, _MINIMIZER_TOL],
    max_iter: Int = 500,
) -> OptimizeResult[dtype] where dtype.is_floating_point():
    """Minimize a one-variable `f` by golden-section search.
    `scipy.optimize.golden`, and `minimize_scalar(method="Golden")`.

    The same bracketing phase as `brent`, then the plainest possible
    refinement: keep the two interior points at the golden ratio, discard
    the worse end, and repeat. Each iteration costs exactly one evaluation
    and shrinks the interval by a fixed factor of 0.618, so the iteration
    count is knowable in advance from the starting width and `tol`.

    `brent` is the one to reach for by default -- it takes this same step
    whenever interpolation is not available and beats it whenever it is.
    `golden` is here because that predictable linear shrink is occasionally
    what is wanted, and because it has no failure mode of its own to reason
    about.
    """
    var bracket = _bracket_minimum[f](xa, xb)
    if not bracket.found:
        return OptimizeResult[dtype](bracket.b, bracket.f_b, 0, False)

    var lower = min(bracket.a, bracket.c)
    var upper = max(bracket.a, bracket.c)
    return _golden_on_interval[f](lower, upper, tol, max_iter)


def _golden_on_interval[
    dtype: DType,
    //,
    f: def[U: FloatLike](U) thin -> U,
](
    lower: Scalar[dtype],
    upper: Scalar[dtype],
    tol: Scalar[dtype],
    max_iter: Int,
) -> OptimizeResult[dtype] where dtype.is_floating_point():
    """Golden-section refinement of a known interval. Shared by `golden` and
    nothing else so far; kept separate so `golden`'s own body is the
    bracketing decision and this is the loop."""
    comptime _P = Scalar[dtype]
    comptime shrink = 0.6180339887498949

    var a = lower
    var b = upper
    var x1 = b - shrink * (b - a)
    var x2 = a + shrink * (b - a)
    var f1 = f[_P](x1)
    var f2 = f[_P](x2)

    for iteration in range(max_iter):
        if abs(b - a) < tol:
            var best = x1 if f1 < f2 else x2
            var f_best = f1 if f1 < f2 else f2
            return OptimizeResult[dtype](best, f_best, iteration, True)
        if f1 < f2:
            b = x2
            x2 = x1
            f2 = f1
            x1 = b - shrink * (b - a)
            f1 = f[_P](x1)
        else:
            a = x1
            x1 = x2
            f1 = f2
            x2 = a + shrink * (b - a)
            f2 = f[_P](x2)

    var best = x1 if f1 < f2 else x2
    var f_best = f1 if f1 < f2 else f2
    return OptimizeResult[dtype](best, f_best, max_iter, False)


def fminbound[
    f: def[U: FloatLike](U) thin -> U,
    dtype: DType = DType.float64,
](
    lower: Scalar[dtype],
    upper: Scalar[dtype],
    tol: Scalar[dtype] = 1e-5,
    max_iter: Int = 500,
) -> OptimizeResult[dtype] where dtype.is_floating_point():
    """Minimize a one-variable `f` *inside* `[lower, upper]`.
    `scipy.optimize.fminbound`, and `minimize_scalar(method="Bounded")`.

    The same engine as `brent` with the bracketing phase removed, because
    the bounds already are the interval and the answer is not allowed to
    leave it. That is the whole difference, and it is the right choice
    whenever `f` is undefined or meaningless outside a range -- a bracket
    search would happily walk out of it.

    The minimum may sit *on* a bound, in which case the returned `x`
    approaches it from inside and never crosses.

    `tol` defaults to `1e-5` rather than `brent`'s `sqrt(eps)`, which is
    SciPy's choice for this method and is kept for parity. Pass
    `tol=1.48e-8` for the tighter one.
    """
    var start = lower + _GOLDEN_SECTION * (upper - lower)
    return _brent_on_interval[f](lower, upper, start, tol, max_iter)


def minimize_scalar[
    f: def[U: FloatLike](U) thin -> U,
    method: StaticString = "brent",
    dtype: DType = DType.float64,
](
    bracket: Optional[Tuple[Scalar[dtype], Scalar[dtype]]] = None,
    bounds: Optional[Tuple[Scalar[dtype], Scalar[dtype]]] = None,
    tol: Optional[Scalar[dtype]] = None,
    max_iter: Optional[Int] = None,
) raises -> OptimizeResult[dtype] where dtype.is_floating_point():
    """Minimize a one-variable `f`. `scipy.optimize.minimize_scalar`.

    | `method` | Runs | Wants |
    | --- | --- | --- |
    | `"brent"` (default) | `brent` | `bracket`, a downhill direction; defaults to `(0, 1)` |
    | `"golden"` | `golden` | the same |
    | `"bounded"` | `fminbound` | `bounds`, and they are mandatory |

    **`bracket` and `bounds` are not the same argument.** A `bracket` says
    which way to walk and the search may leave it; `bounds` are a
    constraint the answer may not leave. Passing `bracket` to `"bounded"`,
    or omitting `bounds` from it, raises -- silently reinterpreting one as
    the other is how a constrained problem quietly returns an
    out-of-range answer.

    **`tol` defaults per method.** `"brent"` and `"golden"` use
    `sqrt(eps)`, the floor a quadratic minimum imposes on locating `x`;
    `"bounded"` uses SciPy's looser `1e-5` for that method. See `minimize`
    for why the defaults are per method rather than shared, and for why an
    unrecognized `method` raises rather than failing to compile.
    """
    comptime if method == "brent" or method == "golden":
        if bounds:
            raise Error(
                "minimize_scalar: method '",
                method,
                (
                    "' takes 'bracket', not 'bounds' -- a bracket is a"
                    " direction to search in and may be left, bounds are a"
                    " constraint that may not. Use method='bounded' to"
                    " constrain the answer."
                ),
            )
        var start: Scalar[dtype] = 0
        var second: Scalar[dtype] = 1
        if bracket:
            start = bracket.value()[0]
            second = bracket.value()[1]
        var resolved_tol = tol.value() if tol else _FLAT_TOL[
            dtype, _MINIMIZER_TOL
        ]
        var resolved_iter = max_iter.value() if max_iter else 500
        comptime if method == "brent":
            return brent[f, dtype=dtype](
                start, second, resolved_tol, resolved_iter
            )
        else:
            return golden[f, dtype=dtype](
                start, second, resolved_tol, resolved_iter
            )
    elif method == "bounded":
        if not bounds:
            raise Error(
                "minimize_scalar: method 'bounded' requires 'bounds'"
                " -- there is nothing to bound the search to otherwise."
            )
        var pair = bounds.value()
        if not (pair[0] < pair[1]):
            raise Error(
                "minimize_scalar: 'bounds' must be increasing, got a lower"
                " bound at or above the upper one"
            )
        return fminbound[f, dtype=dtype](
            pair[0],
            pair[1],
            tol.value() if tol else 1e-5,
            max_iter.value() if max_iter else 500,
        )
    else:
        raise Error(
            "minimize_scalar: unknown method '",
            method,
            "'; expected 'brent', 'golden' or 'bounded'",
        )


def bfgs[
    n_vars: Int,
    f: def[U: FloatLike](Array[U, n_vars]) thin -> U,
    dtype: DType = DType.float64,
](
    x0: Array[Scalar[dtype], n_vars],
    tol: Scalar[dtype] = _FLAT_TOL[dtype, 1e-8],
    max_iter: Int = 200,
) -> ArrayMinimizeResult[n_vars, dtype] where dtype.is_floating_point():
    """Minimize `f` by BFGS with a backtracking line search.

    **The gradient is exact.** `f` is evaluated once per iteration at
    `Gradient[_P, n_vars]`, which returns `f(x)` and all
    `n_vars` partial derivatives from that single call, by the chain rule.
    No finite differences, so no step size to choose and none of the
    accuracy loss that choice costs: a central difference is limited to
    about `sqrt(eps)` relative accuracy no matter how carefully the step is
    picked, while forward-mode AD is as accurate as the function value.

    That is what makes this different from a SciPy port. `f` is an ordinary
    `FloatLike` kernel -- the same one a caller might evaluate at `Plain`
    for speed, at `Compensated` for precision, or here at `Gradient` for
    derivatives -- and the optimizer picks the conformer it needs.

    The inverse-Hessian approximation `H` starts at the identity and is
    updated by the standard BFGS formula. The line search backtracks by
    halving until it sees a decrease (an Armijo condition with `c1 = 1e-4`),
    which is the cheap and robust choice; it is not a Wolfe search, so
    convergence on badly scaled problems is slower than a production
    implementation would manage.

    Convergence is `max|grad| < tol`. `ArrayMinimizeResult.grad_norm` reports
    that quantity so a caller can see how close a non-converged run got.
    """
    comptime _P = Scalar[dtype]

    var x = x0.copy()

    # Inverse Hessian approximation, row-major n_vars x n_vars, starting at
    # the identity: the first step is therefore plain steepest descent.
    var h = Array[Scalar[dtype], n_vars * n_vars](fill=0)
    for i in range(n_vars):
        h[i * n_vars + i] = 1

    var f_x: Scalar[dtype] = 0
    var grad = Array[Scalar[dtype], n_vars](fill=0)
    var grad_norm: Scalar[dtype] = 0

    for iteration in range(max_iter):
        # One call: value and every partial derivative, exactly.
        f_x = _value_and_grad[n_vars, f](x, grad)

        grad_norm = 0
        for i in range(n_vars):
            grad_norm = max(grad_norm, abs(grad[i]))
        if grad_norm < tol:
            return ArrayMinimizeResult[n_vars, dtype](
                x^, f_x, grad_norm, iteration, True
            )

        # Search direction p = -H @ grad.
        var p = Array[Scalar[dtype], n_vars](fill=0)
        for i in range(n_vars):
            var total: Scalar[dtype] = 0
            for j in range(n_vars):
                total += h[i * n_vars + j] * grad[j]
            p[i] = -total

        # Backtracking line search: halve until Armijo is satisfied.
        var directional: Scalar[dtype] = 0
        for i in range(n_vars):
            directional += grad[i] * p[i]
        var step: Scalar[dtype] = 1
        var accepted = False
        var candidate = Array[Scalar[dtype], n_vars](fill=0)
        for _ in range(60):
            for i in range(n_vars):
                candidate[i] = x[i] + step * p[i]
            if (
                _evaluate_at[n_vars, f](candidate)
                <= f_x + Scalar[dtype](1e-4) * step * directional
            ):
                accepted = True
                break
            step = step / 2
        if not accepted:
            # The direction is not a descent direction any more, which
            # means `H` has gone bad. Report rather than spin.
            return ArrayMinimizeResult[n_vars, dtype](
                x^, f_x, grad_norm, iteration + 1, False
            )

        # s = x_new - x, y = grad_new - grad. The new gradient needs
        # another AD evaluation; that is the honest cost of BFGS, and it is
        # one call rather than `n_vars` finite-difference pairs.
        var s = Array[Scalar[dtype], n_vars](fill=0)
        for i in range(n_vars):
            s[i] = candidate[i] - x[i]

        var grad_new = Array[Scalar[dtype], n_vars](fill=0)
        _ = _value_and_grad[n_vars, f](candidate, grad_new)
        var y = Array[Scalar[dtype], n_vars](fill=0)
        for i in range(n_vars):
            y[i] = grad_new[i] - grad[i]

        var sy: Scalar[dtype] = 0
        for i in range(n_vars):
            sy += s[i] * y[i]

        for i in range(n_vars):
            x[i] = candidate[i]

        # Skip the update when s.y is not positive: the BFGS formula
        # divides by it, and a non-positive value means the curvature
        # condition failed, so applying it would make `H` indefinite.
        # Keeping the previous `H` costs one slower step; a NaN-filled `H`
        # costs the whole run.
        if sy <= 0:
            continue

        # H <- (I - s y^T / sy) H (I - y s^T / sy) + s s^T / sy
        var hy = Array[Scalar[dtype], n_vars](fill=0)
        for i in range(n_vars):
            var total: Scalar[dtype] = 0
            for j in range(n_vars):
                total += h[i * n_vars + j] * y[j]
            hy[i] = total
        var yhy: Scalar[dtype] = 0
        for i in range(n_vars):
            yhy += y[i] * hy[i]

        for i in range(n_vars):
            for j in range(n_vars):
                var updated = h[i * n_vars + j]
                updated -= (s[i] * hy[j] + hy[i] * s[j]) / sy
                updated += s[i] * s[j] * (1 + yhy / sy) / sy
                h[i * n_vars + j] = updated

    return ArrayMinimizeResult[n_vars, dtype](
        x^, f_x, grad_norm, max_iter, False
    )


def cg[
    n_vars: Int,
    f: def[U: FloatLike](Array[U, n_vars]) thin -> U,
    dtype: DType = DType.float64,
](
    x0: Array[Scalar[dtype], n_vars],
    tol: Scalar[dtype] = _FLAT_TOL[dtype, 1e-8],
    max_iter: Int = 200,
) -> ArrayMinimizeResult[n_vars, dtype] where dtype.is_floating_point():
    """Minimize `f` by nonlinear conjugate gradients (Polak-Ribiere).
    `scipy.optimize.minimize(method="CG")`.

    The same exact gradient `bfgs` uses, from one `Gradient[_P, n_vars]`
    evaluation per iteration. What differs is the memory: `bfgs` carries an
    `n_vars x n_vars` inverse Hessian and this carries one direction vector,
    so the per-iteration cost is `O(n_vars)` against `O(n_vars^2)`. It is
    the method to reach for when `n_vars` is large enough that the matrix is
    the expense, and the one to avoid otherwise -- without curvature
    information it takes more iterations to get to the same place.

    **The line search is not `bfgs`'s.** `bfgs` backtracks on the Armijo
    condition alone, which is enough there because `H` supplies the scale of
    a good step. CG has no such model, and a backtracking search can only
    ever *shorten* its trial step, so a CG that starts at 1 and halves
    stalls in a curved valley with the gradient still large -- measurably:
    on Rosenbrock from `(-1.2, 1)` it is still at `f = 4.1` after 5,000
    iterations. `_wolfe_step` supplies the strong Wolfe conditions instead,
    which is what nonlinear CG actually requires, and the same problem then
    converges. That helper's docstring carries the details.

    Two standard safeguards, both of which matter more here than the
    formula does:

    - The `beta` is Polak-Ribiere **clamped at zero** (`PR+`). A negative
      `beta` means the previous direction is no longer helping, and using
      it unclamped is what makes plain Polak-Ribiere fail to converge on
      some problems; clamping restarts at steepest descent instead.
    - The direction is reset to steepest descent every `n_vars` iterations
      regardless. Conjugacy is a property of a quadratic, and it decays on
      anything else, so a periodic restart bounds how stale the direction
      can get.

    A direction that is not downhill at all -- which rounding can produce
    near the minimum -- is also reset rather than searched along, since the
    line search would reject every step and report a false failure.

    Convergence is `max|grad| < tol`, the same test and the same default as
    `bfgs`, so the two are directly comparable. `nelder_mead`'s is not; see
    its docstring.
    """
    comptime _P = Scalar[dtype]

    var x = x0.copy()
    var grad = Array[Scalar[dtype], n_vars](fill=0)
    var f_x = _value_and_grad[n_vars, f](x, grad)
    var grad_norm: Scalar[dtype] = 0
    for i in range(n_vars):
        grad_norm = max(grad_norm, abs(grad[i]))

    var direction = Array[Scalar[dtype], n_vars](fill=0)
    for i in range(n_vars):
        direction[i] = -grad[i]

    # The previous accepted step and the slope it was accepted at, which
    # together set the next iteration's first trial step. Zero means "no
    # previous step yet"; see the guess below.
    var previous_step: Scalar[dtype] = 0
    var previous_directional: Scalar[dtype] = 0

    for iteration in range(max_iter):
        if grad_norm < tol:
            return ArrayMinimizeResult[n_vars, dtype](
                x^, f_x, grad_norm, iteration, True
            )

        var directional: Scalar[dtype] = 0
        for i in range(n_vars):
            directional += grad[i] * direction[i]

        # Rounding near the minimum can leave the carried direction
        # pointing uphill. Steepest descent always points downhill unless
        # the gradient is zero, which the tolerance test above already
        # caught, so this restart cannot loop.
        if directional >= 0:
            directional = 0
            for i in range(n_vars):
                direction[i] = -grad[i]
                directional -= grad[i] * grad[i]

        # The first trial step. `bfgs` can start at 1 every iteration because
        # its `H` carries the problem's scale; CG carries none, so the guess
        # is Nocedal & Wright (3.60) -- the previous step rescaled by the
        # ratio of the slopes -- with the first iteration falling back to a
        # step that moves `x` by about one unit.
        var guess: Scalar[dtype]
        if previous_step > 0 and directional < 0:
            guess = previous_step * previous_directional / directional
        else:
            var longest: Scalar[dtype] = 0
            for i in range(n_vars):
                longest = max(longest, abs(direction[i]))
            guess = 1 / longest if longest > 1 else 1

        var step = _wolfe_step[n_vars, f](x, direction, f_x, directional, guess)
        if step <= 0:
            return ArrayMinimizeResult[n_vars, dtype](
                x^, f_x, grad_norm, iteration + 1, False
            )
        var candidate = Array[Scalar[dtype], n_vars](fill=0)
        for i in range(n_vars):
            candidate[i] = x[i] + step * direction[i]
        previous_step = step
        previous_directional = directional

        var grad_new = Array[Scalar[dtype], n_vars](fill=0)
        var f_new = _value_and_grad[n_vars, f](candidate, grad_new)

        # Polak-Ribiere: beta = grad_new . (grad_new - grad) / (grad . grad),
        # clamped at zero, and forced to zero on the periodic restart.
        var numerator: Scalar[dtype] = 0
        var denominator: Scalar[dtype] = 0
        for i in range(n_vars):
            numerator += grad_new[i] * (grad_new[i] - grad[i])
            denominator += grad[i] * grad[i]
        var beta: Scalar[dtype] = 0
        if denominator > 0 and (iteration + 1) % n_vars != 0:
            beta = max(Scalar[dtype](0), numerator / denominator)

        for i in range(n_vars):
            direction[i] = -grad_new[i] + beta * direction[i]
            x[i] = candidate[i]
            grad[i] = grad_new[i]
        f_x = f_new
        grad_norm = 0
        for i in range(n_vars):
            grad_norm = max(grad_norm, abs(grad[i]))

    return ArrayMinimizeResult[n_vars, dtype](
        x^, f_x, grad_norm, max_iter, False
    )


def nelder_mead[
    n_vars: Int,
    f: def[U: FloatLike](Array[U, n_vars]) thin -> U,
    dtype: DType = DType.float64,
](
    x0: Array[Scalar[dtype], n_vars],
    tol: Scalar[dtype] = _ROOT_TOL[dtype, 1e-10],
    max_iter: Int = 1000,
) -> ArrayMinimizeResult[n_vars, dtype] where dtype.is_floating_point():
    """Minimize `f` by the Nelder-Mead simplex method.
    `scipy.optimize.minimize(method="Nelder-Mead")`.

    `bfgs` is the better choice whenever the objective is smooth, since it
    has the exact gradient available and this deliberately ignores it. What
    this is for is the objective that has a gradient *and should not be
    trusted*: numax's own branchless kernels are built from `max_of`,
    `min_of` and `copysign` blends, which have kinks, and a derivative at a
    kink points somewhere a line search will not go. A simplex only ever
    compares function values, so a kink is not a special case for it.

    The standard coefficients: reflect by 1, expand by 2, contract by 0.5,
    shrink by 0.5. The initial simplex perturbs each coordinate by 5% of
    itself, or by a small absolute step where the coordinate is zero, which
    is what SciPy does and matters more than it looks -- a simplex badly
    scaled against the problem spends its first several iterations only
    fixing its own shape.

    Convergence is the spread of function values across the simplex,
    `max(f) - min(f) < tol`. That is the honest test for a method with no
    derivative to look at, and it is why `tol` here is not comparable to
    `bfgs`'s gradient tolerance.

    `ArrayMinimizeResult.grad_norm` is still filled in, by one extra evaluation
    at `Gradient` after the loop. Nelder-Mead does not use it, but a
    caller deserves to know how flat the point it stopped at actually is --
    a large gradient norm at a converged simplex means the simplex
    collapsed rather than found anything.
    """
    comptime _P = Scalar[dtype]
    comptime n_points = n_vars + 1

    var points = Array[Scalar[dtype], n_points * n_vars](fill=0)
    var values = Array[Scalar[dtype], n_points](fill=0)

    for j in range(n_vars):
        points[j] = x0[j]
    for i in range(1, n_points):
        for j in range(n_vars):
            points[i * n_vars + j] = x0[j]
        var coordinate = x0[i - 1]
        points[i * n_vars + (i - 1)] = (
            coordinate * 1.05 if coordinate != 0 else 0.00025
        )

    for i in range(n_points):
        values[i] = _evaluate[n_vars, f](points, i)

    var iteration = 0
    var converged = False
    for step in range(max_iter):
        iteration = step

        # Insertion sort: `n_points` is small and the simplex is nearly
        # sorted already after the first pass.
        for i in range(1, n_points):
            var j = i
            while j > 0 and values[j - 1] > values[j]:
                var swap_value = values[j - 1]
                values[j - 1] = values[j]
                values[j] = swap_value
                for k in range(n_vars):
                    var swap_point = points[(j - 1) * n_vars + k]
                    points[(j - 1) * n_vars + k] = points[j * n_vars + k]
                    points[j * n_vars + k] = swap_point
                j -= 1

        if values[n_points - 1] - values[0] < tol:
            converged = True
            break

        # Centroid of everything but the worst point.
        var centroid = Array[Scalar[dtype], n_vars](fill=0)
        for i in range(n_points - 1):
            for j in range(n_vars):
                centroid[j] += points[i * n_vars + j] / Scalar[dtype](n_vars)

        var reflected = Array[Scalar[dtype], n_vars](fill=0)
        for j in range(n_vars):
            reflected[j] = (
                centroid[j] + centroid[j] - points[(n_points - 1) * n_vars + j]
            )
        var reflected_value = _evaluate_at[n_vars, f](reflected)

        if reflected_value < values[0]:
            var expanded = Array[Scalar[dtype], n_vars](fill=0)
            for j in range(n_vars):
                expanded[j] = centroid[j] + 2 * (reflected[j] - centroid[j])
            var expanded_value = _evaluate_at[n_vars, f](expanded)
            if expanded_value < reflected_value:
                _replace_worst[n_vars, n_points](points, expanded)
                values[n_points - 1] = expanded_value
            else:
                _replace_worst[n_vars, n_points](points, reflected)
                values[n_points - 1] = reflected_value
            continue

        if reflected_value < values[n_points - 2]:
            _replace_worst[n_vars, n_points](points, reflected)
            values[n_points - 1] = reflected_value
            continue

        # Contract toward whichever of the reflection and the worst point
        # is better, which is what keeps a contraction from stepping the
        # wrong way across a valley.
        var toward_reflection = reflected_value < values[n_points - 1]
        var contracted = Array[Scalar[dtype], n_vars](fill=0)
        for j in range(n_vars):
            var target = reflected[j] if toward_reflection else points[
                (n_points - 1) * n_vars + j
            ]
            contracted[j] = centroid[j] + 0.5 * (target - centroid[j])
        var contracted_value = _evaluate_at[n_vars, f](contracted)

        if contracted_value < min(reflected_value, values[n_points - 1]):
            _replace_worst[n_vars, n_points](points, contracted)
            values[n_points - 1] = contracted_value
            continue

        # Nothing helped: shrink the whole simplex toward the best point.
        for i in range(1, n_points):
            for j in range(n_vars):
                points[i * n_vars + j] = points[j] + 0.5 * (
                    points[i * n_vars + j] - points[j]
                )
            values[i] = _evaluate[n_vars, f](points, i)

    var best = Array[Scalar[dtype], n_vars](fill=0)
    for j in range(n_vars):
        best[j] = points[j]

    var seeded = Array[Gradient[_P, n_vars], n_vars](
        fill=Gradient[_P, n_vars].constant(0.0)
    )
    for i in range(n_vars):
        seeded[i] = Gradient[_P, n_vars].variable(best[i], i)
    var evaluated = f[Gradient[_P, n_vars]](seeded^)
    var grad_norm: Scalar[dtype] = 0
    for i in range(n_vars):
        grad_norm = max(grad_norm, abs(evaluated.grad[i]))

    return ArrayMinimizeResult[n_vars, dtype](
        best^, values[0], grad_norm, iteration, converged
    )


def minimize[
    n_vars: Int,
    f: def[U: FloatLike](Array[U, n_vars]) thin -> U,
    method: StaticString = "bfgs",
    dtype: DType = DType.float64,
](
    x0: Array[Scalar[dtype], n_vars],
    tol: Optional[Scalar[dtype]] = None,
    max_iter: Optional[Int] = None,
) raises -> ArrayMinimizeResult[n_vars, dtype] where dtype.is_floating_point():
    """Minimize `f` from `x0`. `scipy.optimize.minimize`.

    The SciPy-shaped entry point over the minimizers in this module, with
    SciPy's own method spelling:

    | `method` | Runs | Uses the gradient |
    | --- | --- | --- |
    | `"bfgs"` (default) | `bfgs` | yes, exactly, plus an `n x n` inverse Hessian |
    | `"cg"` | `cg` | yes, exactly, no matrix |
    | `"nelder-mead"` | `nelder_mead` | no, on purpose |

    Each is also callable directly under its own name, and that is the
    better spelling when the method is not a choice the caller is making --
    `bfgs[2, rosenbrock](start)` says which algorithm runs without a reader
    resolving a string.

    **`tol` and `max_iter` default per method, not globally.** Passing
    nothing gives each method the default its own docstring documents, and
    that is deliberate: the three do not measure the same quantity. `bfgs`
    and `cg` test `max|grad| < 1e-8`; `nelder_mead` tests the spread of
    function values across the simplex against `1e-10`, because a method
    with no derivative has nothing else to look at. A single shared default
    would silently change one method's stopping rule, so there is no
    `tol: Float64 = 1e-8` here.

    **An unrecognized `method` raises rather than failing to compile**, and
    that is a Mojo limitation rather than a choice. `method` is a
    compile-time parameter and `comptime if method == "bfgs"` dispatches on
    it fine, but a `where` clause listing the alternatives cannot be
    discharged: both the `StringLiteral` -> `StaticString` conversion and
    `StringSpan.__eq__` are non-builtin calls, which constraint evaluation
    refuses. Nor can the unreachable branch reject the value at compile time
    -- an untaken `comptime if` branch is still constraint-checked, so a
    deliberately unsatisfiable call there rejects the *valid* methods too.
    What is left is this: a typo is an `Error` naming the bad method on the
    first call, never a silent fallthrough to a different algorithm.
    """
    comptime if method == "bfgs":
        return bfgs[n_vars, f, dtype=dtype](
            x0,
            tol.value() if tol else _FLAT_TOL[dtype, 1e-8],
            max_iter.value() if max_iter else 200,
        )
    elif method == "cg":
        return cg[n_vars, f, dtype=dtype](
            x0,
            tol.value() if tol else _FLAT_TOL[dtype, 1e-8],
            max_iter.value() if max_iter else 200,
        )
    elif method == "nelder-mead":
        return nelder_mead[n_vars, f, dtype=dtype](
            x0,
            tol.value() if tol else _ROOT_TOL[dtype, 1e-10],
            max_iter.value() if max_iter else 1000,
        )
    else:
        raise Error(
            "minimize: unknown method '",
            method,
            "'; expected 'bfgs', 'cg' or 'nelder-mead'",
        )


def _slope_along[
    dtype: DType,
    //,
    n_vars: Int,
    f: def[U: FloatLike](Array[U, n_vars]) thin -> U,
](
    x: Array[Scalar[dtype], n_vars],
    direction: Array[Scalar[dtype], n_vars],
    alpha: Scalar[dtype],
    mut value: Scalar[dtype],
) -> Scalar[dtype] where dtype.is_floating_point():
    """`phi'(alpha)` for `phi(alpha) = f(x + alpha * direction)`, with
    `phi(alpha)` left in `value`.

    One `Gradient` evaluation gives both, so a line search that needs the
    slope costs no more than one that needs only the value -- which is what
    makes a Wolfe search affordable here and is the reason `_wolfe_step`
    exists rather than a cheaper backtracking loop.
    """
    var trial = Array[Scalar[dtype], n_vars](fill=0)
    for i in range(n_vars):
        trial[i] = x[i] + alpha * direction[i]
    var grad = Array[Scalar[dtype], n_vars](fill=0)
    value = _value_and_grad[n_vars, f](trial, grad)
    var slope: Scalar[dtype] = 0
    for i in range(n_vars):
        slope += grad[i] * direction[i]
    return slope


def _wolfe_step[
    dtype: DType,
    //,
    n_vars: Int,
    f: def[U: FloatLike](Array[U, n_vars]) thin -> U,
](
    x: Array[Scalar[dtype], n_vars],
    direction: Array[Scalar[dtype], n_vars],
    f_x: Scalar[dtype],
    directional: Scalar[dtype],
    first_guess: Scalar[dtype],
) -> Scalar[dtype] where dtype.is_floating_point():
    """A step length satisfying the **strong Wolfe** conditions, or `0` if
    none was found. Nocedal & Wright algorithms 3.5 and 3.6.

    Two conditions, and `cg` needs both where `bfgs` needs only the first:

    - **Armijo** (`c1 = 1e-4`): the step must reduce `f` by at least a
      fraction of what the slope predicted. This alone is what `bfgs`
      backtracks for, and it is enough there because `H` supplies the scale
      of a good step.
    - **Curvature** (`c2 = 0.1`): the slope at the new point must be
      flatter than at the old one, `|phi'(a)| <= c2 * |phi'(0)|`. Nonlinear
      CG needs this. Without it the Polak-Ribiere direction is not
      guaranteed to be a descent direction at all, and in practice the
      steps collapse: a backtracking search only ever *shortens* a trial
      step, so once CG needs a longer one -- which it does in a curved
      valley, having no curvature model to lengthen it for free -- it stalls
      with the gradient still large. `c2 = 0.1` rather than BFGS's usual
      `0.9` is the standard CG choice, and it is the tighter one.

    The shape is the textbook two-phase search: **bracket** by increasing
    the trial step until an interval known to contain an acceptable point
    appears, then **zoom** into that interval by bisection. Bisection rather
    than interpolation on purpose -- it cannot produce a point outside the
    bracket, and the extra iterations are cheap next to an evaluation of
    `f`.
    """
    comptime c1 = 1e-4
    comptime c2 = 0.1

    var lo: Scalar[dtype] = 0
    var lo_value = f_x
    var hi: Scalar[dtype] = 0
    var bracketed = False

    var previous = Scalar[dtype](0)
    var previous_value = f_x
    var alpha = first_guess

    # Phase 1: bracket.
    for attempt in range(40):
        var value = f_x
        var slope = _slope_along[n_vars, f](x, direction, alpha, value)

        if value > f_x + c1 * alpha * directional or (
            attempt > 0 and value >= previous_value
        ):
            # `alpha` is too long: an acceptable point lies between the
            # previous trial and this one.
            lo = previous
            lo_value = previous_value
            hi = alpha
            bracketed = True
            break
        if abs(slope) <= -c2 * directional:
            return alpha
        if slope >= 0:
            # The slope has turned uphill, so the minimum along the ray was
            # passed; the bracket is this interval reversed.
            lo = alpha
            lo_value = value
            hi = previous
            bracketed = True
            break
        previous = alpha
        previous_value = value
        alpha = alpha * 2

    if not bracketed:
        return 0

    # Phase 2: zoom.
    for _ in range(60):
        var mid = (lo + hi) / 2
        if mid <= 0:
            return 0
        var value = f_x
        var slope = _slope_along[n_vars, f](x, direction, mid, value)

        if value > f_x + c1 * mid * directional or value >= lo_value:
            hi = mid
        else:
            if abs(slope) <= -c2 * directional:
                return mid
            if slope * (hi - lo) >= 0:
                hi = lo
            lo = mid
            lo_value = value

    # The bracket collapsed without meeting the curvature condition. `lo` is
    # still an Armijo-acceptable point whenever it is not the origin, so
    # return it rather than reporting failure on a step that does decrease
    # the objective.
    return lo


def root[
    n: Int,
    f: def[U: FloatLike](Array[U, n]) thin -> Array[U, n],
    method: StaticString = "lm",
    dtype: DType = DType.float64,
](
    x0: Array[Scalar[dtype], n],
    tol: Optional[Scalar[dtype]] = None,
    max_iter: Optional[Int] = None,
) raises -> ArrayMinimizeResult[n, dtype] where dtype.is_floating_point():
    """Solve `f(x) = 0` for a vector `x`. `scipy.optimize.root`.

    `"lm"`, the only method, is `least_squares` applied to `f` itself: a
    square system's root is exactly a zero of `sum(f(x)**2)`, and
    Levenberg-Marquardt is the method that gets there from a poor start
    where a plain Newton step diverges. This is a genuine reuse rather than
    a second implementation -- the Jacobian is `f` evaluated once at
    `Gradient[_P, n]`, exactly as it is there, so there is no `jac`
    argument here either.

    **Check `f_x`, not `converged`.** The convergence test is
    `max|J.T f| < tol`, the first-order condition for a *minimum* of the sum
    of squares, and a system with no root still has such minima -- the
    nearest point where the residual norm stops falling. So `f_x`, the cost
    `sum(f(x)**2) / 2`, is the field that distinguishes them: near zero
    means a root was found, materially above zero means the iteration
    reached the closest it can get and there is no solution there.

    What actually happens on a rootless system is the second failure mode
    rather than the first, and it is worth knowing which. At a minimum where
    the cost is `O(1)`, successive steps improve it by `O(eps)` relative,
    which is below what a `float64` comparison can see -- so the damping
    loop stops finding a step it can call an improvement and returns
    `converged=False` at the stalled point. Either way the answer is in
    `f_x`; `converged` alone will not tell a root from the nearest thing to
    one.

    `"hybr"`, SciPy's default -- Powell's hybrid dogleg -- is not here yet.
    It maintains a trust region rather than a damping parameter, which is a
    different step-acceptance policy and not a variation on this one.

    See `minimize` for why an unrecognized `method` raises rather than
    failing to compile.
    """
    comptime _P = Scalar[dtype]
    comptime if method == "lm":
        return least_squares[n, n, f, dtype=dtype](
            x0,
            tol.value() if tol else _FLAT_TOL[dtype, 1e-10],
            max_iter.value() if max_iter else 100,
        )
    else:
        raise Error(
            "root: unknown method '",
            method,
            "'; expected 'lm'. 'hybr' is not implemented -- see the docstring.",
        )


def _value_and_grad[
    dtype: DType,
    //,
    n_vars: Int,
    f: def[U: FloatLike](Array[U, n_vars]) thin -> U,
](
    x: Array[Scalar[dtype], n_vars], mut grad: Array[Scalar[dtype], n_vars]
) -> Scalar[dtype] where dtype.is_floating_point():
    """`f(x)` and every partial derivative at `x`, from one evaluation.

    The whole point of the conformer tier in one function: seeding each
    coordinate as a `Gradient[_P, n_vars]` variable and calling `f` once
    returns the value and all `n_vars` partials by the chain rule, exactly.
    A forward difference would cost `n_vars + 1` calls and cap accuracy near
    `sqrt(eps)`.

    `grad` is filled in place rather than returned beside the value because
    a caller that already owns the destination -- which every driver here
    does, across iterations -- should not allocate a second one per step.
    """
    comptime _P = Scalar[dtype]
    var seeded = Array[Gradient[_P, n_vars], n_vars](
        fill=Gradient[_P, n_vars].constant(0.0)
    )
    for i in range(n_vars):
        seeded[i] = Gradient[_P, n_vars].variable(x[i], i)
    var evaluated = f[Gradient[_P, n_vars]](seeded^)
    for i in range(n_vars):
        grad[i] = evaluated.grad[i]
    return evaluated.value


def _evaluate_at[
    dtype: DType,
    //,
    n_vars: Int,
    f: def[U: FloatLike](Array[U, n_vars]) thin -> U,
](x: Array[Scalar[dtype], n_vars]) -> Scalar[
    dtype
] where dtype.is_floating_point():
    comptime _P = Scalar[dtype]
    var as_plain = Array[_P, n_vars](fill=_P.constant(0.0))
    for i in range(n_vars):
        as_plain[i] = x[i]
    return f[_P](as_plain^)


def _evaluate[
    dtype: DType,
    //,
    n_vars: Int,
    f: def[U: FloatLike](Array[U, n_vars]) thin -> U,
](points: Array[Scalar[dtype], (n_vars + 1) * n_vars], row: Int) -> Scalar[
    dtype
] where dtype.is_floating_point():
    comptime _P = Scalar[dtype]
    var as_plain = Array[_P, n_vars](fill=_P.constant(0.0))
    for i in range(n_vars):
        as_plain[i] = points[row * n_vars + i]
    return f[_P](as_plain^)


def _replace_worst[
    dtype: DType, //, n_vars: Int, n_points: Int
](
    mut points: Array[Scalar[dtype], n_points * n_vars],
    x: Array[Scalar[dtype], n_vars],
) where dtype.is_floating_point():
    for j in range(n_vars):
        points[(n_points - 1) * n_vars + j] = x[j]


def _lm_step[
    dtype: DType, //, n_params: Int, n_resid: Int
](
    jacobian: Array[Scalar[dtype], n_resid * n_params],
    residual: Array[Scalar[dtype], n_resid],
    damping: Scalar[dtype],
) -> Array[Scalar[dtype], n_params] where dtype.is_floating_point():
    """The Levenberg-Marquardt step: solve `(J.T J + damping * diag(J.T J))
    d = -J.T r`.

    The damping is applied as a multiple of each diagonal entry rather than
    of the identity, which makes the step invariant to rescaling a
    parameter -- fitting a rate in seconds and in milliseconds then takes
    the same path. A small absolute term is added as well, since a
    parameter the residuals do not depend on at all has a zero diagonal
    that no multiple of itself can lift.
    """
    comptime _P = Scalar[dtype]
    var normal = Array[_P, n_params * n_params](fill=_P.constant(0.0))
    var gradient = Array[_P, n_params](fill=_P.constant(0.0))

    for i in range(n_params):
        for j in range(n_params):
            var total: Scalar[dtype] = 0
            for k in range(n_resid):
                total += jacobian[k * n_params + i] * jacobian[k * n_params + j]
            normal[i * n_params + j] = total
        var slope: Scalar[dtype] = 0
        for k in range(n_resid):
            slope += jacobian[k * n_params + i] * residual[k]
        gradient[i] = -slope

    for i in range(n_params):
        var diagonal = normal[i * n_params + i]
        normal[i * n_params + i] = diagonal * (1 + damping) + 1e-12

    # Positive definite by construction once damped, so Cholesky needs no
    # pivoting and the unpivoted factorization is exact for it.
    var factor = cholesky[_P, n_params](normal)
    var step = cholesky_solve[_P, n_params](factor, gradient)

    var out = Array[Scalar[dtype], n_params](fill=0)
    for i in range(n_params):
        out[i] = step[i]
    return out^


def least_squares[
    n_params: Int,
    n_resid: Int,
    residuals: def[U: FloatLike](Array[U, n_params]) thin -> Array[U, n_resid],
    dtype: DType = DType.float64,
](
    x0: Array[Scalar[dtype], n_params],
    tol: Scalar[dtype] = _FLAT_TOL[dtype, 1e-10],
    max_iter: Int = 100,
) -> ArrayMinimizeResult[n_params, dtype] where dtype.is_floating_point():
    """Minimize `sum(residuals(x)**2) / 2` by Levenberg-Marquardt.
    `scipy.optimize.least_squares`.

    **The Jacobian is exact, and it costs one evaluation.** `residuals` is
    called at `Gradient[_P, n_params]`, so every residual comes back
    carrying all `n_params` of its partial derivatives -- the entire
    `n_resid x n_params` Jacobian from a single call, by the chain rule.
    SciPy's default is a forward difference costing `n_params + 1` calls
    and capping accuracy near `sqrt(eps)`; there is no step size here to
    choose and nothing to trade off.

    Levenberg-Marquardt interpolates between Gauss-Newton and gradient
    descent by damping the normal equations. A step that reduces the cost
    is accepted and the damping is relaxed, moving toward Gauss-Newton's
    quadratic convergence; a step that does not is rejected and the damping
    raised, shortening the step toward the gradient direction. That is what
    makes it converge from a poor starting point where plain Gauss-Newton
    diverges.

    Convergence is `max|J.T r| < tol`, the same first-order condition
    `bfgs` uses, reported in `ArrayMinimizeResult.grad_norm`. `f_x` is the cost
    `sum(r**2) / 2`, matching what SciPy reports rather than the raw sum.

    Bounds, robust loss functions and a sparse Jacobian are all out of
    scope. Bounds in particular would need an active-set or trust-region
    treatment rather than a clamp, since clamping an LM step silently
    breaks the step's own model of the cost.
    """
    comptime _P = Scalar[dtype]
    var x = x0.copy()
    var cost: Scalar[dtype] = 0
    var grad_norm: Scalar[dtype] = 0
    var damping: Scalar[dtype] = 1e-3

    for iteration in range(max_iter):
        var seeded = Array[Gradient[_P, n_params], n_params](
            fill=Gradient[_P, n_params].constant(0.0)
        )
        for i in range(n_params):
            seeded[i] = Gradient[_P, n_params].variable(x[i], i)
        var evaluated = residuals[Gradient[_P, n_params]](seeded^)

        var residual = Array[Scalar[dtype], n_resid](fill=0)
        var jacobian = Array[Scalar[dtype], n_resid * n_params](fill=0)
        cost = 0
        for k in range(n_resid):
            residual[k] = evaluated[k].value
            cost += residual[k] * residual[k]
            for j in range(n_params):
                jacobian[k * n_params + j] = evaluated[k].grad[j]
        cost = cost / 2

        grad_norm = 0
        for j in range(n_params):
            var slope: Scalar[dtype] = 0
            for k in range(n_resid):
                slope += jacobian[k * n_params + j] * residual[k]
            grad_norm = max(grad_norm, abs(slope))
        if grad_norm < tol:
            return ArrayMinimizeResult[n_params, dtype](
                x^, cost, grad_norm, iteration, True
            )

        var accepted = False
        var candidate = Array[Scalar[dtype], n_params](fill=0)
        for _ in range(30):
            var step = _lm_step[n_params, n_resid](jacobian, residual, damping)
            for i in range(n_params):
                candidate[i] = x[i] + step[i]

            var as_plain = Array[_P, n_params](fill=_P.constant(0.0))
            for i in range(n_params):
                as_plain[i] = candidate[i]
            var trial = residuals[_P](as_plain^)
            var trial_cost: Scalar[dtype] = 0
            for k in range(n_resid):
                trial_cost += trial[k] * trial[k]
            trial_cost = trial_cost / 2

            if trial_cost < cost:
                accepted = True
                damping = max(damping / 3, 1e-12)
                break
            damping = damping * 3
        if not accepted:
            return ArrayMinimizeResult[n_params, dtype](
                x^, cost, grad_norm, iteration + 1, False
            )

        for i in range(n_params):
            x[i] = candidate[i]

    return ArrayMinimizeResult[n_params, dtype](
        x^, cost, grad_norm, max_iter, False
    )


def curve_fit[
    n_params: Int,
    n_points: Int,
    model: def[U: FloatLike](U, Array[U, n_params]) thin -> U,
    dtype: DType = DType.float64,
](
    xdata: Array[Scalar[dtype], n_points],
    ydata: Array[Scalar[dtype], n_points],
    p0: Array[Scalar[dtype], n_params],
    tol: Scalar[dtype] = _FLAT_TOL[dtype, 1e-10],
    max_iter: Int = 100,
) -> ArrayMinimizeResult[n_params, dtype] where dtype.is_floating_point():
    """Fit `model(x, params)` to `(xdata, ydata)` by least squares.
    `scipy.optimize.curve_fit`, first return value.

    The residuals are `model(x_i, p) - y_i`, so this is `least_squares` for
    the case that motivates it, with the data supplied at run time. It is a
    separate function rather than a wrapper because `least_squares` takes
    its residuals as a compile-time parameter, which a non-capturing
    function cannot reach runtime data through; here the data is an
    argument to the fit and the model never has to see it.

    `model` is an ordinary `FloatLike` kernel -- the same one that
    evaluates the fitted curve afterward at `Plain` -- and this evaluates
    it at `Gradient` to get the exact Jacobian in one call per point. The
    `x` argument is passed as a constant, so only the parameters carry
    derivatives.

    The parameter covariance SciPy returns second is not computed. It is
    `(J.T J)^-1` scaled by the residual variance, which needs an
    assumption about the noise that belongs to the caller's problem rather
    than to the fit.
    """
    comptime _P = Scalar[dtype]
    var p = p0.copy()
    var cost: Scalar[dtype] = 0
    var grad_norm: Scalar[dtype] = 0
    var damping: Scalar[dtype] = 1e-3

    for iteration in range(max_iter):
        var seeded = Array[Gradient[_P, n_params], n_params](
            fill=Gradient[_P, n_params].constant(0.0)
        )
        for i in range(n_params):
            seeded[i] = Gradient[_P, n_params].variable(p[i], i)

        var residual = Array[Scalar[dtype], n_points](fill=0)
        var jacobian = Array[Scalar[dtype], n_points * n_params](fill=0)
        cost = 0
        for k in range(n_points):
            var at = Gradient[_P, n_params].constant(0.0)
            at.value = xdata[k]
            var predicted = model[Gradient[_P, n_params]](at^, seeded.copy())
            residual[k] = predicted.value - ydata[k]
            cost += residual[k] * residual[k]
            for j in range(n_params):
                jacobian[k * n_params + j] = predicted.grad[j]
        cost = cost / 2

        grad_norm = 0
        for j in range(n_params):
            var slope: Scalar[dtype] = 0
            for k in range(n_points):
                slope += jacobian[k * n_params + j] * residual[k]
            grad_norm = max(grad_norm, abs(slope))
        if grad_norm < tol:
            return ArrayMinimizeResult[n_params, dtype](
                p^, cost, grad_norm, iteration, True
            )

        var accepted = False
        var candidate = Array[Scalar[dtype], n_params](fill=0)
        for _ in range(30):
            var step = _lm_step[n_params, n_points](jacobian, residual, damping)
            for i in range(n_params):
                candidate[i] = p[i] + step[i]

            var as_plain = Array[_P, n_params](fill=_P.constant(0.0))
            for i in range(n_params):
                as_plain[i] = candidate[i]
            var trial_cost: Scalar[dtype] = 0
            for k in range(n_points):
                var difference = model[_P](xdata[k], as_plain.copy()) - ydata[k]
                trial_cost += difference * difference
            trial_cost = trial_cost / 2

            if trial_cost < cost:
                accepted = True
                damping = max(damping / 3, 1e-12)
                break
            damping = damping * 3
        if not accepted:
            return ArrayMinimizeResult[n_params, dtype](
                p^, cost, grad_norm, iteration + 1, False
            )

        for i in range(n_params):
            p[i] = candidate[i]

    return ArrayMinimizeResult[n_params, dtype](
        p^, cost, grad_norm, max_iter, False
    )
