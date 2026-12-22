"""Nonlinear least squares over `numax.core.tensor.Tensor`.

**This module is tier 2.** It iterates to a tolerance and its driver loop
runs on the host, so nothing here is launchable inside a kernel body.
`numax.optimize`'s `Array` tier is the `FloatLike` tier; this one is `Plain`-only and
exists for fits whose residual vector is too large to sit in registers.

## Why the Jacobian is an argument here and not there

`numax.optimize.least_squares` takes no Jacobian: it evaluates the
residuals at `Gradient[_P, n_params]`, and every residual comes back
carrying all `n_params` partial derivatives, so one call produces the exact
Jacobian by the chain rule.

That is structurally unavailable at this tier. A `Tensor` owns a
`DeviceBuffer[dtype]` and `DType` is MAX's closed enum of machine scalars,
so no conformer -- `Gradient` included -- can live in one. The choice is
therefore between a caller-supplied Jacobian and a finite difference, and
this tier takes the Jacobian: a forward difference would cost `n_params + 1`
residual evaluations and cap accuracy near `sqrt(eps)`, which is a silent
accuracy regression against the sibling function of the same name. Supplying
`J` explicitly keeps the two tiers honest about being the same algorithm on
different data.

## The algorithm

Levenberg-Marquardt, the same as the `Array` tier: a step that reduces the
cost is accepted and the damping relaxed, moving toward Gauss-Newton's
quadratic convergence; a step that does not is rejected and the damping
raised, shortening the step toward the gradient direction. That is what
converges from a poor start where plain Gauss-Newton diverges.

The damped step is solved as an **augmented least-squares problem** rather
than through the normal equations:

```
min || [ J        ] d  +  [ r ] ||
    || [ sqrt(l) I]       [ 0 ] ||
```

which `numax.linalg.lstsq` answers with a blocked, device-resident
Householder QR. The normal equations `(J^T J + l I) d = -J^T r` would square
the condition number of `J` and throw away half the significant digits of an
ill-conditioned fit; the augmented form has the same solution and the
conditioning of `J` itself.

**Where the work is.** The cost, the gradient norm and the assembly of the
augmented matrix are host-side walks over `n_resid * n_params` elements.
The QR is `O((m + n) n^2)` and goes to the device. So this tier pays for
itself when the residual vector is long -- many data points against few
parameters, which is the shape a fit usually has -- and not when it is
short. For a handful of residuals the `Array` tier is both faster and
differentiable.

Bounds, robust losses and sparse Jacobians are out of scope, the same
scope the `Array` tier states.
"""

from numax.core._repr import write_struct
from std.math import sqrt as _sqrt

from max.gpu.host import DeviceContext

from ..core.ops import multiply, negative, subtract
from ..core.tensorlike import TensorLike, dim
from ..core.tensor import (
    _canonical,
    _same_order,
    Static,
    concatenate,
    eye,
    transpose,
    vstack,
)
from ..linalg.blas import dot, matvec
from ..linalg.qr import lstsq

from .common import _as_tensor
from std.collections import Array
from ._array.optimize import ArrayMinimizeResult
from ..core.numeric import FloatLike
from ._array.optimize import _FLAT_TOL
from ._array.optimize import curve_fit as _array_curve_fit
from ._array.optimize import least_squares as _array_least_squares


struct FitResult[dtype: DType, n_params: Int](Movable, Writable):
    """What a `Tensor`-tier fit returns.

    `x` is the parameter vector, `cost` is `sum(r**2) / 2` at it (SciPy's
    convention rather than the raw sum), and `grad_norm` is `max|J^T r|`,
    the first-order condition the convergence test actually looks at.

    Movable but not `Copyable`: `x` owns a `DeviceBuffer`.
    """

    var x: Static[Self.dtype, Self.n_params]
    var cost: Float64
    var grad_norm: Float64
    var iterations: Int
    var converged: Bool

    def __init__(
        out self,
        var x: Static[Self.dtype, Self.n_params],
        cost: Float64,
        grad_norm: Float64,
        iterations: Int,
        converged: Bool,
    ):
        """Field-wise, spelled out because a `Movable`-only struct gets no
        generated one: `x` owns a `DeviceBuffer` and so cannot be copied."""
        self.x = x^
        self.cost = cost
        self.grad_norm = grad_norm
        self.iterations = iterations
        self.converged = converged

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


def _damped_step[
    dtype: DType, n_resid: Int, n_params: Int, gpu: Bool, block: Int
](
    jacobian: List[Float64],
    residual: List[Float64],
    damping: Float64,
    ctx: DeviceContext.Unknown,
) raises -> List[Float64] where (
    dtype.is_floating_point()
    and n_resid + n_params >= n_params
    and n_params >= 1
):
    """The Levenberg-Marquardt step, through the augmented least-squares
    system rather than the normal equations.

    `[J; sqrt(damping) I] d = [-r; 0]`, handed to `numax.linalg.lstsq`. The
    assembly is host-side and the solve is not; see the module docstring on
    where the work sits.
    """
    comptime rows = n_resid + n_params
    var scale = _sqrt(damping)

    var entries = List[Scalar[dtype]](capacity=rows * n_params)
    for k in range(n_resid):
        for j in range(n_params):
            entries.append(Scalar[dtype](jacobian[k * n_params + j]))
    for i in range(n_params):
        for j in range(n_params):
            entries.append(Scalar[dtype](scale if i == j else 0.0))

    var rhs = List[Scalar[dtype]](capacity=rows)
    for k in range(n_resid):
        rhs.append(Scalar[dtype](-residual[k]))
    for _ in range(n_params):
        rhs.append(Scalar[dtype](0))

    var a = Static[dtype, rows, n_params](entries^, ctx)
    var b = Static[dtype, rows](rhs^, ctx)
    var solved = lstsq[gpu=gpu, block=block](a, b).to_host()

    var step = List[Float64](capacity=n_params)
    for j in range(n_params):
        step.append(Float64(solved[j]))
    return step^


def _cost_of(residual: List[Float64], count: Int) -> Float64:
    """`sum(r**2) / 2`, SciPy's convention for the least-squares cost."""
    var total = 0.0
    for k in range(count):
        total += residual[k] * residual[k]
    return total / 2


def _cost_device[
    dtype: DType, m: Int
](r: Static[dtype, m]) raises -> Float64 where dtype.is_floating_point():
    """`sum(r**2) / 2` as one device dot product."""
    return Float64(dot[gpu=True](r, r)) / 2


def _grad_norm_device[
    dtype: DType, m: Int, p: Int
](j: Static[dtype, m, p], r: Static[dtype, m]) raises -> Float64:
    """`max|J^T r|`: `J^T r` on the device, `p` numbers back."""
    var slope = matvec[gpu=True](transpose[gpu=True](j), r).to_host()
    var largest = 0.0
    for k in range(p):
        largest = max(largest, abs(Float64(slope[k])))
    return largest


def _damped_step_device[
    dtype: DType, m: Int, p: Int, block: Int
](
    j: Static[dtype, m, p],
    r: Static[dtype, m],
    damping: Float64,
    ctx: DeviceContext.Unknown,
) raises -> List[Float64] where (
    dtype.is_floating_point() and m + p >= p and p >= 1
):
    """`_damped_step` with `[J; sqrt(damping) I]` and `[-r; 0]` assembled on
    the device and solved by `lstsq[gpu=True]`; the `p`-long step comes
    back, the rest never leaves."""
    var scaled = multiply[gpu=True](
        eye[p, dtype](ctx), Scalar[dtype](_sqrt(damping))
    )
    var a = vstack[gpu=True](j, scaled)
    var rhs = concatenate[gpu=True](
        negative[gpu=True](r), Static[dtype, p](ctx)
    )
    var solved = lstsq[gpu=True, block=block](a, rhs).to_host()
    var step = List[Float64](capacity=p)
    for k in range(p):
        step.append(Float64(solved[k]))
    return step^


def least_squares[
    T: TensorLike,
    dtype: DType,
    n_params: Int,
    //,
    n_resid: Int,
    residuals: def(
        Static[dtype, n_params], DeviceContext.Unknown
    ) raises thin -> Static[dtype, n_resid],
    jacobian: def(
        Static[dtype, n_params], DeviceContext.Unknown
    ) raises thin -> Static[dtype, n_resid, n_params],
    gpu: Bool = False,
    block: Int = 16,
](x0: T, tol: Float64 = 1e-10, max_iter: Int = 100) raises -> FitResult[
    dtype, n_params
] where (
    (
        dtype.is_floating_point()
        and T.dtype == dtype
        and dim[T, 0] == n_params
        and n_resid >= n_params
        and n_params >= 1
        # `_damped_step` restates this for `lstsq`; the solver does not carry a
        # caller's clause into a callee's own parameter list.
        and n_resid + n_params >= n_params
    )
    and T.LayoutType.rank == 1
    and T.LayoutType.all_dims_known
):
    """Minimize `sum(residuals(x)**2) / 2` by Levenberg-Marquardt.
    `scipy.optimize.least_squares` over `Tensor`.

    `residuals` returns the `n_resid` vector at a parameter vector and
    `jacobian` the `n_resid x n_params` matrix of its partials. Both are
    compile-time parameters, so neither can capture run-time data -- pass a
    fit's data through `curve_fit` below, which takes it as an argument.

    `n_resid >= n_params` is a `where` clause: an underdetermined fit has a
    solution space rather than a solution, and the augmented system would
    hide that rather than report it.

    Convergence is `max|J^T r| < tol`, reported in `grad_norm`. A fit that
    runs out of iterations, or whose damping loop cannot find a downhill
    step, returns `converged=False` with the best parameters it reached
    rather than raising.

    `x0` is borrowed rather than consumed, and deliberately: it is what
    keeps the `DeviceContext` this fit allocates on alive for the whole
    loop. See `numax.optimize.common`.

    The module docstring says why the Jacobian is an argument here when the
    `Array` tier's `least_squares` takes none, and when to prefer which.

    Parameters:
        T: The tensor type of `x0`, a static rank-1 floating-point vector
            of `n_params` entries.
        n_resid: The length of the residual vector, at least `n_params`.
        residuals: The residual function, mapping `n_params` parameters to
            `n_resid` residuals.
        jacobian: The `n_resid x n_params` Jacobian of `residuals`.
        gpu: Keep the residuals, the Jacobian and the damped QR solve on
            the device `x0` lives on; a host-resident `x0` runs the host
            loop, whose `lstsq` still takes this flag.
        block: The panel width of the blocked QR in `numax.linalg.lstsq`.

    Args:
        x0: The starting parameters; borrowed, not consumed.
        tol: The convergence threshold on `max|J^T r|`.
        max_iter: The iteration cap.

    Returns:
        A `FitResult` with the parameters, the cost `sum(r**2) / 2`, the
        gradient norm, the iteration count, and whether `tol` was met.

    Raises:
        If `residuals`, `jacobian`, or the device-side least-squares solve
        raises.
    """
    var ctx = x0.context()
    var start = x0.to_host()
    var current = List[Float64](capacity=n_params)
    for j in range(n_params):
        current.append(Float64(start[j]))

    var cost = 0.0
    var grad_norm = 0.0
    var damping = 1e-3

    comptime if gpu:
        if not x0.on_host():
            # Device-resident: the residuals, the Jacobian and the damped
            # system stay on the device, and each iteration moves only the
            # `n_params` parameters and step plus a few scalars.
            for iteration in range(max_iter):
                var point = _as_tensor[dtype, n_params](current, ctx)
                var r = residuals(point, ctx)
                var jac = jacobian(point, ctx)
                cost = _cost_device(r)
                grad_norm = _grad_norm_device(jac, r)
                if grad_norm < tol:
                    return FitResult[dtype, n_params](
                        _as_tensor[dtype, n_params](current, ctx),
                        cost,
                        grad_norm,
                        iteration,
                        True,
                    )
                var accepted = False
                var candidate = List[Float64](capacity=n_params)
                for _ in range(30):
                    var step = _damped_step_device[block=block](
                        jac, r, damping, ctx
                    )
                    candidate = List[Float64](capacity=n_params)
                    for j in range(n_params):
                        candidate.append(current[j] + step[j])
                    var trial_point = _as_tensor[dtype, n_params](
                        candidate, ctx
                    )
                    if _cost_device(residuals(trial_point, ctx)) < cost:
                        accepted = True
                        damping = max(damping / 3, 1e-12)
                        break
                    damping = damping * 3
                if not accepted:
                    return FitResult[dtype, n_params](
                        _as_tensor[dtype, n_params](current, ctx),
                        cost,
                        grad_norm,
                        iteration + 1,
                        False,
                    )
                current = candidate^
            return FitResult[dtype, n_params](
                _as_tensor[dtype, n_params](current, ctx),
                cost,
                grad_norm,
                max_iter,
                False,
            )

    for iteration in range(max_iter):
        var point = _as_tensor[dtype, n_params](current, ctx)
        var r_host = residuals(point, ctx).to_host()
        var j_host = jacobian(point, ctx).to_host()

        var residual = List[Float64](capacity=n_resid)
        for k in range(n_resid):
            residual.append(Float64(r_host[k]))
        var jac = List[Float64](capacity=n_resid * n_params)
        for k in range(n_resid * n_params):
            jac.append(Float64(j_host[k]))

        cost = _cost_of(residual, n_resid)

        grad_norm = 0.0
        for j in range(n_params):
            var slope = 0.0
            for k in range(n_resid):
                slope += jac[k * n_params + j] * residual[k]
            grad_norm = max(grad_norm, abs(slope))
        if grad_norm < tol:
            return FitResult[dtype, n_params](
                _as_tensor[dtype, n_params](current, ctx),
                cost,
                grad_norm,
                iteration,
                True,
            )

        var accepted = False
        var candidate = List[Float64](capacity=n_params)

        for _ in range(30):
            var step = _damped_step[dtype, n_resid, n_params, gpu, block](
                jac, residual, damping, ctx
            )
            candidate = List[Float64](capacity=n_params)
            for j in range(n_params):
                candidate.append(current[j] + step[j])

            var trial_point = _as_tensor[dtype, n_params](candidate, ctx)
            var trial_r = residuals(trial_point, ctx).to_host()
            var trial = List[Float64](capacity=n_resid)
            for k in range(n_resid):
                trial.append(Float64(trial_r[k]))

            if _cost_of(trial, n_resid) < cost:
                accepted = True
                damping = max(damping / 3, 1e-12)
                break
            damping = damping * 3

        if not accepted:
            return FitResult[dtype, n_params](
                _as_tensor[dtype, n_params](current, ctx),
                cost,
                grad_norm,
                iteration + 1,
                False,
            )
        current = candidate^

    return FitResult[dtype, n_params](
        _as_tensor[dtype, n_params](current, ctx),
        cost,
        grad_norm,
        max_iter,
        False,
    )


def _curve_fit_device[
    dtype: DType,
    n_points: Int,
    n_params: Int,
    model: def(
        Static[dtype, n_points], Static[dtype, n_params], DeviceContext.Unknown
    ) raises thin -> Static[dtype, n_points],
    model_jacobian: def(
        Static[dtype, n_points], Static[dtype, n_params], DeviceContext.Unknown
    ) raises thin -> Static[dtype, n_points, n_params],
    block: Int,
](
    xdata: Static[dtype, n_points],
    observed: Static[dtype, n_points],
    var current: List[Float64],
    tol: Float64,
    max_iter: Int,
    ctx: DeviceContext.Unknown,
) raises -> FitResult[dtype, n_params] where (
    dtype.is_floating_point()
    and n_params >= 1
    and n_points + n_params >= n_params
):
    """`curve_fit`'s loop with the data, the residuals and the Jacobian
    device-resident; only the parameters, the step and scalars move."""
    var cost = 0.0
    var grad_norm = 0.0
    var damping = 1e-3
    for iteration in range(max_iter):
        var point = _as_tensor[dtype, n_params](current, ctx)
        var r = subtract[gpu=True](model(xdata, point, ctx), observed)
        var jac = model_jacobian(xdata, point, ctx)
        cost = _cost_device(r)
        grad_norm = _grad_norm_device(jac, r)
        if grad_norm < tol:
            return FitResult[dtype, n_params](
                _as_tensor[dtype, n_params](current, ctx),
                cost,
                grad_norm,
                iteration,
                True,
            )
        var accepted = False
        var candidate = List[Float64](capacity=n_params)
        for _ in range(30):
            var step = _damped_step_device[block=block](jac, r, damping, ctx)
            candidate = List[Float64](capacity=n_params)
            for j in range(n_params):
                candidate.append(current[j] + step[j])
            var trial_point = _as_tensor[dtype, n_params](candidate, ctx)
            var trial = subtract[gpu=True](
                model(xdata, trial_point, ctx), observed
            )
            if _cost_device(trial) < cost:
                accepted = True
                damping = max(damping / 3, 1e-12)
                break
            damping = damping * 3
        if not accepted:
            return FitResult[dtype, n_params](
                _as_tensor[dtype, n_params](current, ctx),
                cost,
                grad_norm,
                iteration + 1,
                False,
            )
        current = candidate^
    return FitResult[dtype, n_params](
        _as_tensor[dtype, n_params](current, ctx),
        cost,
        grad_norm,
        max_iter,
        False,
    )


def curve_fit[
    A: TensorLike,
    B: TensorLike,
    C: TensorLike,
    dtype: DType,
    n_points: Int,
    n_params: Int,
    //,
    model: def(
        Static[dtype, n_points], Static[dtype, n_params], DeviceContext.Unknown
    ) raises thin -> Static[dtype, n_points],
    model_jacobian: def(
        Static[dtype, n_points], Static[dtype, n_params], DeviceContext.Unknown
    ) raises thin -> Static[dtype, n_points, n_params],
    gpu: Bool = False,
    block: Int = 16,
](
    xdata: A, ydata: B, p0: C, tol: Float64 = 1e-10, max_iter: Int = 100
) raises -> FitResult[dtype, n_params] where (
    (
        dtype.is_floating_point()
        and A.dtype == dtype
        and dim[A, 0] == n_points
        and dim[C, 0] == n_params
        and n_points >= n_params
        and n_params >= 1
        and n_points + n_params >= n_params
    )
    and A.LayoutType.rank == 1
    and A.LayoutType.all_dims_known
    and B.dtype == dtype
    and B.LayoutType.rank == 1
    and B.LayoutType.all_dims_known
    and dim[B, 0] == n_points
    and C.dtype == dtype
    and C.LayoutType.rank == 1
    and C.LayoutType.all_dims_known
):
    """Fit `model(xdata, params)` to `ydata` by least squares.
    `scipy.optimize.curve_fit` over `Tensor`, first return value.

    `model` evaluates the whole curve at once -- `n_points` in, `n_points`
    out -- rather than a point at a time, because at this tier the data is
    already a tensor and a per-point call would be `n_points` launches.
    `model_jacobian` returns the partials of those values with respect to
    the parameters.

    This repeats `least_squares`'s loop rather than wrapping it, for the
    reason the `Array` tier's `curve_fit` records: `least_squares` takes its
    residuals as a compile-time parameter, and a non-capturing function
    cannot reach run-time data through one. Here the data is an argument to
    the fit and the model never has to close over it.

    Parameters:
        A: The tensor type of `xdata`, a length-`n_points` vector.
        B: The tensor type of `ydata`, the same length as `xdata`.
        C: The tensor type of `p0`, a length-`n_params` vector with
            `n_params <= n_points`.
        model: The whole-curve model, mapping `xdata` and the parameters to
            the `n_points` predicted values.
        model_jacobian: The `n_points x n_params` partials of `model` with
            respect to the parameters.
        gpu: Keep the data, the model evaluations and the damped QR solve
            on the device the data lives on; host-resident data runs the
            host loop, whose `lstsq` still takes this flag.
        block: The panel width of the blocked QR in `numax.linalg.lstsq`.

    Args:
        xdata: The independent-variable samples.
        ydata: The observed values at `xdata`.
        p0: The starting parameters.
        tol: The convergence threshold on `max|J^T r|`.
        max_iter: The iteration cap.

    Returns:
        A `FitResult` with the fitted parameters, the cost
        `sum(r**2) / 2`, the gradient norm, the iteration count, and
        whether `tol` was met.

    Raises:
        If `model`, `model_jacobian`, or the device-side least-squares
        solve raises.
    """
    var ctx = p0.context()
    var start = p0.to_host()
    comptime if gpu:
        if not xdata.on_host():
            var initial = List[Float64](capacity=n_params)
            for j in range(n_params):
                initial.append(Float64(start[j]))
            return _curve_fit_device[
                dtype, n_points, n_params, model, model_jacobian, block
            ](
                rebind_var[Static[dtype, n_points]](
                    _same_order(xdata, Static[dtype, n_points]._static_layout())
                ),
                _same_order(
                    _canonical[n_points, dtype=dtype](ydata),
                    Static[dtype, n_points]._static_layout(),
                ),
                initial^,
                tol,
                max_iter,
                ctx,
            )
    var observed = ydata.to_host[dtype]()
    var xdata_c = Static[dtype, n_points](xdata.to_host[dtype](), ctx)
    var current = List[Float64](capacity=n_params)
    for j in range(n_params):
        current.append(Float64(start[j]))

    var cost = 0.0
    var grad_norm = 0.0
    var damping = 1e-3

    for iteration in range(max_iter):
        var point = _as_tensor[dtype, n_params](current, ctx)
        var predicted = model(xdata_c, point, ctx).to_host()
        var j_host = model_jacobian(xdata_c, point, ctx).to_host()

        var residual = List[Float64](capacity=n_points)
        for k in range(n_points):
            residual.append(Float64(predicted[k]) - Float64(observed[k]))
        var jac = List[Float64](capacity=n_points * n_params)
        for k in range(n_points * n_params):
            jac.append(Float64(j_host[k]))

        cost = _cost_of(residual, n_points)

        grad_norm = 0.0
        for j in range(n_params):
            var slope = 0.0
            for k in range(n_points):
                slope += jac[k * n_params + j] * residual[k]
            grad_norm = max(grad_norm, abs(slope))
        if grad_norm < tol:
            return FitResult[dtype, n_params](
                _as_tensor[dtype, n_params](current, ctx),
                cost,
                grad_norm,
                iteration,
                True,
            )

        var accepted = False
        var candidate = List[Float64](capacity=n_params)

        for _ in range(30):
            var step = _damped_step[dtype, n_points, n_params, gpu, block](
                jac, residual, damping, ctx
            )
            candidate = List[Float64](capacity=n_params)
            for j in range(n_params):
                candidate.append(current[j] + step[j])

            var trial_point = _as_tensor[dtype, n_params](candidate, ctx)
            var trial_p = model(xdata_c, trial_point, ctx).to_host()
            var trial = List[Float64](capacity=n_points)
            for k in range(n_points):
                trial.append(Float64(trial_p[k]) - Float64(observed[k]))

            if _cost_of(trial, n_points) < cost:
                accepted = True
                damping = max(damping / 3, 1e-12)
                break
            damping = damping * 3

        if not accepted:
            return FitResult[dtype, n_params](
                _as_tensor[dtype, n_params](current, ctx),
                cost,
                grad_norm,
                iteration + 1,
                False,
            )
        current = candidate^

    return FitResult[dtype, n_params](
        _as_tensor[dtype, n_params](current, ctx),
        cost,
        grad_norm,
        max_iter,
        False,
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
    """The `Array`-tier overload: one problem in registers, generic over
    the `FloatLike` conformer. The algorithm and its bound are documented
    at `numax.optimize._array.optimize.curve_fit`.

    Parameters:
        n_params: The number of model parameters.
        n_points: The number of data points.
        model: The per-point model `model(x, params)`, generic over the
            `FloatLike` conformer so its Jacobian is read off `Gradient`.
        dtype: The floating-point element type.

    Args:
        xdata: The independent-variable samples.
        ydata: The observed values at `xdata`.
        p0: The starting parameters.
        tol: The convergence threshold on `max|J^T r|`; a dtype-scaled
            `1e-10` by default.
        max_iter: The iteration cap.

    Returns:
        An `ArrayMinimizeResult` with the fitted parameters and the cost
        `sum(r**2) / 2` at them.
    """
    return _array_curve_fit[
        n_params=n_params, n_points=n_points, model=model, dtype=dtype
    ](xdata, ydata, p0, tol, max_iter)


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
    """The `Array`-tier overload: one problem in registers, generic over
    the `FloatLike` conformer. The algorithm and its bound are documented
    at `numax.optimize._array.optimize.least_squares`.

    Parameters:
        n_params: The number of parameters.
        n_resid: The number of residuals.
        residuals: The residual function, generic over the `FloatLike`
            conformer so its Jacobian is read off `Gradient`.
        dtype: The floating-point element type.

    Args:
        x0: The starting parameters.
        tol: The convergence threshold on `max|J^T r|`; a dtype-scaled
            `1e-10` by default.
        max_iter: The iteration cap.

    Returns:
        An `ArrayMinimizeResult` with the parameters and the cost
        `sum(r**2) / 2` at them.
    """
    return _array_least_squares[
        n_params=n_params, n_resid=n_resid, residuals=residuals, dtype=dtype
    ](x0, tol, max_iter)
