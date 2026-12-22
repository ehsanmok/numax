"""Stiff ODE system solvers: 3-stage 5th-order L-stable `Radau` IIA and
variable-order 1-5 `BDF` (`scipy.integrate.solve_ivp(..., method="Radau"|"BDF")`).

**This module is tier 2**: adaptive implicit steppers for stiff ODE systems
`dy/dt = f(t, y)` over host `List[Float64]` / `Dynamic[DType.float64, 1]`
states, using finite-difference Jacobians and modified Newton iterations with
reused LU factorizations.

## The MAX gate

MAX has no implicit ODE integrators. **Extend.**
"""

from numax.core._repr import write_struct
from layout.layout import row_major
from max.gpu.host import DeviceContext
from std.math import sqrt as _sqrt

from ..core.tensor import Dynamic, _dyn_shape, _same_order, asarray


struct StiffIVPResult(Movable, Writable):
    """Solution returned by `solve_ivp_radau` and `solve_ivp_bdf`.

    `t` holds the `m` output times (`Dynamic[DType.float64, 1]`), `y` holds the
    `n x m` states (row `i` = component `i`, column `j` = time `t[j]`,
    matching SciPy's `OdeResult.y` layout!).
    """

    var t: Dynamic[DType.float64, 1]
    var y: Dynamic[DType.float64, 2]
    var nfev: Int
    var njev: Int
    var nlu: Int
    var accepted: Int
    var rejected: Int
    var success: Bool
    var message: String

    def __init__(
        out self,
        var t: Dynamic[DType.float64, 1],
        var y: Dynamic[DType.float64, 2],
        nfev: Int,
        njev: Int,
        nlu: Int,
        accepted: Int,
        rejected: Int,
        success: Bool,
        message: String,
    ):
        self.t = t^
        self.y = y^
        self.nfev = nfev
        self.njev = njev
        self.nlu = nlu
        self.accepted = accepted
        self.rejected = rejected
        self.success = success
        self.message = message

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


# ------------------------------------------------ dense LU helpers


def _lu_factor_small(mut a: List[Float64], mut piv: List[Int], n: Int) -> Bool:
    for i in range(n):
        piv[i] = i
    for k in range(n):
        var p = k
        var best = abs(a[k * n + k])
        for i in range(k + 1, n):
            var v = abs(a[i * n + k])
            if v > best:
                best = v
                p = i
        if best < 1e-30:
            return False
        if p != k:
            var tp = piv[k]
            piv[k] = piv[p]
            piv[p] = tp
            for j in range(n):
                var tmp = a[k * n + j]
                a[k * n + j] = a[p * n + j]
                a[p * n + j] = tmp
        var inv_d = 1.0 / a[k * n + k]
        for i in range(k + 1, n):
            var fac = a[i * n + k] * inv_d
            a[i * n + k] = fac
            for j in range(k + 1, n):
                a[i * n + j] -= fac * a[k * n + j]
    return True


def _lu_solve_small(
    lu: List[Float64], piv: List[Int], b: List[Float64], n: Int
) -> List[Float64]:
    var x = List[Float64](length=n, fill=0.0)
    for i in range(n):
        x[i] = b[piv[i]]
    for i in range(n):
        var s = x[i]
        for j in range(i):
            s -= lu[i * n + j] * x[j]
        x[i] = s
    for i in range(n - 1, -1, -1):
        var s = x[i]
        for j in range(i + 1, n):
            s -= lu[i * n + j] * x[j]
        x[i] = s / lu[i * n + i]
    return x^


def _fd_jacobian[
    f: def(Float64, List[Float64]) thin -> List[Float64]
](t: Float64, y: List[Float64], f0: List[Float64]) -> List[Float64]:
    """Forward finite-difference Jacobian `df/dy` (`n x n` row-major)."""
    var n = len(y)
    var jac = List[Float64](length=n * n, fill=0.0)
    var yp = y.copy()
    for j in range(n):
        var h = 1.4901161193847656e-8 * max(abs(y[j]), 1.0)
        yp[j] = y[j] + h
        var fp = f(t, yp)
        yp[j] = y[j]
        var inv_h = 1.0 / h
        for i in range(n):
            jac[i * n + j] = (fp[i] - f0[i]) * inv_h
    return jac^


def _rms_norm(
    err: List[Float64],
    y0: List[Float64],
    y1: List[Float64],
    rtol: Float64,
    atol: Float64,
) -> Float64:
    var n = len(err)
    var acc = 0.0
    for i in range(n):
        var sc = atol + rtol * max(abs(y0[i]), abs(y1[i]))
        var r = err[i] / sc
        acc += r * r
    return _sqrt(acc / Float64(n))


def _pack_solution(
    ts: List[Float64],
    ys: List[List[Float64]],
    n: Int,
    nfev: Int,
    njev: Int,
    nlu: Int,
    accepted: Int,
    rejected: Int,
    success: Bool,
    message: String,
) raises -> StiffIVPResult:
    var m = len(ts)
    var y_flat = List[Float64](length=n * m, fill=0.0)
    for j in range(m):
        for i in range(n):
            y_flat[i * m + j] = ys[j][i]
    var cpu = DeviceContext.cpu()
    var t_ten = asarray(ts.copy(), cpu)
    var y_ten = _same_order(
        asarray(y_flat^, cpu), row_major(_dyn_shape[2](n, m))
    )
    return StiffIVPResult(
        t_ten^, y_ten^, nfev, njev, nlu, accepted, rejected, success, message
    )


# ------------------------------------------------ Radau IIA (3-stage, order 5)


def solve_ivp_radau[
    f: def(Float64, List[Float64]) thin -> List[Float64]
](
    t0: Float64,
    y0: List[Float64],
    t1: Float64,
    rtol: Float64 = 1e-6,
    atol: Float64 = 1e-9,
    max_steps: Int = 10000,
    t_eval: Optional[List[Float64]] = None,
) raises -> StiffIVPResult:
    """Integrate a stiff ODE system `dy/dt = f(t, y)` using the 3-stage,
    5th-order L-stable implicit Runge-Kutta Radau IIA method (Hairer & Wanner
    IV.5 / `scipy.integrate.solve_ivp(..., method="Radau")`).

    Parameters:
        f: Right-hand side `f(t, y) -> dy/dt`.

    Args:
        t0: Initial time.
        y0: Initial state vector (`len == n`).
        t1: Final time.
        rtol: Relative tolerance.
        atol: Absolute tolerance.
        max_steps: Maximum number of attempted steps.
        t_eval: Optional sorted list of evaluation times in `[t0, t1]`.

    Returns:
        A `StiffIVPResult` with `t`, `y` (`n x m`), step/eval counts, and
        convergence flag.

    Raises:
        If `y0` is empty or tensor creation fails.
    """
    var n = len(y0)
    if n == 0:
        raise Error("solve_ivp_radau: y0 must be non-empty")

    # Exact 3-stage Radau IIA Butcher tableau (Hairer & Wanner, Table 5.6).
    var s6 = _sqrt(6.0)
    var c1 = (4.0 - s6) / 10.0
    var c2 = (4.0 + s6) / 10.0
    var c3 = 1.0

    var a11 = (88.0 - 7.0 * s6) / 360.0
    var a12 = (296.0 - 169.0 * s6) / 1800.0
    var a13 = (-2.0 + 3.0 * s6) / 225.0
    var a21 = (296.0 + 169.0 * s6) / 1800.0
    var a22 = (88.0 + 7.0 * s6) / 360.0
    var a23 = (-2.0 - 3.0 * s6) / 225.0
    var a31 = (16.0 - s6) / 36.0
    var a32 = (16.0 + s6) / 36.0
    var a33 = 1.0 / 9.0

    # Hairer & Wanner embedded 3rd-order error estimator weights e0..e3:
    # err = (I - h * gamma * J)^(-1) * (h * f(t, y) + e1*Z1 + e2*Z2 + e3*Z3)
    # where gamma = 1 / (6 + (81)^(1/3) - (9)^(1/3)) ... we use the exact
    # Radau IIA real eigenvalue gamma0 = 0.275249... and E = [e1, e2, e3]
    # from Hairer & Wanner IV.8 (eq. 8.19):
    var e1 = (-13.0 - 7.0 * s6) / 3.0
    var e2 = (-13.0 + 7.0 * s6) / 3.0
    var e3 = -1.0 / 3.0
    var gamma0 = 0.2752491085809641  # real eigenvalue of A

    var direction = 1.0 if t1 >= t0 else -1.0
    var span = abs(t1 - t0)
    var t = t0
    var y = y0.copy()
    var f0 = f(t, y)
    var nfev = 1
    var njev = 0
    var nlu = 0
    var accepted = 0
    var rejected = 0

    var out_t = List[Float64]()
    var out_y = List[List[Float64]]()
    var has_teval = Bool(t_eval)
    var te_list = t_eval.value().copy() if has_teval else List[Float64]()
    var te_idx = 0

    if not has_teval:
        out_t.append(t)
        out_y.append(y.copy())
    else:
        while te_idx < len(te_list) and abs(te_list[te_idx] - t0) <= 1e-14:
            out_t.append(te_list[te_idx])
            out_y.append(y.copy())
            te_idx += 1

    if span == 0.0:
        return _pack_solution(
            out_t, out_y, n, nfev, njev, nlu, 0, 0, True, "done"
        )

    # Initial step size selection.
    var d0 = _rms_norm(y, y, y, rtol, atol)
    var d1 = _rms_norm(f0, y, y, rtol, atol)
    var h_abs = 1e-6 if (d0 < 1e-5 or d1 < 1e-5) else 0.01 * d0 / d1
    h_abs = min(h_abs, span)
    var h = direction * h_abs

    var jac = _fd_jacobian[f](t, y, f0)
    nfev += n
    njev += 1
    var jac_fresh = True

    var n3 = 3 * n
    var sys_lu = List[Float64](length=n3 * n3, fill=0.0)
    var sys_piv = List[Int](length=n3, fill=0)
    var err_lu = List[Float64](length=n * n, fill=0.0)
    var err_piv = List[Int](length=n, fill=0)
    var lu_h = 0.0

    var z = List[Float64](length=n3, fill=0.0)
    var y1 = List[Float64](length=n, fill=0.0)
    var y2 = List[Float64](length=n, fill=0.0)
    var y3 = List[Float64](length=n, fill=0.0)
    var rhs = List[Float64](length=n3, fill=0.0)

    var success = False
    var message = String("max_steps reached")

    for _ in range(max_steps):
        if direction * (t1 - t) <= 1e-14 * max(abs(t0), abs(t1), 1.0):
            success = True
            message = (
                "The solver successfully reached the end of the integration"
                " interval."
            )
            break
        if direction * (t + h - t1) > 0.0:
            h = t1 - t
        if abs(h) < 1e-15 * max(abs(t), 1.0):
            message = "Required step size is less than spacing between numbers."
            break

        # Re-factor 3n x 3n Newton matrix (I_{3n} - h * (A kron J)) when h or J changes.
        if lu_h != h or jac_fresh:
            for r in range(n3 * n3):
                sys_lu[r] = 0.0
            for i in range(n):
                sys_lu[i * n3 + i] = 1.0
                sys_lu[(n + i) * n3 + (n + i)] = 1.0
                sys_lu[(2 * n + i) * n3 + (2 * n + i)] = 1.0
                for j in range(n):
                    var hij = h * jac[i * n + j]
                    sys_lu[i * n3 + j] -= a11 * hij
                    sys_lu[i * n3 + (n + j)] -= a12 * hij
                    sys_lu[i * n3 + (2 * n + j)] -= a13 * hij
                    sys_lu[(n + i) * n3 + j] -= a21 * hij
                    sys_lu[(n + i) * n3 + (n + j)] -= a22 * hij
                    sys_lu[(n + i) * n3 + (2 * n + j)] -= a23 * hij
                    sys_lu[(2 * n + i) * n3 + j] -= a31 * hij
                    sys_lu[(2 * n + i) * n3 + (n + j)] -= a32 * hij
                    sys_lu[(2 * n + i) * n3 + (2 * n + j)] -= a33 * hij
            var ok_lu = _lu_factor_small(sys_lu, sys_piv, n3)
            # Also factor (I - h * gamma0 * J) for error estimate.
            for i in range(n):
                for j in range(n):
                    err_lu[i * n + j] = (
                        1.0 if i == j else 0.0
                    ) - h * gamma0 * jac[i * n + j]
            var ok_e = _lu_factor_small(err_lu, err_piv, n)
            nlu += 1
            lu_h = h
            jac_fresh = False
            if not ok_lu or not ok_e:
                h *= 0.5
                rejected += 1
                continue

        # Initial guess z = 0 (or zero stages).
        for k in range(n3):
            z[k] = 0.0

        # Simplified Newton loop (up to 7 iterations).
        var newton_ok = False
        var prev_dn = 0.0
        var rate = 0.0
        for it in range(7):
            for i in range(n):
                y1[i] = y[i] + z[i]
                y2[i] = y[i] + z[n + i]
                y3[i] = y[i] + z[2 * n + i]
            var f1 = f(t + c1 * h, y1)
            var f2 = f(t + c2 * h, y2)
            var f3 = f(t + c3 * h, y3)
            nfev += 3
            for i in range(n):
                rhs[i] = h * (a11 * f1[i] + a12 * f2[i] + a13 * f3[i]) - z[i]
                rhs[n + i] = (
                    h * (a21 * f1[i] + a22 * f2[i] + a23 * f3[i]) - z[n + i]
                )
                rhs[2 * n + i] = (
                    h * (a31 * f1[i] + a32 * f2[i] + a33 * f3[i]) - z[2 * n + i]
                )
            var dz = _lu_solve_small(sys_lu, sys_piv, rhs, n3)
            var dn = 0.0
            for i in range(n):
                var sc = atol + rtol * abs(y[i])
                var r1 = dz[i] / sc
                var r2 = dz[n + i] / sc
                var r3 = dz[2 * n + i] / sc
                dn += r1 * r1 + r2 * r2 + r3 * r3
            dn = _sqrt(dn / Float64(n3))
            for k in range(n3):
                z[k] += dz[k]
            if it > 0 and prev_dn > 0.0:
                rate = dn / prev_dn
                if rate >= 1.0:
                    break
            if dn < 0.01 or (it > 0 and rate / (1.0 - rate) * dn < 0.05):
                newton_ok = True
                break
            prev_dn = dn

        if not newton_ok:
            if not jac_fresh:
                jac = _fd_jacobian[f](t, y, f0)
                nfev += n
                njev += 1
                jac_fresh = True
            h *= 0.5
            rejected += 1
            continue

        # Embedded error estimate (Hairer & Wanner IV.8).
        var y_new = List[Float64](length=n, fill=0.0)
        var err_rhs = List[Float64](length=n, fill=0.0)
        for i in range(n):
            y_new[i] = y[i] + z[2 * n + i]
            err_rhs[i] = gamma0 * (
                h * f0[i] + e1 * z[i] + e2 * z[n + i] + e3 * z[2 * n + i]
            )
        var err = _lu_solve_small(err_lu, err_piv, err_rhs, n)
        var err_norm = _rms_norm(err, y, y_new, rtol, atol)

        if err_norm <= 1.0:
            # Interpolate any requested t_eval points in (t, t + h] using the
            # 3rd-degree Radau collocation polynomial through (0,0), (c1,Z1), (c2,Z2), (1,Z3)!
            if has_teval:
                while te_idx < len(te_list) and direction * (
                    te_list[te_idx] - (t + h)
                ) <= 1e-13 * max(abs(t1), 1.0):
                    var s = (te_list[te_idx] - t) / h
                    # Lagrange basis on {0, c1, c2, 1} for Z(s):
                    var l1 = (s * (s - c2) * (s - 1.0)) / (
                        c1 * (c1 - c2) * (c1 - 1.0)
                    )
                    var l2 = (s * (s - c1) * (s - 1.0)) / (
                        c2 * (c2 - c1) * (c2 - 1.0)
                    )
                    var l3 = (s * (s - c1) * (s - c2)) / (
                        (1.0 - c1) * (1.0 - c2)
                    )
                    var y_int = List[Float64](capacity=n)
                    for i in range(n):
                        y_int.append(
                            y[i] + l1 * z[i] + l2 * z[n + i] + l3 * z[2 * n + i]
                        )
                    out_t.append(te_list[te_idx])
                    out_y.append(y_int^)
                    te_idx += 1

            t += h
            y = y_new^
            f0 = f(t, y)
            nfev += 1
            accepted += 1
            if not has_teval:
                out_t.append(t)
                out_y.append(y.copy())
            # Refresh Jacobian if Newton rate degraded.
            if rate > 0.2:
                jac = _fd_jacobian[f](t, y, f0)
                nfev += n
                njev += 1
                jac_fresh = True
            var factor = 0.9 * (max(err_norm, 1e-10) ** (-0.25))
            factor = min(max(factor, 0.2), 5.0)
            h *= factor
        else:
            rejected += 1
            var factor = 0.9 * (err_norm ** (-0.25))
            h *= min(max(factor, 0.1), 0.5)

    return _pack_solution(
        out_t, out_y, n, nfev, njev, nlu, accepted, rejected, success, message
    )


# ------------------------------------------------ Variable-order BDF (orders 1..5)


def _bdf_lagrange_deriv_weights(ts: List[Float64], q: Int) -> List[Float64]:
    """Exact derivative weights `w[0..q]` of the degree-`q` Lagrange polynomial
    through nodes `ts[0], ts[1], ..., ts[q]` evaluated at `t = ts[0]`."""
    var w = List[Float64](length=q + 1, fill=0.0)
    var t0 = ts[0]
    var w0 = 0.0
    for k in range(1, q + 1):
        w0 += 1.0 / (t0 - ts[k])
    w[0] = w0
    for j in range(1, q + 1):
        var num = 1.0
        var den = 1.0
        for k in range(1, q + 1):
            if k != j:
                num *= t0 - ts[k]
        for k in range(q + 1):
            if k != j:
                den *= ts[j] - ts[k]
        w[j] = num / den
    return w^


def _lagrange_eval(
    ts: List[Float64], ys: List[List[Float64]], q: Int, t_eval: Float64, n: Int
) -> List[Float64]:
    """Evaluate degree-`q` Lagrange interpolant through `(ts[0..q], ys[0..q])`
    at `t_eval`."""
    var res = List[Float64](length=n, fill=0.0)
    for j in range(q + 1):
        var lj = 1.0
        for k in range(q + 1):
            if k != j:
                lj *= (t_eval - ts[k]) / (ts[j] - ts[k])
        for i in range(n):
            res[i] += lj * ys[j][i]
    return res^


def solve_ivp_bdf[
    f: def(Float64, List[Float64]) thin -> List[Float64]
](
    t0: Float64,
    y0: List[Float64],
    t1: Float64,
    rtol: Float64 = 1e-6,
    atol: Float64 = 1e-9,
    max_steps: Int = 10000,
    t_eval: Optional[List[Float64]] = None,
) raises -> StiffIVPResult:
    """Integrate a stiff ODE system `dy/dt = f(t, y)` using variable-step,
    variable-order (1 to 5) Backward Differentiation Formulas (`BDF`).
    `scipy.integrate.solve_ivp(..., method="BDF")`.

    Parameters:
        f: Right-hand side `f(t, y) -> dy/dt`.

    Args:
        t0: Initial time.
        y0: Initial state vector (`len == n`).
        t1: Final time.
        rtol: Relative tolerance.
        atol: Absolute tolerance.
        max_steps: Maximum number of attempted steps.
        t_eval: Optional sorted list of evaluation times in `[t0, t1]`.

    Returns:
        A `StiffIVPResult` with `t`, `y` (`n x m`), step/eval counts, and
        convergence flag.

    Raises:
        If `y0` is empty or tensor creation fails.
    """
    var n = len(y0)
    if n == 0:
        raise Error("solve_ivp_bdf: y0 must be non-empty")

    var direction = 1.0 if t1 >= t0 else -1.0
    var span = abs(t1 - t0)
    var t = t0
    var y = y0.copy()
    var f0 = f(t, y)
    var nfev = 1
    var njev = 0
    var nlu = 0
    var accepted = 0
    var rejected = 0

    var out_t = List[Float64]()
    var out_y = List[List[Float64]]()
    var has_teval = Bool(t_eval)
    var te_list = t_eval.value().copy() if has_teval else List[Float64]()
    var te_idx = 0

    if not has_teval:
        out_t.append(t)
        out_y.append(y.copy())
    else:
        while te_idx < len(te_list) and abs(te_list[te_idx] - t0) <= 1e-14:
            out_t.append(te_list[te_idx])
            out_y.append(y.copy())
            te_idx += 1

    if span == 0.0:
        return _pack_solution(
            out_t, out_y, n, nfev, njev, nlu, 0, 0, True, "done"
        )

    # History buffers (newest at index 0, up to 6 points for order <= 5).
    var hist_t = List[Float64]()
    var hist_y = List[List[Float64]]()
    hist_t.append(t0)
    hist_y.append(y0.copy())

    var d0 = _rms_norm(y, y, y, rtol, atol)
    var d1 = _rms_norm(f0, y, y, rtol, atol)
    var h_abs = 1e-6 if (d0 < 1e-5 or d1 < 1e-5) else 0.01 * d0 / d1
    h_abs = min(h_abs, span)
    var h = direction * h_abs

    var order = 1
    var steps_since_order = 0

    var jac = _fd_jacobian[f](t, y, f0)
    nfev += n
    njev += 1
    var jac_fresh = True
    var lu = List[Float64](length=n * n, fill=0.0)
    var piv = List[Int](length=n, fill=0)
    var lu_w0 = 0.0

    var success = False
    var message = String("max_steps reached")

    for _ in range(max_steps):
        if direction * (t1 - t) <= 1e-14 * max(abs(t0), abs(t1), 1.0):
            success = True
            message = (
                "The solver successfully reached the end of the integration"
                " interval."
            )
            break
        if direction * (t + h - t1) > 0.0:
            h = t1 - t
        if abs(h) < 1e-15 * max(abs(t), 1.0):
            message = "Required step size is less than spacing between numbers."
            break

        var t_new = t + h
        # Build node list [t_new, hist_t[0], ..., hist_t[order - 1]].
        var nodes = List[Float64](capacity=order + 1)
        nodes.append(t_new)
        for k in range(order):
            nodes.append(hist_t[k])
        var w = _bdf_lagrange_deriv_weights(nodes, order)
        var w0 = w[0]

        # Predictor: Lagrange extrapolation from available history (degree = min(order, len(hist)-1)).
        var pred_deg = min(order, len(hist_t) - 1)
        var y_pred: List[Float64]
        if pred_deg == 0:
            y_pred = List[Float64](length=n, fill=0.0)
            for i in range(n):
                y_pred[i] = y[i] + h * f0[i]
        else:
            y_pred = _lagrange_eval(hist_t, hist_y, pred_deg, t_new, n)

        # Constant history contribution: sum_{j=1}^order w[j] * hist_y[j - 1].
        var hist_rhs = List[Float64](length=n, fill=0.0)
        for j in range(1, order + 1):
            var wj = w[j]
            for i in range(n):
                hist_rhs[i] += wj * hist_y[j - 1][i]

        # Factor (w0 * I - J) if needed.
        if abs(lu_w0 - w0) > 0.05 * abs(w0) or jac_fresh or lu_w0 == 0.0:
            for i in range(n):
                for j in range(n):
                    lu[i * n + j] = (w0 if i == j else 0.0) - jac[i * n + j]
            if not _lu_factor_small(lu, piv, n):
                h *= 0.5
                rejected += 1
                continue
            nlu += 1
            lu_w0 = w0
            jac_fresh = False

        # Modified Newton iteration for w0 * y_new + hist_rhs - f(t_new, y_new) = 0.
        var y_cur = y_pred.copy()
        var newton_ok = False
        var prev_dn = 0.0
        var rate = 0.0
        var res = List[Float64](length=n, fill=0.0)
        var newton_tol = min(0.01, 0.1 * _sqrt(rtol))
        for it in range(8):
            var f_cur = f(t_new, y_cur)
            nfev += 1
            for i in range(n):
                res[i] = f_cur[i] - (w0 * y_cur[i] + hist_rhs[i])
            var dy = _lu_solve_small(lu, piv, res, n)
            var dn = _rms_norm(dy, y, y_cur, rtol, atol)
            for i in range(n):
                y_cur[i] += dy[i]
            if it > 0 and prev_dn > 0.0:
                rate = dn / prev_dn
                if rate >= 1.0:
                    break
                if rate / (1.0 - rate) * dn < newton_tol:
                    newton_ok = True
                    break
            elif dn < 1e-4:
                newton_ok = True
                break
            prev_dn = dn

        if not newton_ok:
            if not jac_fresh:
                jac = _fd_jacobian[f](t, y, f0)
                nfev += n
                njev += 1
                jac_fresh = True
            h *= 0.5
            rejected += 1
            continue

        # Exact variable-step BDF local truncation error estimate
        # (Brayton-Gustavson-Hachtel):
        #   err ~= (h / (t_new - t_{n-order})) * (y_cur - y_pred).
        var err = List[Float64](length=n, fill=0.0)
        var c_err: Float64
        if pred_deg == 0:
            c_err = 0.5
        else:
            var span_q = abs(t_new - hist_t[pred_deg])
            c_err = abs(h) / max(span_q, abs(h))
        for i in range(n):
            err[i] = c_err * (y_cur[i] - y_pred[i])
        var err_norm = _rms_norm(err, y, y_cur, rtol, atol)

        if err_norm <= 1.0:
            # Order adaptation (1..5) using Shampine-Reichelt step-size comparison
            # over {order - 1, order, order + 1} before mutating `hist_t`.
            var expo = 1.0 / Float64(order + 1)
            var best_factor = 0.9 * (max(err_norm, 1e-10) ** (-expo))
            var best_order = order
            if steps_since_order >= order + 1:
                if order > 1 and len(hist_t) >= order:
                    var yp_m = _lagrange_eval(
                        hist_t, hist_y, order - 1, t_new, n
                    )
                    var sp_m = abs(t_new - hist_t[order - 1])
                    var cm = abs(h) / max(sp_m, abs(h))
                    var em = List[Float64](length=n, fill=0.0)
                    for i in range(n):
                        em[i] = cm * (y_cur[i] - yp_m[i])
                    var en_m = _rms_norm(em, y, y_cur, rtol, atol)
                    var fm = 0.9 * (max(en_m, 1e-10) ** (-1.0 / Float64(order)))
                    if fm > 1.1 * best_factor:
                        best_factor = fm
                        best_order = order - 1
                if order < 5 and len(hist_t) >= order + 2:
                    var yp_p = _lagrange_eval(
                        hist_t, hist_y, order + 1, t_new, n
                    )
                    var sp_p = abs(t_new - hist_t[order + 1])
                    var cp = abs(h) / max(sp_p, abs(h))
                    var ep = List[Float64](length=n, fill=0.0)
                    for i in range(n):
                        ep[i] = cp * (y_cur[i] - yp_p[i])
                    var en_p = _rms_norm(ep, y, y_cur, rtol, atol)
                    var fp = 0.9 * (
                        max(en_p, 1e-10) ** (-1.0 / Float64(order + 2))
                    )
                    if fp > 1.1 * best_factor:
                        best_factor = fp
                        best_order = order + 1
                elif order == 1 and len(hist_t) >= 2:
                    # Bootstrap out of BDF1 once 2 points exist.
                    best_order = 2

            # Push accepted point to front of history (keep up to 7 points so
            # degree-(order+1) error estimation works up to order = 5).
            var new_ht = List[Float64](capacity=7)
            var new_hy = List[List[Float64]](capacity=7)
            new_ht.append(t_new)
            new_hy.append(y_cur.copy())
            var keep = min(len(hist_t), 6)
            for k in range(keep):
                new_ht.append(hist_t[k])
                new_hy.append(hist_y[k].copy())
            hist_t = new_ht^
            hist_y = new_hy^

            # Evaluate any t_eval points in (t, t_new] via Lagrange interpolation
            # of degree `min(order, len(hist_t) - 1)` on the accepted BDF history
            # (matches the BDF collocation polynomial without derivative amplification).
            var f_new = f(t_new, y_cur)
            nfev += 1
            if has_teval:
                var int_deg = min(order, len(hist_t) - 1)
                while te_idx < len(te_list) and direction * (
                    te_list[te_idx] - t_new
                ) <= 1e-13 * max(abs(t1), 1.0):
                    out_t.append(te_list[te_idx])
                    out_y.append(
                        _lagrange_eval(
                            hist_t, hist_y, int_deg, te_list[te_idx], n
                        )
                    )
                    te_idx += 1

            t = t_new
            y = y_cur^
            f0 = f_new^
            accepted += 1
            steps_since_order += 1
            if not has_teval:
                out_t.append(t)
                out_y.append(y.copy())

            if rate > 0.25:
                jac = _fd_jacobian[f](t, y, f0)
                nfev += n
                njev += 1
                jac_fresh = True

            var order_changed = best_order != order
            if order_changed:
                order = best_order
                steps_since_order = 0

            var max_grow = 2.0 if order <= 2 else 1.5
            var factor = best_factor
            # Keep h constant when factor is close to 1 and order didn't change
            # (reuses LU + stabilizes high-order BDF).
            if not order_changed and factor < 1.1 and factor >= 1.0:
                factor = 1.0
            else:
                factor = min(max(factor, 0.2), max_grow)
            h *= factor
        else:
            rejected += 1
            var expo = 1.0 / Float64(order + 1)
            var factor = 0.9 * (err_norm ** (-expo))
            h *= min(max(factor, 0.1), 0.5)

    return _pack_solution(
        out_t, out_y, n, nfev, njev, nlu, accepted, rejected, success, message
    )
