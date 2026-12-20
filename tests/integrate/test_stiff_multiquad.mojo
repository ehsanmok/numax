"""Tests for stiff ODE system solvers (`Radau` IIA & variable-order `BDF`)
and variable-bound `dblquad` / `tplquad`."""

from std.math import exp, pi, sqrt
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_true,
)

from numax.integrate import (
    dblquad,
    solve_ivp,
    solve_ivp_bdf,
    solve_ivp_radau,
    tplquad,
)


# Stiff 2-component linear system:
# y0' = -1000 * y0 + 1000 * y1, y0(0) = 1
# y1' = -y1,                    y1(0) = 2
# Exact: y1(t) = 2 exp(-t), y0(t) = (2000/999) exp(-t) - (1001/999) exp(-1000 t).
def _stiff_linear(t: Float64, y: List[Float64]) -> List[Float64]:
    var dy = List[Float64](capacity=2)
    dy.append(-1000.0 * y[0] + 1000.0 * y[1])
    dy.append(-y[1])
    return dy^


# Classic Robertson stiff chemical kinetics problem (stiffness ratio ~ 1e9):
# y0' = -0.04 y0 + 1e4 y1 y2
# y1' = 0.04 y0 - 1e4 y1 y2 - 3e7 y1^2
# y2' = 3e7 y1^2
# Conservation invariant: y0 + y1 + y2 == 1.0 for all t!
def _robertson(t: Float64, y: List[Float64]) -> List[Float64]:
    var dy = List[Float64](capacity=3)
    var r1 = 0.04 * y[0]
    var r2 = 1e4 * y[1] * y[2]
    var r3 = 3e7 * y[1] * y[1]
    dy.append(-r1 + r2)
    dy.append(r1 - r2 - r3)
    dy.append(r3)
    return dy^


def test_radau_and_bdf_stiff_linear() raises:
    var y0: List[Float64] = [1.0, 2.0]
    var te: List[Float64] = [0.0, 0.5, 1.0, 2.0]

    var rad = solve_ivp[_stiff_linear](
        0.0, y0, 2.0, method="Radau", rtol=1e-7, atol=1e-10, t_eval=te.copy()
    )
    assert_true(rad.success)
    assert_equal(rad.t.size(), 4)
    var ry = rad.y.to_host()
    for j in range(4):
        var t = te[j]
        var exp_y1 = 2.0 * exp(-t)
        var exp_y0 = (2000.0 / 999.0) * exp(-t) - (1001.0 / 999.0) * exp(
            -1000.0 * t
        )
        assert_almost_equal(ry[0 * 4 + j], exp_y0, atol=1e-5)
        assert_almost_equal(ry[1 * 4 + j], exp_y1, atol=1e-5)

    var bdf = solve_ivp[_stiff_linear](
        0.0, y0, 2.0, method="BDF", rtol=1e-6, atol=1e-9, t_eval=te.copy()
    )
    assert_true(bdf.success)
    assert_equal(bdf.t.size(), 4)
    var by = bdf.y.to_host()
    for j in range(4):
        var t = te[j]
        var exp_y1 = 2.0 * exp(-t)
        var exp_y0 = (2000.0 / 999.0) * exp(-t) - (1001.0 / 999.0) * exp(
            -1000.0 * t
        )
        assert_almost_equal(by[0 * 4 + j], exp_y0, atol=1e-4)
        assert_almost_equal(by[1 * 4 + j], exp_y1, atol=1e-4)


def test_radau_and_bdf_robertson() raises:
    var y0: List[Float64] = [1.0, 0.0, 0.0]
    var rad = solve_ivp_radau[_robertson](0.0, y0, 40.0, rtol=1e-6, atol=1e-9)
    assert_true(rad.success)
    var m = rad.t.size()
    var ry = rad.y.to_host()
    var y0_end = ry[0 * m + (m - 1)]
    var y1_end = ry[1 * m + (m - 1)]
    var y2_end = ry[2 * m + (m - 1)]
    # Mass conservation y0 + y1 + y2 == 1 and SciPy reference at t=40:
    # y(40) ~= [0.715827, 9.1855e-6, 0.284164].
    assert_almost_equal(y0_end + y1_end + y2_end, 1.0, atol=1e-8)
    assert_almost_equal(y0_end, 0.715827, atol=5e-4)
    assert_almost_equal(y2_end, 0.284164, atol=5e-4)

    var bdf = solve_ivp_bdf[_robertson](0.0, y0, 40.0, rtol=1e-6, atol=1e-9)
    assert_true(bdf.success)
    var mb = bdf.t.size()
    var by = bdf.y.to_host()
    var by0 = by[0 * mb + (mb - 1)]
    var by1 = by[1 * mb + (mb - 1)]
    var by2 = by[2 * mb + (mb - 1)]
    assert_almost_equal(by0 + by1 + by2, 1.0, atol=1e-8)
    assert_almost_equal(by0, 0.715827, atol=1e-3)
    assert_almost_equal(by2, 0.284164, atol=1e-3)


def _xy(x: Float64, y: Float64) -> Float64:
    return x * y


def _zero1(x: Float64) -> Float64:
    return 0.0


def _one_minus_x(x: Float64) -> Float64:
    return 1.0 - x


def _unit_disk_lo(x: Float64) -> Float64:
    return -sqrt(max(1.0 - x * x, 0.0))


def _unit_disk_hi(x: Float64) -> Float64:
    return sqrt(max(1.0 - x * x, 0.0))


def _one2(x: Float64, y: Float64) -> Float64:
    return 1.0


def _xyz(x: Float64, y: Float64, z: Float64) -> Float64:
    return x * y * z


def _zero2(x: Float64, y: Float64) -> Float64:
    return 0.0


def _simplex_z(x: Float64, y: Float64) -> Float64:
    return 1.0 - x - y


def _one3(x: Float64, y: Float64, z: Float64) -> Float64:
    return 1.0


def test_variable_bound_dblquad_and_tplquad() raises:
    # Integral of x*y over triangle {x in [0,1], y in [0, 1-x]} = 1/24.
    var tri = dblquad[_xy, _zero1, _one_minus_x, 8](0.0, 1.0)
    assert_almost_equal(tri, 1.0 / 24.0, atol=1e-13)

    # Area of unit disk {x in [-1, 1], y in [-sqrt(1-x^2), sqrt(1-x^2)]} = pi.
    var disk = dblquad[_one2, _unit_disk_lo, _unit_disk_hi, 24](-1.0, 1.0)
    assert_almost_equal(disk, pi, atol=2e-3)

    # Volume of 3D unit simplex {x>=0, y>=0, z>=0, x+y+z<=1} = 1/6.
    var vol = tplquad[_one3, _zero1, _one_minus_x, _zero2, _simplex_z, 8](
        0.0, 1.0
    )
    assert_almost_equal(vol, 1.0 / 6.0, atol=1e-13)

    # Integral of x*y*z over 3D unit simplex = 1/720.
    var mom = tplquad[_xyz, _zero1, _one_minus_x, _zero2, _simplex_z, 8](
        0.0, 1.0
    )
    assert_almost_equal(mom, 1.0 / 720.0, atol=1e-13)

    # Box tplquad over [0,1]x[0,2]x[0,3] of x*y*z = (1/2)*(2)*(9/2) = 4.5.
    var box = tplquad[_xyz, 6](0.0, 1.0, 0.0, 2.0, 0.0, 3.0)
    assert_almost_equal(box, 4.5, atol=1e-13)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
