"""Tests for `linear_sum_assignment`, `differential_evolution`,
`differential_evolution_batched`, `dual_annealing`, and `cobyla`."""

from std.collections import Array
from std.math import cos, pi
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_true,
)

from numax.core.tensor import Static
from numax.optimize import (
    cobyla,
    differential_evolution,
    differential_evolution_batched,
    dual_annealing,
    linear_sum_assignment,
)

comptime f64 = DType.float64
comptime f32 = DType.float32


def _rastrigin(x: List[Float64]) -> Float64:
    var s = 10.0 * Float64(len(x))
    for i in range(len(x)):
        s += x[i] * x[i] - 10.0 * cos(2.0 * pi * x[i])
    return s


def _sphere_shifted[dtype: DType](x: Array[Scalar[dtype], 3]) -> Scalar[dtype]:
    var d0 = x[0] - Scalar[dtype](1.5)
    var d1 = x[1] + Scalar[dtype](0.5)
    var d2 = x[2] - Scalar[dtype](2.0)
    return d0 * d0 + d1 * d1 + d2 * d2


def _quad_obj(x: List[Float64]) -> Float64:
    # min (x - 2)^2 + (y - 3)^2 subject to x + y <= 3, x >= 0, y >= 0
    # Unconstrained min is (2, 3); constrained min on x + y = 3 is (1, 2) with f = 2.0!
    return (x[0] - 2.0) * (x[0] - 2.0) + (x[1] - 3.0) * (x[1] - 3.0)


def _quad_con(x: List[Float64]) -> List[Float64]:
    var c = List[Float64](capacity=3)
    c.append(3.0 - x[0] - x[1])  # x + y <= 3  <=>  3 - x - y >= 0
    c.append(x[0])
    c.append(x[1])
    return c^


def test_linear_sum_assignment_square_and_rect() raises:
    # SciPy docstring example:
    # cost = [[4, 1, 3], [2, 0, 5], [3, 2, 2]] -> rows [0,1,2], cols [1,0,2], cost = 5.
    var c = Static[f64, 3, 3]([4.0, 1.0, 3.0, 2.0, 0.0, 5.0, 3.0, 2.0, 2.0])
    var res = linear_sum_assignment(c)
    assert_almost_equal(res.cost, 5.0, atol=1e-12)
    var rows, cols = res^.unpack()
    var rh = rows.to_host()
    var ch = cols.to_host()
    assert_equal(Int(rh[0]), 0)
    assert_equal(Int(rh[1]), 1)
    assert_equal(Int(rh[2]), 2)
    assert_equal(Int(ch[0]), 1)
    assert_equal(Int(ch[1]), 0)
    assert_equal(Int(ch[2]), 2)

    # Maximize on same matrix: 4 + 5 + 2 = 11 (cols [0, 2, 1]) or 3 + 5 + 3 = 11.
    var rmax = linear_sum_assignment(c, maximize=True)
    assert_almost_equal(rmax.cost, 11.0, atol=1e-12)

    # Rectangular 4 x 2 (more rows than cols): picks 2 rows minimizing sum.
    var rect = Static[f64, 4, 2]([10.0, 2.0, 1.0, 9.0, 8.0, 7.0, 3.0, 1.5])
    var rr = linear_sum_assignment(rect)
    # Row 1 -> col 0 (1.0), Row 3 -> col 1 (1.5) => cost = 2.5!
    assert_almost_equal(rr.cost, 2.5, atol=1e-12)
    assert_equal(rr.row_ind.size(), 2)


def test_differential_evolution_host_and_batched() raises:
    var lo: List[Float64] = [-5.12, -5.12]
    var hi: List[Float64] = [5.12, 5.12]
    var res = differential_evolution[_rastrigin](
        lo, hi, popsize=20, maxiter=400, seed=123
    )
    assert_true(res.f_x < 1e-6)
    var xh = res.x.to_host()
    assert_almost_equal(xh[0], 0.0, atol=1e-3)
    assert_almost_equal(xh[1], 0.0, atol=1e-3)

    # Batched CPU evaluation.
    var lo3: Array[Scalar[f32], 3] = [-4.0, -4.0, -4.0]
    var hi3: Array[Scalar[f32], 3] = [4.0, 4.0, 4.0]
    var bres = differential_evolution_batched[3, _sphere_shifted, f32, False](
        lo3, hi3, popsize=48, maxiter=250, seed=7
    )
    assert_true(bres.f_x < 1e-5)
    var bxh = bres.x.to_host()
    assert_almost_equal(Float64(bxh[0]), 1.5, atol=1e-2)
    assert_almost_equal(Float64(bxh[1]), -0.5, atol=1e-2)
    assert_almost_equal(Float64(bxh[2]), 2.0, atol=1e-2)


def test_dual_annealing_rastrigin() raises:
    var lo: List[Float64] = [-5.12, -5.12]
    var hi: List[Float64] = [5.12, 5.12]
    var res = dual_annealing[_rastrigin](lo, hi, maxiter=300, seed=7)
    assert_true(res.f_x < 1e-4)
    var xh = res.x.to_host()
    assert_almost_equal(xh[0], 0.0, atol=1e-2)
    assert_almost_equal(xh[1], 0.0, atol=1e-2)


def test_cobyla_constrained() raises:
    var x0: List[Float64] = [0.5, 0.5]
    var res = cobyla[_quad_obj, _quad_con](
        x0, rhobeg=0.5, rhoend=1e-5, maxfun=1500
    )
    var xh = res.x.to_host()
    assert_almost_equal(xh[0], 1.0, atol=1e-2)
    assert_almost_equal(xh[1], 2.0, atol=1e-2)
    assert_almost_equal(res.f_x, 2.0, atol=1e-2)
    assert_true(xh[0] + xh[1] <= 3.0 + 1e-3)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
