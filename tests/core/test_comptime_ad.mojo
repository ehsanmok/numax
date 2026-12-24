"""The compile-time tracing engine against `Gradient` and `Dual`.

`grad`, `value_and_grad`, `jacobian`, `hvp` and `hessian` differentiate a
graph recorded by the compiler. Each is checked here against the overloaded
types they fall back to, run directly.
"""

from std.collections import Array
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_false,
    assert_true,
)

from numax import (
    Dual,
    FloatLike,
    Gradient,
    grad,
    hessian,
    hvp,
    jacobian,
    value_and_grad,
)
from numax.core._trace import _emit, _value_and_grad_graph
from numax.special import expi, gelu, j0, lgamma, ndtr

comptime f64 = DType.float64


def _by_gradient[
    n: Int, //, f: def[T: FloatLike](Array[T, n]) thin -> T
](x: Array[Float64, n]) -> Gradient[Float64, n]:
    comptime G = Gradient[Float64, n]
    var seeded = Array[G, n](fill=G.constant(0.0))
    for i in range(n):
        seeded[i] = G.variable(x[i], i)
    return f[G](seeded)


def _check[
    n: Int, //, f: def[T: FloatLike](Array[T, n]) thin -> T
](x: Array[Float64, n]) raises:
    comptime traced = len(_value_and_grad_graph[f]().outputs) > 0
    assert_true(traced)
    var got = value_and_grad[f](x)
    var want = _by_gradient[f](x)
    assert_almost_equal(got[0], want.value, rtol=1e-14, atol=1e-15)
    for i in range(n):
        assert_almost_equal(got[1][i], want.grad[i], rtol=1e-12, atol=1e-14)


def _every_operation[T: FloatLike](x: Array[T, 3]) -> T:
    var a = (x[0] * x[1]).sin() / (T.one() + x[2] * x[2])
    var b = (x[0].exp() + x[1].abs()).ln() - x[2].cos()
    var c = x[1].erf() * x[2].erfc() + (x[0] * x[0] + T.one()).sqrt()
    var d = x[0].copysign(x[2]) * x[1].floor() + x[2].ceil() * x[0]
    return a * b + c * d - x[1].trunc() * (-x[2])


def test_every_operation_matches_gradient() raises:
    _check[_every_operation]([0.3, 1.1, -0.7])
    _check[_every_operation]([-1.4, -2.3, 0.9])


def _special[T: FloatLike](x: Array[T, 3]) -> T:
    return lgamma(x[0]) * ndtr(x[1]) + j0(x[2] * x[0])


def test_special_functions_match_gradient() raises:
    _check[_special]([1.7, -0.4, 2.2])
    _check[_special]([4.5, 0.8, 0.1])


def _kinks[T: FloatLike](x: Array[T, 2]) -> T:
    return x[0].abs() + T.constant(3.0).copysign(x[1]) * x[0].copysign(x[1])


def test_abs_and_copysign_at_zero_take_the_positive_side() raises:
    _check[_kinks]([0.0, 0.0])
    _check[_kinks]([-2.0, 0.0])
    _check[_kinks]([0.0, -1.0])
    assert_equal(grad[_kinks](Array[Float64, 2](fill=0.0))[0], 4.0)


def _gelu_sum[T: FloatLike](x: Array[T, 2]) -> T:
    return gelu(x[0]) + gelu(x[1])


def test_gradient_stays_finite_where_dual_overflows() raises:
    # `gelu'(x)` tends to 1. Forward mode meets inf * 0 on the way there.
    var g = grad[_gelu_sum](Array[Float64, 2](fill=20.0))
    assert_almost_equal(g[0], 1.0, atol=1e-15)
    assert_almost_equal(g[1], 1.0, atol=1e-15)


def _ignores_an_input[T: FloatLike](x: Array[T, 3]) -> T:
    return x[0] * x[0]


def _literal[T: FloatLike](x: Array[T, 2]) -> T:
    return T.constant(2.5)


def test_unused_inputs_and_literal_results() raises:
    var x: Array[Float64, 3] = [3.0, 1.0, 2.0]
    var g = grad[_ignores_an_input](x)
    assert_equal(g[0], 6.0)
    assert_equal(g[1], 0.0)
    assert_equal(g[2], 0.0)
    var y = value_and_grad[_literal](Array[Float64, 2](fill=1.0))
    assert_equal(y[0], 2.5)
    assert_equal(y[1][0], 0.0)


def _repeats_itself[T: FloatLike](x: Array[T, 1]) -> T:
    var a = (x[0] * T.one()).exp() * (T.constant(2.0) + T.constant(3.0))
    var b = x[0].exp() * T.constant(5.0)
    return a - b


def test_graph_shares_and_folds() raises:
    # `x * 1`, `2 + 3` and the second `exp(x)` record nothing new, which
    # leaves half the nodes the operations written above would take.
    comptime nodes = len(_value_and_grad_graph[_repeats_itself]().nodes)
    assert_true(nodes <= 12)
    var g = grad[_repeats_itself](Array[Float64, 1](fill=0.7))
    assert_equal(g[0], 0.0)


def _too_long[T: FloatLike](x: Array[T, 2]) -> T:
    return expi(x[0]) * x[1]


def _sin_of_literal[T: FloatLike](x: Array[T, 2]) -> T:
    return x[0] * T.constant(2.0).sin() + x[1]


def _last_of_many[T: FloatLike](x: Array[T, 600]) -> T:
    return x[599].copy()


def test_more_inputs_than_the_tape_holds_is_not_traced() raises:
    comptime outputs = len(_value_and_grad_graph[_last_of_many]().outputs)
    assert_equal(outputs, 0)


def test_kernels_that_cannot_be_traced_fall_back() raises:
    comptime long = len(_value_and_grad_graph[_too_long]().outputs)
    comptime literal = len(_value_and_grad_graph[_sin_of_literal]().outputs)
    assert_equal(long, 0)
    assert_equal(literal, 0)
    var x: Array[Float64, 2] = [0.8, 1.5]
    var g = grad[_too_long](x)
    var want = _by_gradient[_too_long](x)
    assert_equal(g[0], want.grad[0])
    assert_equal(g[1], want.grad[1])
    assert_almost_equal(grad[_sin_of_literal](x)[0], 0.9092974268256817)


def _rosenbrock[T: FloatLike](x: Array[T, 3]) -> T:
    var s = T.constant(0.0)
    for i in range(2):
        var a = x[i + 1] - x[i] * x[i]
        var b = T.one() - x[i]
        s = s + T.constant(100.0) * a * a + b * b
    return s^


def test_second_derivatives_match_nested_dual() raises:
    comptime D = Dual[Float64]
    comptime GD = Gradient[D, 3]
    var x: Array[Float64, 3] = [0.4, -0.9, 1.3]
    var H = hessian[_rosenbrock](x)
    for j in range(3):
        var seeded = Array[GD, 3](fill=GD.constant(0.0))
        var e = Array[Float64, 3](fill=0.0)
        e[j] = 1.0
        for i in range(3):
            seeded[i] = GD.variable(D(x[i], e[i]), i)
        var want = _rosenbrock[GD](seeded)
        var product = hvp[_rosenbrock](x, e)
        for i in range(3):
            assert_almost_equal(H[i * 3 + j], want.grad[i].deriv, rtol=1e-13)
            assert_almost_equal(product[i], want.grad[i].deriv, rtol=1e-13)


def _field[T: FloatLike](x: Array[T, 2]) -> Array[T, 3]:
    var y = Array[T, 3](fill=T.constant(4.0))
    y[0] = x[0] * x[1]
    y[1] = x[0].sin() + x[1].exp()
    return y^


def test_jacobian_matches_gradient() raises:
    comptime G = Gradient[Float64, 2]
    var x: Array[Float64, 2] = [0.6, -1.2]
    var J = jacobian[_field](x)
    var seeded: Array[G, 2] = [G.variable(x[0], 0), G.variable(x[1], 1)]
    var want = _field[G](seeded)
    for i in range(3):
        for j in range(2):
            assert_almost_equal(J[i * 2 + j], want[i].grad[j], rtol=1e-14)


def test_a_graph_runs_on_simd_lanes() raises:
    comptime V = SIMD[f64, 4]
    comptime graph = _value_and_grad_graph[_every_operation]()
    var a = V(0.3, -1.4, 0.9, 2.0)
    var b = V(1.1, -2.3, 0.2, -0.6)
    var c = V(-0.7, 0.9, 1.8, -3.1)
    var wide = _emit[graph, 4]([a, b, c])
    for lane in range(4):
        var one = value_and_grad[_every_operation]([a[lane], b[lane], c[lane]])
        assert_almost_equal(wide[0][lane], one[0], rtol=1e-14)
        for i in range(3):
            assert_almost_equal(wide[i + 1][lane], one[1][i], rtol=1e-13)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
