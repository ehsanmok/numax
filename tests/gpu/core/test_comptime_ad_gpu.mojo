"""`grad` and `hessian` called inside a device kernel against the host.

A traced derivative is straight-line arithmetic, so a kernel body may ask for
one. One case is traced and one takes the `Gradient` fallback.
"""

from std.collections import Array
from std.testing import TestSuite, assert_almost_equal, assert_equal

from layout import Coord, coord_to_index_list
from max.algorithm import elementwise
from max.gpu.host import DeviceContext

from numax import FloatLike, Static, grad, hessian, zeros
from numax.core._trace import _value_and_grad_graph
from numax.special import ndtr

comptime f32 = DType.float32
comptime n = 64


def _traced[T: FloatLike](x: Array[T, 2]) -> T:
    var scale = T.constant(1.7).exp().ln() * T.constant(0.3).sqrt()
    return (x[0] * x[1]).sin() * scale + ndtr(x[0]) / x[1].exp()


def _falls_back[T: FloatLike](x: Array[T, 2]) -> T:
    return (x[0] * x[1]).exp() * T.constant(2.0).cos()


def _point(i: Int) -> Array[Float32, 2]:
    return [Float32(i) * 0.05 - 1.6, 0.7]


def _compare[f: def[T: FloatLike](Array[T, 2]) thin -> T]() raises:
    var ctx = DeviceContext()
    var out = zeros[f32, 6 * n](ctx)
    var ys = out.tile()

    @always_inline
    def body[w: Int, alignment: Int = 1](coord: Coord) {var ys}:
        var i = coord_to_index_list(coord)[0]
        var g = grad[f](_point(i))
        var H = hessian[f](_point(i))
        for k in range(2):
            ys.store[1](Coord(6 * i + k), g[k])
        for k in range(4):
            ys.store[1](Coord(6 * i + 2 + k), H[k])

    elementwise[simd_width=1](body, Coord(n), ctx)
    var got = out.to_host()
    for i in range(n):
        var g = grad[f](_point(i))
        var H = hessian[f](_point(i))
        for k in range(2):
            assert_almost_equal(got[6 * i + k], g[k], atol=2e-6, rtol=2e-6)
        for k in range(4):
            assert_almost_equal(got[6 * i + 2 + k], H[k], atol=5e-6, rtol=5e-6)


def test_traced_derivatives_in_a_kernel() raises:
    comptime outputs = len(_value_and_grad_graph[_traced]().outputs)
    assert_equal(outputs, 3)
    _compare[_traced]()


def test_fallback_derivatives_in_a_kernel() raises:
    comptime outputs = len(_value_and_grad_graph[_falls_back]().outputs)
    assert_equal(outputs, 0)
    _compare[_falls_back]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
