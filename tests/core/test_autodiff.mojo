"""Tests for forward-mode AD combinators (`deriv`, `value_and_deriv`,
`second_deriv`, `grad`, `value_and_grad`, `jacobian`, `hvp`, `hessian`,
`grad_struct`, `value_and_grad_struct`) and zero-wrapper tensor mapping
(`map_kernel`, `map_deriv`).
"""

from std.collections import Array
from std.math import cos, exp, sin
from std.testing import TestSuite, assert_almost_equal, assert_equal

from numax import (
    FloatLike,
    asarray,
    deriv,
    gaussian,
    grad,
    grad_struct,
    hessian,
    hvp,
    jacobian,
    linspace,
    map_deriv,
    map_kernel,
    second_deriv,
    value_and_deriv,
    value_and_grad,
    value_and_grad_struct,
)


def _poly_sin[T: FloatLike](x: T) -> T:
    return x * x * x + x.sin()


def _rosenbrock[T: FloatLike](p: Array[T, 2]) -> T:
    var x = p[0].copy()
    var y = p[1].copy()
    var a = T.one() - x
    var b = y - x * x
    return a * a + T.constant(100.0) * b * b


def _vec_fn[T: FloatLike](p: Array[T, 3]) -> Array[T, 2]:
    var out = Array[T, 2](fill=T.constant(0.0))
    out[0] = p[0] * p[1] + p[2].exp()
    out[1] = p[0] * p[0] - p[1] * p[2]
    return out^


def test_deriv_and_second_deriv() raises:
    var x: Float64 = 1.25
    var vd = value_and_deriv[_poly_sin](x)
    assert_almost_equal(vd[0], x * x * x + sin(x), atol=1e-12)
    assert_almost_equal(vd[1], 3.0 * x * x + cos(x), atol=1e-12)
    assert_almost_equal(deriv[_poly_sin](x), 3.0 * x * x + cos(x), atol=1e-12)
    assert_almost_equal(
        second_deriv[_poly_sin](x), 6.0 * x - sin(x), atol=1e-12
    )

    # Float32 precision works through the same generic entry point.
    var xf: Float32 = 0.75
    assert_almost_equal(
        deriv[_poly_sin](xf), Float32(3.0) * xf * xf + cos(xf), atol=1e-5
    )


def test_grad_rosenbrock() raises:
    var p = Array[Float64, 2](fill=0.0)
    p[0] = 1.5
    p[1] = 2.0
    var vg = value_and_grad[_rosenbrock](p)
    # f(1.5, 2.0) = (-0.5)^2 + 100 * (-0.25)^2 = 0.25 + 6.25 = 6.5
    assert_almost_equal(vg[0], 6.5, atol=1e-12)
    # df/dx = -2(1-x) - 400*x*(y - x^2) = 1.0 - 600*(-0.25) = 151.0
    # df/dy = 200*(y - x^2) = -50.0
    assert_almost_equal(vg[1][0], 151.0, atol=1e-12)
    assert_almost_equal(vg[1][1], -50.0, atol=1e-12)

    var g = grad[_rosenbrock](p)
    assert_almost_equal(g[0], 151.0, atol=1e-12)
    assert_almost_equal(g[1], -50.0, atol=1e-12)


def test_jacobian() raises:
    var p = Array[Float64, 3](fill=0.0)
    p[0] = 2.0
    p[1] = 3.0
    p[2] = 0.5
    var J = jacobian[_vec_fn](p)
    # Row 0: d(x*y + exp(z)) = [y, x, exp(z)]
    assert_almost_equal(J[0], 3.0, atol=1e-12)
    assert_almost_equal(J[1], 2.0, atol=1e-12)
    assert_almost_equal(J[2], exp(0.5), atol=1e-12)
    # Row 1: d(x^2 - y*z) = [2x, -z, -y]
    assert_almost_equal(J[3], 4.0, atol=1e-12)
    assert_almost_equal(J[4], -0.5, atol=1e-12)
    assert_almost_equal(J[5], -3.0, atol=1e-12)


def test_hessian_and_hvp_rosenbrock() raises:
    var p = Array[Float64, 2](fill=0.0)
    p[0] = 1.5
    p[1] = 2.0
    var H = hessian[_rosenbrock](p)
    # d2f/dx2 = 2 - 400*(y - 3*x^2) = 2 - 400*(2 - 6.75) = 1902
    # d2f/dxdy = -400*x = -600
    # d2f/dy2 = 200
    assert_almost_equal(H[0], 1902.0, atol=1e-11)
    assert_almost_equal(H[1], -600.0, atol=1e-11)
    assert_almost_equal(H[2], -600.0, atol=1e-11)
    assert_almost_equal(H[3], 200.0, atol=1e-11)

    var v = Array[Float64, 2](fill=0.0)
    v[0] = 0.3
    v[1] = -0.7
    var hv = hvp[_rosenbrock](p, v)
    assert_almost_equal(hv[0], H[0] * v[0] + H[1] * v[1], atol=1e-11)
    assert_almost_equal(hv[1], H[2] * v[0] + H[3] * v[1], atol=1e-11)


@fieldwise_init
struct ModelParams[T: FloatLike](Copyable):
    var w: Self.T
    var label: String
    var b: Self.T
    var steps: Int
    var rate: Float64


def _model_loss[T: FloatLike](p: ModelParams[T]) -> T:
    # (w * 2 + b - 5)^2 + 0.5 * w^2
    var resid = p.w * T.constant(2.0) + p.b - T.constant(5.0)
    return resid * resid + T.constant(0.5) * p.w * p.w


def test_grad_struct_copies_what_is_not_a_parameter() raises:
    var p = ModelParams[Float64](
        w=1.0, label="linear", b=2.0, steps=100, rate=0.25
    )
    # resid = 2*1 + 2 - 5 = -1; loss = 1 + 0.5 = 1.5
    # dL/dw = 2*(-1)*2 + 1 = -3.0; dL/db = 2*(-1) = -2.0
    var vg = value_and_grad_struct[ModelParams, _model_loss](p)
    assert_almost_equal(vg[0], 1.5, atol=1e-12)
    assert_almost_equal(vg[1].w, -3.0, atol=1e-12)
    assert_almost_equal(vg[1].b, -2.0, atol=1e-12)
    assert_equal(vg[1].label, "linear")
    assert_equal(vg[1].steps, 100)
    # A `Float64` whatever `T` is, so a setting and not a parameter.
    assert_equal(vg[1].rate, 0.25)
    assert_equal(p.label, "linear")


@fieldwise_init
struct Line[T: FloatLike](Copyable):
    var slope: Self.T
    var offset: Self.T


def _line_loss[T: FloatLike](p: Line[T]) -> T:
    return (p.slope * p.offset).sin() + p.offset.exp()


def test_grad_struct_of_parameters_alone() raises:
    var g = grad_struct[Line, _line_loss](Line[Float64](0.5, 1.5))
    assert_almost_equal(g.slope, 1.5 * cos(Float64(0.75)), rtol=1e-14)
    assert_almost_equal(
        g.offset, 0.5 * cos(Float64(0.75)) + exp(Float64(1.5)), rtol=1e-14
    )
    var narrow = grad_struct[Line, _line_loss](Line[Float32](0.5, 1.5))
    assert_almost_equal(narrow.slope, Float32(g.slope), rtol=1e-6)


def test_map_kernel_and_map_deriv_cpu() raises:
    # Zero-wrapper mapping on a Static tensor.
    var xs = linspace[16, DType.float64](-2.0, 2.0)
    var ys = map_kernel[gaussian](xs)
    var yd = map_deriv[gaussian](xs)
    var xv = xs.to_host()
    var yv = ys.to_host()
    var dv = yd[0].to_host()
    var dd = yd[1].to_host()
    for i in range(16):
        var x = xv[i]
        var want = exp(-x * x)
        assert_almost_equal(yv[i], want, atol=1e-12)
        assert_almost_equal(dv[i], want, atol=1e-12)
        assert_almost_equal(dd[i], -2.0 * x * want, atol=1e-12)

    # Also works on Dynamic tensors.
    var dyn_x = asarray(List[Float64]([-1.0, 0.0, 0.5, 1.5]))
    var dyn_yd = map_deriv[_poly_sin](dyn_x)
    var dx = dyn_x.to_host()
    var dv2 = dyn_yd[0].to_host()
    var dd2 = dyn_yd[1].to_host()
    for i in range(4):
        var x = dx[i]
        assert_almost_equal(dv2[i], x * x * x + sin(x), atol=1e-12)
        assert_almost_equal(dd2[i], 3.0 * x * x + cos(x), atol=1e-12)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
