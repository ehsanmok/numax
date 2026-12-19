"""Tests for first-class SoA `ComplexTensor`: arithmetic, polar construction,
Hermitian `vdot`, complex `@` matmul, `.T()`, `.H()`, and `fft`/`ifft`."""

from max.gpu.host import DeviceContext
from std.testing import TestSuite, assert_almost_equal, assert_equal

from numax.core.complex_tensor import (
    DynamicComplex,
    StaticComplex,
    complex_from_polar,
    complex_ones,
    complex_zeros,
    complex_zeros_dyn,
    vdot,
)
from numax.core.tensor import Static
from numax.fft.fft import fft, ifft

comptime f64 = DType.float64


def test_complex_tensor_arithmetic_and_polar() raises:
    var ctx = DeviceContext.cpu()
    var a = StaticComplex[f64, 3]([1.0, 2.0, 3.0], [4.0, -1.0, 0.5], ctx)
    var b = StaticComplex[f64, 3]([2.0, -1.0, 1.0], [1.0, 3.0, -2.0], ctx)

    var s = a + b
    assert_almost_equal(s.re[0], 3.0, atol=1e-12)
    assert_almost_equal(s.im[0], 5.0, atol=1e-12)

    var d = a - b
    assert_almost_equal(d.re[1], 3.0, atol=1e-12)
    assert_almost_equal(d.im[1], -4.0, atol=1e-12)

    # (1+4i)(2+i) = (2 - 4) + (1 + 8)i = -2 + 9i
    var p = a * b
    assert_almost_equal(p.re[0], -2.0, atol=1e-12)
    assert_almost_equal(p.im[0], 9.0, atol=1e-12)

    var q = p / b
    for i in range(3):
        assert_almost_equal(q.re[i], a.re[i], atol=1e-11)
        assert_almost_equal(q.im[i], a.im[i], atol=1e-11)

    var c = a.conj()
    assert_almost_equal(c.im[0], -4.0, atol=1e-12)

    var m = a.abs()
    assert_almost_equal(m[0], (17.0) ** 0.5, atol=1e-12)

    var mag = Static[f64, 2]([2.0, 3.0], ctx)
    var ang = Static[f64, 2]([0.0, 1.5707963267948966], ctx)
    var pol = complex_from_polar(mag, ang)
    assert_almost_equal(pol.re[0], 2.0, atol=1e-12)
    assert_almost_equal(pol.im[0], 0.0, atol=1e-12)
    assert_almost_equal(pol.re[1], 0.0, atol=1e-12)
    assert_almost_equal(pol.im[1], 3.0, atol=1e-12)
    var recovered_ang = pol.angle()
    assert_almost_equal(recovered_ang[1], 1.5707963267948966, atol=1e-12)


def test_vdot_cmatmul_and_hermitian_transpose() raises:
    var ctx = DeviceContext.cpu()
    var a = StaticComplex[f64, 2]([1.0, 0.0], [1.0, 2.0], ctx)
    var b = StaticComplex[f64, 2]([2.0, 3.0], [-1.0, 1.0], ctx)
    # conj(1+i)*(2-i) + conj(2i)*(3+i) = (1-i)(2-i) + (-2i)(3+i)
    #   = (1 - 3i) + (2 - 6i) = 3 - 9i
    var vr, vi = vdot(a, b)
    assert_almost_equal(vr, 3.0, atol=1e-12)
    assert_almost_equal(vi, -9.0, atol=1e-12)

    var A = StaticComplex[f64, 2, 2](
        [1.0, 2.0, 0.0, 1.0], [0.0, 1.0, -1.0, 0.0], ctx
    )
    var AH = A.H()
    # A @ A^H must be Hermitian with real diagonal
    var G = A @ AH
    assert_almost_equal(G.im[0, 0], 0.0, atol=1e-12)
    assert_almost_equal(G.im[1, 1], 0.0, atol=1e-12)
    assert_almost_equal(G.re[0, 1], G.re[1, 0], atol=1e-12)
    assert_almost_equal(G.im[0, 1], -G.im[1, 0], atol=1e-12)
    # G[0,0] = |1|^2 + |2+i|^2 = 1 + 5 = 6
    assert_almost_equal(G.re[0, 0], 6.0, atol=1e-12)

    var Z = complex_zeros_dyn[f64, 2](2, 2, ctx=ctx)
    assert_equal(Z.dim_at(0), 2)
    assert_almost_equal(Z.norm(), 0.0, atol=1e-12)


def test_complex_tensor_fft_roundtrip() raises:
    var ctx = DeviceContext.cpu()
    var z = StaticComplex[f64, 8](
        [1.0, 2.0, -1.0, 0.5, 3.0, -2.0, 1.5, 0.0],
        [0.5, -1.0, 2.0, 0.0, -0.5, 1.0, 0.25, -1.5],
        ctx,
    )
    var orig = z.copy()
    var rec = ifft(fft(z^))
    for i in range(8):
        assert_almost_equal(rec.re[i], orig.re[i], atol=1e-11)
        assert_almost_equal(rec.im[i], orig.im[i], atol=1e-11)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
