"""Verify `ComplexTensor` operations (`*`, `/`, `@`, `vdot`, `fft`/`ifft`) run
natively on GPU without `[gpu=True]` boilerplate."""

from max.gpu.host import DeviceContext
from std.testing import TestSuite, assert_almost_equal, assert_true

from numax.core.complex_tensor import StaticComplex, vdot
from numax.fft.fft import fft, ifft


def test_complex_tensor_gpu() raises:
    var ctx = DeviceContext()
    var a = StaticComplex[DType.float32, 4](
        [1.0, 2.0, -1.0, 0.5], [0.5, -1.0, 2.0, 1.0], ctx
    )
    var b = StaticComplex[DType.float32, 4](
        [2.0, 0.0, 1.0, -1.0], [-0.5, 1.0, 0.0, 2.0], ctx
    )
    var prod = a * b
    assert_true(not prod.on_host())
    var quot = prod / b
    var qr, qi = quot.to_host()
    var ar, ai = a.to_host()
    for i in range(4):
        assert_almost_equal(qr[i], ar[i], atol=1e-4)
        assert_almost_equal(qi[i], ai[i], atol=1e-4)

    var vr, vi = vdot(a, a)
    assert_almost_equal(vi, Float32(0.0), atol=1e-5)
    assert_true(vr > Float32(10.0))

    var M = StaticComplex[DType.float32, 2, 2](
        [1.0, 2.0, 0.0, 1.0], [0.0, 1.0, -1.0, 0.0], ctx
    )
    var G = M @ M.H()
    assert_true(not G.on_host())
    var gr, gi = G.to_host()
    assert_almost_equal(gr[0], Float32(6.0), atol=1e-4)
    assert_almost_equal(gi[0], Float32(0.0), atol=1e-4)

    var orig = a.copy()
    var rec = ifft(fft(a^))
    assert_true(not rec.on_host())
    var rr, ri = rec.to_host()
    var or_, oi = orig.to_host()
    for i in range(4):
        assert_almost_equal(rr[i], or_[i], atol=1e-4)
        assert_almost_equal(ri[i], oi[i], atol=1e-4)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
