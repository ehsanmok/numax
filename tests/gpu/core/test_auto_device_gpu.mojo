"""Verify residency-aware auto-device dispatch across numax subsystems.

Every routine tested here is called on a GPU-resident `Tensor` *without*
passing `[gpu=True]` while `set_fallback("raise")` is active, proving the
default dispatch runs natively on the accelerator with zero host fallbacks
and agrees with the CPU reference.
"""

from max.gpu.host import DeviceContext
from std.testing import TestSuite, assert_almost_equal, assert_true

from numax.core import set_fallback
from numax.core.elementwise import clip, exp, sin
from numax.core.logic import all as tensor_all, greater, isclose
from numax.core.ops import add, multiply
from numax.core.tensor import Static, linspace, ones, zeros
from numax.fft.fft import fft, ifft, irfft, rfft
from numax.linalg.blas import dot, matmul, nrm2
from numax.stats.statistics import (
    max as t_max,
    mean,
    min as t_min,
    sum as t_sum,
)


def test_auto_device_core_and_stats() raises:
    var ctx = DeviceContext()
    set_fallback("raise")
    try:
        var a = linspace[64, DType.float32](1.0, 64.0, ctx)
        var b = ones[DType.float32, 64](ctx)
        var c = add(a, b)
        assert_true(not c.on_host())
        var c_host = c.to_host()
        assert_almost_equal(c_host[0], Float32(2.0), atol=1e-5)
        assert_almost_equal(c_host[63], Float32(65.0), atol=1e-5)

        var e = exp(multiply(b, b))
        assert_true(not e.on_host())
        var cl = clip(a, Float32(10.0), Float32(20.0))
        assert_true(not cl.on_host())
        var cl_host = cl.to_host()
        assert_almost_equal(cl_host[0], Float32(10.0), atol=1e-5)
        assert_almost_equal(cl_host[63], Float32(20.0), atol=1e-5)

        var gt = greater(c, a)
        assert_true(not gt.on_host())
        assert_true(tensor_all(gt))
        assert_true(tensor_all(isclose(c, add[gpu=True](a, b))))

        var s = t_sum(a)
        var m = mean(a)
        var mn = t_min(a)
        var mx = t_max(a)
        assert_almost_equal(s, Float32(2080.0), atol=1e-2)
        assert_almost_equal(m, Float32(32.5), atol=1e-4)
        assert_almost_equal(mn, Float32(1.0), atol=1e-5)
        assert_almost_equal(mx, Float32(64.0), atol=1e-5)
    finally:
        set_fallback("warn")


def test_auto_device_blas_and_fft() raises:
    var ctx = DeviceContext()
    set_fallback("raise")
    try:
        var u = ones[DType.float32, 32](ctx)
        var v = ones[DType.float32, 32](ctx)
        assert_almost_equal(dot(u, v), Float32(32.0), atol=1e-4)
        assert_almost_equal(nrm2(u), Float32(32.0) ** 0.5, atol=1e-4)

        var A = ones[DType.float32, 16, 16](ctx)
        var B = ones[DType.float32, 16, 16](ctx)
        var C = matmul(A, B)
        assert_true(not C.on_host())
        var C_host = C.to_host()
        assert_almost_equal(C_host[0], Float32(16.0), atol=1e-3)

        var sig = sin(linspace[64, DType.float32](0.0, 63.0, ctx))
        var sig_ref = sig.to_host()
        var spec = rfft(sig^)
        assert_true(not spec[0].on_host())
        var rec = irfft(spec^)
        assert_true(not rec.on_host())
        var rec_host = rec.to_host()
        for i in range(64):
            assert_almost_equal(rec_host[i], sig_ref[i], atol=1e-4)

        var re = ones[DType.float32, 32](ctx)
        var im = zeros[DType.float32, 32](ctx)
        var out = ifft(fft((re^, im^)))
        assert_true(not out[0].on_host())
        var o_host = out[0].to_host()
        assert_almost_equal(o_host[0], Float32(1.0), atol=1e-4)
    finally:
        set_fallback("warn")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
