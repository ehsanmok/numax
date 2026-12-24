"""The fallback policy end to end: a device tensor handed to a routine
left at `gpu=False` falls back to the host, and `set_fallback` decides
whether that warns, raises or stays quiet. Each test restores `"warn"`.
A routine with no such fallback raises instead of aborting.
"""

from std.testing import TestSuite, assert_equal, assert_true

from max.gpu.host import DeviceContext

from numax.core import set_fallback
from numax.core.ops import add
from numax.core.tensor import Static, eye, ones
from numax.linalg import cholesky, eigh, lu_factor, qr_factor, solve

comptime f32 = DType.float32


def _pair(ctx: DeviceContext.Optional) raises -> Static[f32, 64]:
    var values = List[Scalar[f32]](capacity=64)
    for i in range(64):
        values.append(Float32(i))
    return Static[f32, 64](values^, ctx)


def test_auto_device_runs_on_gpu_without_fallback() raises:
    var gpu = DeviceContext()
    set_fallback("raise")
    try:
        var out = add(_pair(gpu), _pair(gpu)).to_host()
        set_fallback("warn")
        for i in range(64):
            assert_equal(out[i], Float32(2 * i))
    except e:
        set_fallback("warn")
        raise e^


def test_raise_policy_rejects_a_mismatch() raises:
    var gpu = DeviceContext()
    set_fallback("raise")
    try:
        _ = add[gpu=False](_pair(gpu), _pair(gpu))
        set_fallback("warn")
        raise Error("expected a raise")
    except e:
        set_fallback("warn")
        assert_equal(String(e).startswith("numax: add ran on the host"), True)


def test_silent_and_warn_still_answer() raises:
    var gpu = DeviceContext()
    set_fallback("silent")
    var s = add[gpu=False](_pair(gpu), _pair(gpu)).to_host()
    set_fallback("warn")
    var w = add[gpu=False](_pair(gpu), _pair(gpu)).to_host()
    for i in range(64):
        assert_equal(s[i], Float32(2 * i))
        assert_equal(w[i], Float32(2 * i))


def _assert_raises_mismatch[
    f: def(DeviceContext) raises thin -> None
](ctx: DeviceContext, says: String) raises:
    var message = String()
    try:
        f(ctx)
    except e:
        message = String(e)
    assert_true(says in message, message)


def _static_cholesky(ctx: DeviceContext) raises:
    _ = cholesky(eye[64, f32](ctx))


def _static_solve(ctx: DeviceContext) raises:
    _ = solve(eye[64, f32](ctx), ones[f32, 64](ctx))


def _dynamic_cholesky(ctx: DeviceContext) raises:
    _ = cholesky(eye[64, f32](ctx).as_dynamic())


def _dynamic_lu(ctx: DeviceContext) raises:
    _ = lu_factor(eye[64, f32](ctx).as_dynamic())


def _dynamic_qr(ctx: DeviceContext) raises:
    _ = qr_factor(eye[64, f32](ctx).as_dynamic())


def _spectral(ctx: DeviceContext) raises:
    _ = eigh(eye[64, f32](ctx))


def _device_cholesky(ctx: DeviceContext) raises:
    _ = cholesky[gpu=True](eye[64, f32](ctx))


def test_a_host_routine_on_a_device_tensor_raises() raises:
    """MAX aborts the process on such a launch, and the run-time-shape
    panels would read device memory through a host pointer."""
    var gpu = DeviceContext()
    comptime says = "pass gpu=True"
    _assert_raises_mismatch[_static_cholesky](gpu, says)
    _assert_raises_mismatch[_static_solve](gpu, says)
    _assert_raises_mismatch[_dynamic_cholesky](gpu, says)
    _assert_raises_mismatch[_dynamic_lu](gpu, says)
    _assert_raises_mismatch[_dynamic_qr](gpu, says)
    _assert_raises_mismatch[_spectral](gpu, says)


def test_a_device_routine_on_a_host_tensor_raises() raises:
    _assert_raises_mismatch[_device_cholesky](
        DeviceContext.cpu(), "tensor on the host"
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
