"""GPU tests for zero-wrapper `map_kernel[gpu=True]` and fused
`map_deriv[gpu=True]` against host answers at `float32`.
"""

from std.testing import TestSuite, assert_almost_equal, assert_false

from max.gpu.host import DeviceContext

from numax import (
    FloatLike,
    Static,
    asarray,
    gaussian,
    map_deriv,
    map_kernel,
)

comptime f32 = DType.float32
comptime n = 1024


def _cubic_sin[T: FloatLike](x: T) -> T:
    return x * x * x + x.sin()


def _host_values() -> List[Scalar[f32]]:
    var values = List[Scalar[f32]](capacity=n)
    for i in range(n):
        values.append(Float32(i) * 0.005 - 2.5)
    return values^


def test_map_kernel_static_gpu() raises:
    var gpu = DeviceContext()
    var cpu = DeviceContext.cpu()

    var gx = Static[f32, n](_host_values(), gpu)
    var hx = Static[f32, n](_host_values(), cpu)

    var gy = map_kernel[gaussian, gpu=True](gx)
    assert_false(gy.on_host())
    var hy = map_kernel[gaussian](hx)

    var got = gy.to_host()
    var want = hy.to_host()
    for i in range(n):
        assert_almost_equal(got[i], want[i], atol=1e-5)


def test_map_deriv_static_and_dynamic_gpu() raises:
    var gpu = DeviceContext()
    var cpu = DeviceContext.cpu()

    # Static 1D
    var gx = Static[f32, n](_host_values(), gpu)
    var hx = Static[f32, n](_host_values(), cpu)
    var g_res = map_deriv[_cubic_sin, gpu=True](gx)
    assert_false(g_res[0].on_host())
    assert_false(g_res[1].on_host())
    var h_res = map_deriv[_cubic_sin](hx)

    var gv = g_res[0].to_host()
    var gd = g_res[1].to_host()
    var hv = h_res[0].to_host()
    var hd = h_res[1].to_host()
    for i in range(n):
        assert_almost_equal(gv[i], hv[i], atol=1e-4)
        assert_almost_equal(gd[i], hd[i], atol=1e-4)

    # Dynamic 1D
    var dx_gpu = asarray(_host_values(), gpu)
    var dx_cpu = asarray(_host_values(), cpu)
    var dg = map_deriv[gaussian, gpu=True](dx_gpu)
    assert_false(dg[0].on_host())
    var dh = map_deriv[gaussian](dx_cpu)
    var dgv = dg[0].to_host()
    var dgd = dg[1].to_host()
    var dhv = dh[0].to_host()
    var dhd = dh[1].to_host()
    for i in range(n):
        assert_almost_equal(dgv[i], dhv[i], atol=1e-5)
        assert_almost_equal(dgd[i], dhd[i], atol=1e-5)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
