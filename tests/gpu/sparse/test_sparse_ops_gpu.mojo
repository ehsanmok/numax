"""GPU tests for `numax.sparse` (`spmv` scalar + cooperative group kernel,
`spmm`, and level-scheduled `spsolve_triangular`) vs host."""

from max.gpu.host import DeviceContext
from layout import row_major
from std.testing import TestSuite, assert_almost_equal, assert_true

from numax.core.tensor import Dynamic, _dyn_shape
from numax.sparse import random_sparse, spdiags, spmm, spmv, spsolve_triangular


def test_spmv_gpu_short_and_long_rows() raises:
    var cpu = DeviceContext.cpu()
    var gpu = DeviceContext()

    # 1. Tridiagonal (short rows: avg nnz/row = 3 -> scalar SpMV kernel)
    var n = 256
    var main_d = List[Float32](length=n, fill=Float32(4.0))
    var off_d = List[Float32](length=n - 1, fill=Float32(-1.0))
    var diags = List[List[Float32]]()
    diags.append(off_d.copy())
    diags.append(main_d.copy())
    diags.append(off_d.copy())
    var offsets: List[Int] = [-1, 0, 1]
    var a_h = spdiags[DType.float32](diags, offsets, n, n, cpu)
    var a_g = a_h.to(gpu)
    assert_true(a_g.is_on_device())

    var x_vals = List[Float32](capacity=n)
    for i in range(n):
        x_vals.append(Float32((i % 17) - 8) * Float32(0.25))
    var x_h = Dynamic[DType.float32, 1](
        row_major(_dyn_shape[1](n)), x_vals^, cpu
    )
    var x_g = x_h.to(gpu)

    var y_ref = spmv(a_h, x_h)
    var y_gpu = spmv(a_g, x_g)  # auto-dispatches to GPU!
    assert_true(not y_gpu.on_host())
    var y_gpu_h = y_gpu.to_host()
    for i in range(n):
        assert_almost_equal(y_gpu_h[i], y_ref[i], atol=1e-4)

    # 2. Denser sparse matrix (avg nnz/row > 8 -> 32-thread cooperative group kernel)
    var r_h = random_sparse[DType.float32](
        128, 128, density=0.25, seed=7, ctx=cpu
    )
    var r_g = r_h.to(gpu)
    var v_vals = List[Float32](capacity=128)
    for i in range(128):
        v_vals.append(Float32(i % 9) * Float32(0.3))
    var v_h = Dynamic[DType.float32, 1](
        row_major(_dyn_shape[1](128)), v_vals^, cpu
    )
    var v_g = v_h.to(gpu)

    var yr_ref = spmv(r_h, v_h)
    var yr_gpu = spmv(r_g, v_g).to_host()
    for i in range(128):
        assert_almost_equal(yr_gpu[i], yr_ref[i], atol=1e-3)


def test_operands_split_between_host_and_device() raises:
    """A host matrix with a device vector used to hand the kernel a host
    pointer. It runs on the host instead, and answers on `a`'s device."""
    var cpu = DeviceContext.cpu()
    var gpu = DeviceContext()
    var a_h = random_sparse[DType.float32](64, 64, density=0.2, seed=3, ctx=cpu)
    var values = List[Float32](capacity=64 * 3)
    for i in range(64 * 3):
        values.append(Float32(i % 7) - 3.0)
    var b_h = Dynamic[DType.float32, 2](
        row_major(_dyn_shape[2](64, 3)), values.copy(), cpu
    )
    values.shrink(64)
    var x_h = Dynamic[DType.float32, 1](
        row_major(_dyn_shape[1](64)), values^, cpu
    )
    var y = spmv(a_h, x_h).to_host()
    var c = spmm(a_h, b_h).to_host()

    var host_a = spmv(a_h, x_h.to(gpu))
    var device_a = spmv(a_h.to(gpu), x_h)
    assert_true(host_a.on_host())
    assert_true(not device_a.on_host())
    var c_mixed = spmm(a_h, b_h.to(gpu)).to_host()
    for i in range(64):
        assert_almost_equal(host_a[i], y[i], atol=1e-5)
        assert_almost_equal(device_a[i], y[i], atol=1e-5)
    for i in range(64 * 3):
        assert_almost_equal(c_mixed[i], c[i], atol=1e-5)


def test_spmm_and_trsv_gpu() raises:
    var cpu = DeviceContext.cpu()
    var gpu = DeviceContext()

    var a_h = random_sparse[DType.float32](
        64, 64, density=0.2, seed=11, ctx=cpu
    )
    var a_g = a_h.to(gpu)
    var k = 16
    var b_vals = List[Float32](capacity=64 * k)
    for i in range(64 * k):
        b_vals.append(Float32((i % 11) - 5) * Float32(0.2))
    var b_h = Dynamic[DType.float32, 2](
        row_major(_dyn_shape[2](64, k)), b_vals^, cpu
    )
    var b_g = b_h.to(gpu)

    var c_ref = spmm(a_h, b_h)
    var c_gpu = spmm(a_g, b_g)
    assert_true(not c_gpu.on_host())
    var c_gpu_h = c_gpu.to_host()
    for i in range(64 * k):
        assert_almost_equal(c_gpu_h[i], c_ref[i], atol=1e-3)

    # Lower triangular bidiagonal solve on GPU (level-scheduled)
    var n = 32
    var main_d = List[Float32](length=n, fill=Float32(3.0))
    var sub_d = List[Float32](length=n - 1, fill=Float32(-0.5))
    var l_diags = List[List[Float32]]()
    l_diags.append(sub_d.copy())
    l_diags.append(main_d.copy())
    var l_off: List[Int] = [-1, 0]
    var l_h = spdiags[DType.float32](l_diags, l_off, n, n, cpu)
    var l_g = l_h.to(gpu)
    var rhs_vals = List[Float32](capacity=n)
    for i in range(n):
        rhs_vals.append(Float32(i + 1) * Float32(0.1))
    var rhs_h = Dynamic[DType.float32, 1](
        row_major(_dyn_shape[1](n)), rhs_vals^, cpu
    )
    var rhs_g = rhs_h.to(gpu)

    var x_ref = spsolve_triangular(l_h, rhs_h, lower=True)
    var x_gpu = spsolve_triangular(l_g, rhs_g, lower=True)
    assert_true(not x_gpu.on_host())
    var x_gpu_h = x_gpu.to_host()
    for i in range(n):
        assert_almost_equal(x_gpu_h[i], x_ref[i], atol=1e-4)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
