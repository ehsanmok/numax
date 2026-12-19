"""Verify M1.2 fluent Tensor device transfers, transforms, reductions, and GPU
tuple unpacking on a real accelerator."""

from max.gpu.host import DeviceContext
from std.testing import TestSuite, assert_almost_equal, assert_true

from numax.core.tensor import Static
from numax.linalg import matmul, qr


def test_gpu_fluent_transfers_and_reductions() raises:
    var gpu_ctx = DeviceContext()
    var host_a = Static[DType.float32, 2, 3](
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], DeviceContext.cpu()
    )
    var g = host_a.gpu(gpu_ctx)
    assert_true(not g.on_host())
    assert_almost_equal(g.sum(), Float32(21.0), atol=1e-4)
    assert_almost_equal(g.mean(), Float32(3.5), atol=1e-4)
    assert_almost_equal(g.min(), Float32(1.0), atol=1e-5)
    assert_almost_equal(g.max(), Float32(6.0), atol=1e-5)
    assert_almost_equal(g.norm(), Float32(91.0) ** 0.5, atol=1e-4)

    var gt = g.T()
    assert_true(not gt.on_host())
    var gt_h = gt.cpu()
    assert_true(gt_h.on_host())
    assert_almost_equal(gt_h[0, 1], Float32(4.0), atol=1e-5)
    assert_almost_equal(gt_h[2, 0], Float32(3.0), atol=1e-5)

    var col1 = g.col(1)
    assert_true(not col1.on_host())
    var col1_h = col1.to_host()
    assert_almost_equal(col1_h[0], Float32(2.0), atol=1e-5)
    assert_almost_equal(col1_h[1], Float32(5.0), atol=1e-5)

    var g_i32 = g.astype[DType.int32]()
    assert_true(not g_i32.on_host())
    assert_almost_equal(Float32(g_i32.to_host()[5]), Float32(6.0), atol=1e-5)

    g.fill(Float32(3.0))
    assert_almost_equal(g.sum(), Float32(18.0), atol=1e-4)

    var mat = Static[DType.float32, 3, 2](
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], gpu_ctx
    )
    var q, r = qr[gpu=True](mat)
    assert_true(not q.on_host())
    assert_true(not r.on_host())
    var prod = matmul(q, r).to_host()
    var expected = mat.to_host()
    for i in range(6):
        assert_almost_equal(prod[i], expected[i], atol=1e-4)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
