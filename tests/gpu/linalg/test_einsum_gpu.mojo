"""GPU tests for `einsum` lowered to MAX `matmul` and `batched_matmul`."""

from max.gpu.host import DeviceContext
from std.testing import TestSuite, assert_almost_equal, assert_true

from numax.core.tensor import Static
from numax.linalg import einsum


def test_einsum_gpu_matmul_and_batched() raises:
    var cpu = DeviceContext.cpu()
    var gpu = DeviceContext()

    var a_h = Static[DType.float32, 8, 16](cpu)
    var b_h = Static[DType.float32, 16, 8](cpu)
    for i in range(8 * 16):
        a_h[i] = Float32((i % 7) - 3) * Float32(0.5)
        b_h[i] = Float32((i % 5) - 2) * Float32(0.25)

    var a_g = a_h.to(gpu)
    var b_g = b_h.to(gpu)

    var c_ref = einsum["ij,jk->ik", 2](a_h, b_h)
    var c_gpu = einsum["ij,jk->ik", 2](a_g, b_g)
    assert_true(not c_gpu.on_host())
    var c_gpu_h = c_gpu.to_host()
    for i in range(64):
        assert_almost_equal(c_gpu_h[i], c_ref[i], atol=1e-3)

    # Batched contraction on GPU via MAX batched_matmul
    var ba_h = Static[DType.float32, 4, 8, 8](cpu)
    var bb_h = Static[DType.float32, 4, 8, 8](cpu)
    for i in range(4 * 64):
        ba_h[i] = Float32((i % 9) - 4) * Float32(0.25)
        bb_h[i] = Float32((i % 7) - 3) * Float32(0.25)
    var ba_g = ba_h.to(gpu)
    var bb_g = bb_h.to(gpu)

    var bc_ref = einsum["bij,bjk->bik", 3](ba_h, bb_h)
    var bc_gpu = einsum["bij,bjk->bik", 3](ba_g, bb_g)
    assert_true(not bc_gpu.on_host())
    var bc_gpu_h = bc_gpu.to_host()
    for i in range(4 * 64):
        assert_almost_equal(bc_gpu_h[i], bc_ref[i], atol=1e-3)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
