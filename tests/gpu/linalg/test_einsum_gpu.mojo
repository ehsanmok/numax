"""GPU tests for `einsum`: every shape of contraction against the host."""

from layout import row_major
from max.gpu.host import DeviceContext
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_true,
)

from numax.core.tensor import Dynamic, Static, _dyn_shape_from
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


def _operand[
    dtype: DType, rank: Int
](labels: String, ctx: DeviceContext) raises -> Dynamic[dtype, rank]:
    var sizes: List[Int] = [2, 3, 4, 5, 1, 17, 300]
    var extents = List[Int]()
    var total = 1
    for i in range(rank):
        extents.append(sizes[Int(labels.as_bytes()[i]) - ord("a")])
        total *= extents[i]
    var values = List[Scalar[dtype]](capacity=total)
    for i in range(total):
        values.append(Scalar[dtype]((i * 7) % 11 - 5))
    return Dynamic[dtype, rank](
        row_major(_dyn_shape_from[rank](extents)), values^, ctx
    )


def _check[
    ra: Int, rb: Int, rank: Int
](a: String, b: String, output: String) raises:
    var cpu = DeviceContext.cpu()
    var gpu = DeviceContext()
    comptime f32 = DType.float32
    var subscripts = a + "," + b + "->" + output
    var got = einsum[max(rank, 1)](
        subscripts, _operand[f32, ra](a, gpu), _operand[f32, rb](b, gpu)
    )
    assert_true(not got.on_host())
    var got_h = got.to_host()
    var want = einsum[max(rank, 1)](
        subscripts, _operand[f32, ra](a, cpu), _operand[f32, rb](b, cpu)
    ).to_host()
    assert_equal(len(got_h), len(want))
    for i in range(len(want)):
        assert_equal(got_h[i], want[i], subscripts)


def test_einsum_gpu_matches_host_in_every_role() raises:
    """The kernels behind each shape of contraction. Small integers, which
    TF32 multiplies exactly."""
    _check[2, 2, 2]("cf", "gc", "gf")
    _check[1, 1, 0]("g", "g", "")
    _check[2, 1, 1]("fg", "g", "f")
    _check[1, 1, 2]("f", "g", "gf")
    _check[2, 2, 2]("fg", "gf", "fg")
    _check[2, 2, 3]("bf", "bg", "bfg")
    _check[3, 3, 3]("fbc", "cgb", "gfb")
    _check[2, 2, 1]("bg", "bg", "b")
    _check[4, 3, 3]("abcd", "dcg", "bga")
    _check[3, 2, 2]("fac", "cg", "gf")
    _check[3, 2, 1]("ccf", "fc", "f")


def test_einsum_gpu_unary_ternary_and_split_operands() raises:
    var cpu = DeviceContext.cpu()
    var gpu = DeviceContext()
    comptime f32 = DType.float32
    var x = _operand[f32, 3]("ffg", gpu)
    var x_h = _operand[f32, 3]("ffg", cpu)
    var diagonal = einsum["iij->ji", 2](x)
    var trace = einsum["iij->j", 1](x)
    var total = einsum["iij->", 1](x)
    assert_true(not diagonal.on_host() and not trace.on_host())
    var want = einsum["iij->ji", 2](x_h).to_host()
    var got = diagonal.to_host()
    for i in range(len(want)):
        assert_equal(got[i], want[i])
    want = einsum["iij->j", 1](x_h).to_host()
    got = trace.to_host()
    for i in range(len(want)):
        assert_equal(got[i], want[i])
    assert_equal(total.to_host()[0], einsum["iij->", 1](x_h).to_host()[0])

    var a = _operand[f32, 2]("fc", cpu)
    var b = _operand[f32, 2]("cd", cpu)
    var c = _operand[f32, 2]("db", cpu)
    want = einsum["ij,jk,kl->li", 2](a, b, c).to_host()
    var chain = einsum["ij,jk,kl->li", 2](a.to(gpu), b.to(gpu), c.to(gpu))
    assert_true(not chain.on_host())
    got = chain.to_host()
    for i in range(len(want)):
        assert_equal(got[i], want[i])

    # One operand on each side: the answer follows the first.
    want = einsum["ij,jk->ik", 2](a, b).to_host()
    var on_device = einsum["ij,jk->ik", 2](a.to(gpu), b)
    var on_host = einsum["ij,jk->ik", 2](a, b.to(gpu))
    assert_true(not on_device.on_host() and on_host.on_host())
    got = on_device.to_host()
    for i in range(len(want)):
        assert_equal(got[i], want[i])
        assert_equal(on_host[i], want[i])

    # `float64` contracts on the host and goes back.
    var wide = einsum["ij,jk->ik", 2](
        _operand[DType.float64, 2]("fc", gpu),
        _operand[DType.float64, 2]("cd", gpu),
    )
    assert_true(not wide.on_host())
    var wide_h = wide.to_host()
    for i in range(len(want)):
        assert_equal(wide_h[i], Float64(want[i]))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
