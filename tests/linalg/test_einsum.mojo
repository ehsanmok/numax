"""CPU tests for `einsum` (comptime + runtime subscripts, unary/binary/ternary,
ellipsis, batched matmul, tensor contractions) and `einsum_path`."""

from max.gpu.host import DeviceContext
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_true,
)

from numax.core.tensor import Static
from numax.linalg import einsum, einsum_path, matmul


def test_einsum_unary_trace_diag_transpose_reduce() raises:
    var ctx = DeviceContext.cpu()
    var a = Static[DType.float64, 3, 3](
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], ctx
    )

    # Trace: "ii->" -> [15.0]
    var tr = einsum["ii->", 1](a)
    assert_almost_equal(tr[0], 15.0, atol=1e-12)

    # Diagonal: "ii->i" -> [1, 5, 9]
    var dg = einsum["ii->i", 1](a)
    assert_almost_equal(dg[0], 1.0, atol=1e-12)
    assert_almost_equal(dg[1], 5.0, atol=1e-12)
    assert_almost_equal(dg[2], 9.0, atol=1e-12)

    # Transpose: "ij->ji"
    var at = einsum["ij->ji", 2](a)
    for r in range(3):
        for c in range(3):
            assert_almost_equal(at[r, c], a[c, r], atol=1e-12)

    # Row sum: "ij->i" -> [6, 15, 24]
    var rs = einsum[1]("ij->i", a)
    assert_almost_equal(rs[0], 6.0, atol=1e-12)
    assert_almost_equal(rs[1], 15.0, atol=1e-12)
    assert_almost_equal(rs[2], 24.0, atol=1e-12)


def test_einsum_matmul_outer_inner_and_batched() raises:
    var ctx = DeviceContext.cpu()
    var a = Static[DType.float64, 2, 3]([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], ctx)
    var b = Static[DType.float64, 3, 2]([7.0, 8.0, 9.0, 10.0, 11.0, 12.0], ctx)

    # Direct GEMM lowering "ij,jk->ik"
    var c = einsum["ij,jk->ik", 2](a, b)
    var c_ref = matmul(a, b)
    for i in range(4):
        assert_almost_equal(c[i], c_ref[i], atol=1e-11)

    # Implicit output "ij,jk" -> "ik"
    var c_imp = einsum[2]("ij,jk", a, b)
    for i in range(4):
        assert_almost_equal(c_imp[i], c_ref[i], atol=1e-11)

    # Transposed contraction "ij,kj->ik"
    var bt = Static[DType.float64, 2, 3]([7.0, 9.0, 11.0, 8.0, 10.0, 12.0], ctx)
    var c_t = einsum["ij,kj->ik", 2](a, bt)
    for i in range(4):
        assert_almost_equal(c_t[i], c_ref[i], atol=1e-11)

    # Outer product "i,j->ij" and inner product "i,i->"
    var u = Static[DType.float64, 3]([1.0, 2.0, 3.0], ctx)
    var v = Static[DType.float64, 3]([4.0, 5.0, 6.0], ctx)
    var outer = einsum["i,j->ij", 2](u, v)
    for i in range(3):
        for j in range(3):
            assert_almost_equal(outer[i, j], u[i] * v[j], atol=1e-12)
    var inner = einsum["i,i->", 1](u, v)
    assert_almost_equal(inner[0], 32.0, atol=1e-12)

    # Batched matmul with ellipsis "...ij,...jk->...ik" (2 x 2 x 2)
    var ba = Static[DType.float64, 2, 2, 2](
        [1.0, 2.0, 3.0, 4.0, 2.0, 0.0, 0.0, 2.0], ctx
    )
    var bb = Static[DType.float64, 2, 2, 2](
        [5.0, 6.0, 7.0, 8.0, 1.0, 3.0, 2.0, 4.0], ctx
    )
    var bc = einsum["...ij,...jk->...ik", 3](ba, bb)
    # Batch 0: [[1,2],[3,4]] @ [[5,6],[7,8]] = [[19,22],[43,50]]
    assert_almost_equal(bc[0, 0, 0], 19.0, atol=1e-11)
    assert_almost_equal(bc[0, 0, 1], 22.0, atol=1e-11)
    assert_almost_equal(bc[0, 1, 0], 43.0, atol=1e-11)
    assert_almost_equal(bc[0, 1, 1], 50.0, atol=1e-11)
    # Batch 1: 2*I @ [[1,3],[2,4]] = [[2,6],[4,8]]
    assert_almost_equal(bc[1, 0, 0], 2.0, atol=1e-11)
    assert_almost_equal(bc[1, 0, 1], 6.0, atol=1e-11)
    assert_almost_equal(bc[1, 1, 0], 4.0, atol=1e-11)
    assert_almost_equal(bc[1, 1, 1], 8.0, atol=1e-11)


def test_einsum_4d_tensor_contraction_and_ternary_path() raises:
    var ctx = DeviceContext.cpu()
    # 4D tensor contraction: "ijkl,klmn->ijmn" (2,2,2,2) x (2,2,2,2) -> (2,2,2,2)
    var t1 = Static[DType.float64, 2, 2, 2, 2](
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], ctx
    )
    var t2 = Static[DType.float64, 2, 2, 2, 2](
        [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], ctx
    )
    var out4 = einsum["ijkl,klmn->ijmn", 4](t1, t2)
    # t2 is reshaped 4x4 identity, so out4 == t1!
    for i in range(16):
        assert_almost_equal(out4[i], t1[i], atol=1e-11)

    # Ternary chain A(2,10) @ B(10,3) @ C(3,2): path planner chooses (B,C) first
    var shapes = List[List[Int]]()
    var s0: List[Int] = [2, 10]
    var s1: List[Int] = [10, 3]
    var s2: List[Int] = [3, 2]
    shapes.append(s0^)
    shapes.append(s1^)
    shapes.append(s2^)
    var path = einsum_path("ij,jk,kl->il", shapes)
    assert_equal(len(path.contractions), 2)
    assert_true(path.flop_count < path.naive_flops)

    var m1 = Static[DType.float64, 2, 3]([1.0, 2.0, 0.0, 0.0, 1.0, 3.0], ctx)
    var m2 = Static[DType.float64, 3, 2]([2.0, 0.0, 1.0, 4.0, 0.0, 1.0], ctx)
    var m3 = Static[DType.float64, 2, 2]([1.0, 2.0, 3.0, 4.0], ctx)
    var chain = einsum["ij,jk,kl->il", 2](m1, m2, m3)
    var ref_chain = matmul(matmul(m1, m2), m3)
    for i in range(4):
        assert_almost_equal(chain[i], ref_chain[i], atol=1e-11)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
