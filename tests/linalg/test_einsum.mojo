"""CPU tests for `einsum` (comptime + runtime subscripts, unary/binary/ternary,
ellipsis, batched matmul, tensor contractions) and `einsum_path`."""

from layout import row_major
from max.gpu.host import DeviceContext
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_raises,
    assert_true,
)

from numax.core.tensor import Dynamic, Static, _dyn_shape_from, zeros_dyn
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


def _extent(label: Int) -> Int:
    """`a` 2, `b` 3, `c` 4, `d` 5, `e` 1, then past a SIMD lane."""
    var extents: List[Int] = [2, 3, 4, 5, 1, 17, 19]
    return extents[label - ord("a")]


def _operand[rank: Int](labels: String) raises -> Dynamic[DType.float64, rank]:
    var extents = List[Int]()
    var total = 1
    for i in range(rank):
        extents.append(_extent(Int(labels.as_bytes()[i])))
        total *= extents[i]
    var values = List[Float64](capacity=total)
    for i in range(total):
        values.append(Float64((i * 7) % 11 - 5))
    return Dynamic[DType.float64, rank](
        row_major(_dyn_shape_from[rank](extents)), values^
    )


def _sum_by_hand(
    inputs: List[String], data: List[List[Float64]], output: String
) raises -> List[Float64]:
    """The definition: every index combination, one at a time."""
    var labels = List[Int]()
    for k in range(len(inputs)):
        for i in range(inputs[k].byte_length()):
            var l = Int(inputs[k].as_bytes()[i])
            if l not in labels:
                labels.append(l)
    var total = 1
    for i in range(len(labels)):
        total *= _extent(labels[i])
    var size = 1
    for i in range(output.byte_length()):
        size *= _extent(Int(output.as_bytes()[i]))

    var out = List[Float64](length=size, fill=0.0)
    var at = List[Int](length=128, fill=0)
    for cell in range(total):
        var rest = cell
        for i in range(len(labels)):
            at[labels[i]] = rest % _extent(labels[i])
            rest //= _extent(labels[i])
        var term = 1.0
        for k in range(len(inputs)):
            var offset = 0
            for i in range(inputs[k].byte_length()):
                var l = Int(inputs[k].as_bytes()[i])
                offset = offset * _extent(l) + at[l]
            term *= data[k][offset]
        var where_ = 0
        for i in range(output.byte_length()):
            var l = Int(output.as_bytes()[i])
            where_ = where_ * _extent(l) + at[l]
        out[where_] += term
    return out^


def _check[
    ra: Int, rb: Int, rank: Int
](a: String, b: String, output: String) raises:
    var x = _operand[ra](a)
    var y = _operand[rb](b)
    var got = einsum[max(rank, 1)](a + "," + b + "->" + output, x, y).to_host()
    var want = _sum_by_hand([a, b], [x.to_host(), y.to_host()], output)
    assert_equal(len(got), len(want))
    for i in range(len(want)):
        # Small integers, so every order of summation is exact.
        assert_equal(got[i], want[i], a + "," + b + "->" + output)


def test_einsum_matches_the_definition() raises:
    # Matrix products, each operand in either order, the output in either.
    _check[2, 2, 2]("fc", "cg", "fg")
    _check[2, 2, 2]("cf", "cg", "fg")
    _check[2, 2, 2]("fc", "gc", "gf")
    _check[2, 2, 2]("cf", "gc", "gf")
    # One free index on neither side, on one side.
    _check[1, 1, 0]("g", "g", "")
    _check[2, 1, 1]("fg", "g", "f")
    _check[1, 2, 1]("g", "fg", "f")
    _check[2, 2, 0]("fg", "gf", "")
    # Nothing contracted: outer, elementwise, and both at once.
    _check[1, 1, 2]("f", "g", "gf")
    _check[2, 2, 2]("fg", "fg", "fg")
    _check[2, 2, 2]("fg", "gf", "fg")
    _check[2, 2, 3]("bf", "bg", "bfg")
    _check[2, 1, 2]("fg", "g", "fg")
    # Batches, leading or not, of matrix and of inner products.
    _check[3, 3, 3]("bfc", "bcg", "bfg")
    _check[3, 3, 3]("fbc", "cgb", "gfb")
    _check[2, 2, 1]("bg", "bg", "b")
    # Several indices in each role.
    _check[4, 3, 3]("abcd", "dcg", "bga")
    _check[3, 4, 4]("acb", "cdab", "bdca")
    # An index in one operand alone, and a repeated one.
    _check[2, 2, 1]("fa", "cg", "g")
    _check[3, 2, 2]("fac", "cg", "gf")
    _check[2, 2, 2]("cc", "cg", "cg")
    _check[3, 2, 1]("ccf", "fc", "f")
    # Extent one, contracted and kept.
    _check[2, 2, 2]("fe", "eg", "fg")
    _check[2, 2, 2]("ef", "fg", "eg")


def test_einsum_unary_matches_the_definition() raises:
    var x = _operand[4]("bacf")
    for output in [String("fcab"), String("bacf"), String("bafc")]:
        var got = einsum[4]("bacf->" + output, x).to_host()
        var want = _sum_by_hand(["bacf"], [x.to_host()], output)
        for i in range(len(want)):
            assert_equal(got[i], want[i], output)
    for output in [String("fb"), String("ac"), String("ca")]:
        var got = einsum[2]("bacf->" + output, x).to_host()
        var want = _sum_by_hand(["bacf"], [x.to_host()], output)
        for i in range(len(want)):
            assert_equal(got[i], want[i], output)
    var y = _operand[3]("ffb")
    var traces = einsum[1]("ffb->b", y).to_host()
    var want = _sum_by_hand(["ffb"], [y.to_host()], "b")
    for i in range(3):
        assert_equal(traces[i], want[i])


def test_einsum_ternary_contracts_every_pair_first() raises:
    for labels in [
        (String("ag"), String("gf"), String("fb")),
        (String("gf"), String("ag"), String("fb")),
        (String("fb"), String("gf"), String("ag")),
    ]:
        var x = _operand[2](labels[0])
        var y = _operand[2](labels[1])
        var z = _operand[2](labels[2])
        var inputs: List[String] = [labels[0], labels[1], labels[2]]
        var got = einsum[2](
            inputs[0] + "," + inputs[1] + "," + inputs[2] + "->ba", x, y, z
        ).to_host()
        var want = _sum_by_hand(
            inputs, [x.to_host(), y.to_host(), z.to_host()], "ba"
        )
        for i in range(len(want)):
            assert_equal(got[i], want[i])


def test_einsum_rejects_what_it_cannot_mean() raises:
    var a = _operand[2]("bc")
    with assert_raises(contains="mismatched extents"):
        _ = einsum[2]("ij,jk->ik", a, a)
    with assert_raises(contains="mismatched extents"):
        _ = einsum[1]("ii->i", a)
    with assert_raises(contains="is repeated"):
        _ = einsum[2]("ij->ii", a)
    with assert_raises(contains="appears in no operand"):
        _ = einsum[2]("ij->ik", a)


def test_einsum_over_an_empty_index_is_zero() raises:
    var a = zeros_dyn[DType.float64, 2](3, 0)
    var b = zeros_dyn[DType.float64, 2](0, 4)
    var c = einsum["ij,jk->ik", 2](a, b).to_host()
    assert_equal(len(c), 12)
    assert_equal(c[11], 0.0)
    assert_equal(einsum["ij->i", 1](a).to_host()[2], 0.0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
