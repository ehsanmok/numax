"""CPU tests for `numax.sparse` formats (`CSRMatrix`, `CSCMatrix`, `COOMatrix`),
conversions, sparse arithmetic, CSR @ CSR, SpMV, SpMM, and triangular solve."""

from max.gpu.host import DeviceContext
from layout import row_major
from std.testing import TestSuite, assert_almost_equal, assert_equal
from numax.core.tensor import Dynamic, Static, _dyn_shape
from numax.linalg.blas import matmul
from numax.sparse import (
    COOMatrix,
    CSRMatrix,
    eye_sparse,
    random_sparse,
    spdiags,
    spmm,
    spmv,
    spsolve_triangular,
)


def test_coo_csr_csc_conversions_and_duplicates() raises:
    var ctx = DeviceContext.cpu()
    # Duplicate at (0, 1): 2.0 + 3.0 = 5.0
    var rows: List[Int32] = [0, 0, 1, 2, 0]
    var cols: List[Int32] = [1, 0, 2, 1, 1]
    var vals: List[Float64] = [2.0, 1.0, 4.0, -3.0, 3.0]
    var coo = COOMatrix[DType.float64].from_host(3, 3, vals, rows, cols, ctx)
    var csr = coo.tocsr()
    assert_equal(csr.nnz(), 4)
    var dense = csr.todense()
    assert_almost_equal(dense[0, 0], 1.0, atol=1e-12)
    assert_almost_equal(dense[0, 1], 5.0, atol=1e-12)
    assert_almost_equal(dense[1, 2], 4.0, atol=1e-12)
    assert_almost_equal(dense[2, 1], -3.0, atol=1e-12)

    # CSR -> CSC -> CSR roundtrip and transpose
    var csc = csr.tocsc()
    var csr2 = csc.tocsr()
    var d2 = csr2.todense()
    for i in range(9):
        assert_almost_equal(d2[i], dense[i], atol=1e-12)

    var csr_t = csr.transpose()
    var dt = csr_t.todense()
    for r in range(3):
        for c in range(3):
            assert_almost_equal(dt[r, c], dense[c, r], atol=1e-12)


def test_sparse_arithmetic_and_csr_matmul() raises:
    var ctx = DeviceContext.cpu()
    var a_dense = Static[DType.float64, 3, 3](
        [2.0, 0.0, -1.0, 0.0, 3.0, 1.0, 4.0, 0.0, 5.0], ctx
    )
    var b_dense = Static[DType.float64, 3, 3](
        [1.0, 2.0, 0.0, 0.0, -1.0, 0.0, 3.0, 0.0, 1.0], ctx
    )
    var a = CSRMatrix[DType.float64].from_dense(a_dense)
    var b = CSRMatrix[DType.float64].from_dense(b_dense)

    var s = (a + b).todense()
    var d = (a - b).todense()
    for i in range(9):
        assert_almost_equal(s[i], a_dense[i] + b_dense[i], atol=1e-12)
        assert_almost_equal(d[i], a_dense[i] - b_dense[i], atol=1e-12)

    var prod = a.matmul_csr(b).todense()
    var ref_prod = matmul(a_dense, b_dense)
    for i in range(9):
        assert_almost_equal(prod[i], ref_prod[i], atol=1e-12)


def test_spmv_spmm_and_spdiags() raises:
    var ctx = DeviceContext.cpu()
    var n = 64
    var main_d = List[Float64](length=n, fill=4.0)
    var off_d = List[Float64](length=n - 1, fill=-1.0)
    var diags = List[List[Float64]]()
    diags.append(off_d.copy())
    diags.append(main_d.copy())
    diags.append(off_d.copy())
    var offsets: List[Int] = [-1, 0, 1]
    var a = spdiags[DType.float64](diags, offsets, n, n, ctx)
    var a_dense = a.todense()

    var x_vals = List[Float64](capacity=n)
    for i in range(n):
        x_vals.append(Float64(i + 1) * 0.25)
    var x = Dynamic[DType.float64, 1](row_major(_dyn_shape[1](n)), x_vals^, ctx)
    var y = spmv(a, x)
    var diag = a.diagonal()
    for i in range(n):
        assert_almost_equal(diag[i], 4.0, atol=1e-12)
        var expect = 4.0 * x[i]
        if i > 0:
            expect -= x[i - 1]
        if i + 1 < n:
            expect -= x[i + 1]
        assert_almost_equal(y[i], expect, atol=1e-11)

    # SpMM against dense matmul
    var k = 5
    var b_vals = List[Float64](capacity=n * k)
    for i in range(n * k):
        b_vals.append(Float64((i % 13) - 6) * 0.5)
    var b = Dynamic[DType.float64, 2](
        row_major(_dyn_shape[2](n, k)), b_vals^, ctx
    )
    var c = spmm(a, b)
    var c_ref = matmul(a_dense, b)
    for i in range(n * k):
        assert_almost_equal(c[i], c_ref[i], atol=1e-11)

    # eye_sparse and random_sparse smoke
    var eye = eye_sparse[DType.float64](8, ctx)
    assert_equal(eye.nnz(), 8)
    var rnd = random_sparse[DType.float64](
        20, 20, density=0.2, seed=42, ctx=ctx
    )
    assert_equal(rnd.nrows, 20)


def test_products_split_across_cores_match_dense() raises:
    """Large enough to be cut into ranges, with one dense row and many empty
    ones, which is what the cut at equal nonzeros has to survive. The column
    counts cover the four-register tile, the single one and the tail."""
    var ctx = DeviceContext.cpu()
    var n = 600
    var indptr: List[Int32] = [0]
    var indices = List[Int32]()
    var values = List[Float64]()
    for r in range(n):
        if r == 7:
            for c in range(n):
                indices.append(Int32(c))
                values.append(Float64((c % 11) - 5))
        elif r % 3 != 0:
            for c in range(r % 5, n, 4):
                indices.append(Int32(c))
                values.append(Float64(((r + c) % 7) - 3))
        indptr.append(Int32(len(indices)))
    var nnz = len(indices)
    var a = CSRMatrix[DType.float64](
        n,
        n,
        Dynamic[DType.float64, 1](row_major(_dyn_shape[1](nnz)), values^, ctx),
        Dynamic[DType.int32, 1](row_major(_dyn_shape[1](nnz)), indices^, ctx),
        Dynamic[DType.int32, 1](row_major(_dyn_shape[1](n + 1)), indptr^, ctx),
    )
    var dense = a.todense()
    for k in [1, 45]:
        var b_vals = List[Float64](capacity=n * k)
        for i in range(n * k):
            b_vals.append(Float64((i % 13) - 6) * 0.5)
        var b = Dynamic[DType.float64, 2](
            row_major(_dyn_shape[2](n, k)), b_vals.copy(), ctx
        )
        var expect = matmul(dense, b).to_host()
        var got = spmm(a, b).to_host()
        for i in range(n * k):
            assert_almost_equal(got[i], expect[i], atol=1e-9)
        if k == 1:
            var x = Dynamic[DType.float64, 1](
                row_major(_dyn_shape[1](n)), b_vals^, ctx
            )
            var y = spmv(a, x).to_host()
            for i in range(n):
                assert_almost_equal(y[i], expect[i], atol=1e-9)


def test_spsolve_triangular_lower_and_upper() raises:
    var ctx = DeviceContext.cpu()
    var l_dense = Static[DType.float64, 4, 4](
        [
            2.0,
            0.0,
            0.0,
            0.0,
            -1.0,
            3.0,
            0.0,
            0.0,
            0.5,
            0.0,
            4.0,
            0.0,
            0.0,
            -2.0,
            1.0,
            5.0,
        ],
        ctx,
    )
    var l = CSRMatrix[DType.float64].from_dense(l_dense)
    var x_true = Static[DType.float64, 4]([1.0, -2.0, 3.0, 0.5], ctx)
    var b = spmv(l, x_true)
    var x_sol = spsolve_triangular(l, b, lower=True)
    for i in range(4):
        assert_almost_equal(x_sol[i], x_true[i], atol=1e-12)

    var u = l.transpose()
    var b_u = spmv(u, x_true)
    var x_u = spsolve_triangular(u, b_u, lower=False)
    for i in range(4):
        assert_almost_equal(x_u[i], x_true[i], atol=1e-12)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
