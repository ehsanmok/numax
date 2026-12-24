"""CPU tests for `numax.sparse.linalg`: CG, MINRES, BiCGSTAB, GMRES, LSQR,
eigsh, eigs, svds, and direct sparse LU (`splu`/`spsolve`)."""

from std.math import abs as _abs

from layout import row_major
from max.gpu.host import DeviceContext
from std.testing import TestSuite, assert_almost_equal, assert_true

from numax.core.tensor import Dynamic, Static, _dyn_shape
from numax.linalg.eigen import eigh as dense_eigh
from numax.linalg.eigen import svd as dense_svd
from numax.sparse import (
    CSRMatrix,
    bicgstab,
    cg,
    eigs,
    eigsh,
    gmres,
    lsqr,
    minres,
    spdiags,
    splu,
    spmv,
    spsolve,
    svds,
)


def _tridiag_spd(n: Int, ctx: DeviceContext) raises -> CSRMatrix[DType.float64]:
    var main_d = List[Float64](length=n, fill=4.0)
    var off_d = List[Float64](length=n - 1, fill=-1.0)
    var diags = List[List[Float64]]()
    diags.append(off_d.copy())
    diags.append(main_d.copy())
    diags.append(off_d.copy())
    var offsets: List[Int] = [-1, 0, 1]
    return spdiags[DType.float64](diags, offsets, n, n, ctx)


def test_cg_and_minres() raises:
    var ctx = DeviceContext.cpu()
    var n = 40
    var a = _tridiag_spd(n, ctx)
    var x_true_h = List[Float64](capacity=n)
    for i in range(n):
        x_true_h.append(Float64((i % 7) - 3) * 0.5 + 1.0)
    var x_true = Dynamic[DType.float64, 1](
        row_major(_dyn_shape[1](n)), x_true_h^, ctx
    )
    var b = spmv(a, x_true)

    var res_cg = cg(a, b, tol=1e-10)
    assert_true(res_cg.converged)
    for i in range(n):
        assert_almost_equal(res_cg.x[i], x_true[i], atol=1e-7)

    var res_pcg = cg(a, b, tol=1e-10, jacobi=True)
    assert_true(res_pcg.converged)
    for i in range(n):
        assert_almost_equal(res_pcg.x[i], x_true[i], atol=1e-7)

    # Symmetric INDEFINITE matrix for MINRES
    var d_indef = List[Float64](capacity=n)
    for i in range(n):
        d_indef.append(3.0 if (i % 2 == 0) else -3.0)
    var off = List[Float64](length=n - 1, fill=0.5)
    var diags = List[List[Float64]]()
    diags.append(off.copy())
    diags.append(d_indef.copy())
    diags.append(off.copy())
    var offsets: List[Int] = [-1, 0, 1]
    var a_indef = spdiags[DType.float64](diags, offsets, n, n, ctx)
    var b_indef = spmv(a_indef, x_true)
    var res_mr = minres(a_indef, b_indef, tol=1e-9)
    assert_true(res_mr.converged)
    for i in range(n):
        assert_almost_equal(res_mr.x[i], x_true[i], atol=1e-6)


def test_bicgstab_gmres_and_spsolve() raises:
    var ctx = DeviceContext.cpu()
    var n = 30
    # Non-symmetric diagonally dominant sparse matrix
    var main_d = List[Float64](length=n, fill=5.0)
    var sub_d = List[Float64](length=n - 1, fill=-1.5)
    var sup_d = List[Float64](length=n - 1, fill=0.8)
    var diags = List[List[Float64]]()
    diags.append(sub_d.copy())
    diags.append(main_d.copy())
    diags.append(sup_d.copy())
    var offsets: List[Int] = [-1, 0, 1]
    var a = spdiags[DType.float64](diags, offsets, n, n, ctx)

    var x_true_h = List[Float64](capacity=n)
    for i in range(n):
        x_true_h.append(Float64(i + 1) * 0.1 - 1.5)
    var x_true = Dynamic[DType.float64, 1](
        row_major(_dyn_shape[1](n)), x_true_h^, ctx
    )
    var b = spmv(a, x_true)

    var r_bi = bicgstab(a, b, tol=1e-10, jacobi=True)
    assert_true(r_bi.converged)
    for i in range(n):
        assert_almost_equal(r_bi.x[i], x_true[i], atol=1e-7)

    var r_gm = gmres(a, b, tol=1e-10, restart=15, jacobi=True)
    assert_true(r_gm.converged)
    for i in range(n):
        assert_almost_equal(r_gm.x[i], x_true[i], atol=1e-7)

    # Direct sparse LU + reusable factor
    var lu = splu(a)
    var x_dir = lu.solve(b)
    for i in range(n):
        assert_almost_equal(x_dir[i], x_true[i], atol=1e-11)

    var x_sp = spsolve(a, b)
    for i in range(n):
        assert_almost_equal(x_sp[i], x_true[i], atol=1e-11)


def test_lsqr_overdetermined() raises:
    var ctx = DeviceContext.cpu()
    # Overdetermined 12 x 6 consistent sparse system
    var a_dense = Static[DType.float64, 12, 6](
        [
            3.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            4.0,
            -1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            2.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            3.0,
            -1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            5.0,
            1.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            4.0,
            -1.0,
            2.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -1.0,
            3.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -1.0,
            2.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -1.0,
            3.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -1.0,
            2.0,
            2.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -1.0,
        ],
        ctx,
    )
    var a = CSRMatrix[DType.float64].from_dense(a_dense)
    var x_true = Static[DType.float64, 6]([1.0, -2.0, 0.5, 3.0, -1.0, 2.5], ctx)
    var b = spmv(a, x_true)
    var res = lsqr(a, b, tol=1e-10)
    assert_true(res.converged)
    for i in range(6):
        assert_almost_equal(res.x[i], x_true[i], atol=1e-6)


def test_eigsh_eigs_and_svds() raises:
    var ctx = DeviceContext.cpu()
    var n = 20
    var a = _tridiag_spd(n, ctx)
    var a_dense = a.todense()

    # Compare eigsh top-3 and bottom-3 against dense eigh
    var ref_eig = dense_eigh(a_dense)
    var top = eigsh(a, k=3, which="LA")
    assert_almost_equal(top.eigenvalues[0], ref_eig.values[n - 1], atol=1e-6)
    assert_almost_equal(top.eigenvalues[1], ref_eig.values[n - 2], atol=1e-6)
    assert_almost_equal(top.eigenvalues[2], ref_eig.values[n - 3], atol=1e-6)

    var bot = eigsh(a, k=2, which="SA")
    assert_almost_equal(bot.eigenvalues[0], ref_eig.values[0], atol=1e-6)
    assert_almost_equal(bot.eigenvalues[1], ref_eig.values[1], atol=1e-6)

    # eigs on general matrix (also verify against symmetric top-2)
    var ev = eigs(a, k=2, which="LM")
    assert_almost_equal(ev.real[0], ref_eig.values[n - 1], atol=1e-5)
    assert_almost_equal(_abs(ev.imag[0]), 0.0, atol=1e-5)

    # svds top-3 against dense svd
    var ref_svd = dense_svd(a_dense)
    var sv = svds(a, k=3)
    for i in range(3):
        assert_almost_equal(sv.s[i], ref_svd.s[i], atol=1e-5)


def test_spectral_convergence_is_reported() raises:
    var ctx = DeviceContext.cpu()

    # The whole space, and a spectrum whose top separates within the sweep.
    assert_true(eigsh(_tridiag_spd(20, ctx), k=3).converged)
    assert_true(eigs(_tridiag_spd(20, ctx), k=2).converged)
    var n = 2000
    var d = List[Float64](length=n, fill=1.0)
    for i in range(n):
        d[i] += Float64(i % 50) * 1e-3
    d[7] = 50.0
    d[11] = 40.0
    var offsets: List[Int] = [0]
    var diags = List[List[Float64]]()
    diags.append(d^)
    var separated = spdiags[DType.float64](diags, offsets, n, n, ctx)
    var top = eigsh(separated, k=2)
    assert_true(top.converged)
    assert_almost_equal(top.eigenvalues[0], 50.0, atol=1e-6)
    var general = eigs(separated, k=2)
    assert_true(general.converged)
    assert_almost_equal(general.real[1], 40.0, atol=1e-6)

    # The top of a long chain's spectrum is clustered: 40 steps are not
    # enough, and the result has to say so.
    var chain = _tridiag_spd(n, ctx)
    assert_true(not eigsh(chain, k=3).converged)
    assert_true(not eigs(chain, k=3).converged)

    # The identity's Krylov space is one vector long.
    diags = List[List[Float64]]()
    diags.append(List[Float64](length=30, fill=1.0))
    var identity = spdiags[DType.float64](diags, offsets, 30, 30, ctx)
    var short = eigsh(identity, k=3)
    assert_true(not short.converged)
    assert_almost_equal(short.eigenvalues[0], 1.0, atol=1e-12)
    var short_general = eigs(identity, k=3)
    assert_true(not short_general.converged)
    assert_almost_equal(short_general.real[0], 1.0, atol=1e-12)
    assert_almost_equal(short_general.real[2], 0.0, atol=0.0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
