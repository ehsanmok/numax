"""GPU tests for `numax.sparse.linalg`: every iterative solver and spectral
routine on device-resident operands, against the known solution or the host."""

from std.math import abs as _abs

from layout import row_major
from max.gpu.host import DeviceContext
from std.testing import TestSuite, assert_almost_equal, assert_true

from numax.core.tensor import Dynamic, _dyn_shape
from numax.sparse import (
    CSRMatrix,
    SparseSolveResult,
    bicgstab,
    cg,
    eigs,
    eigsh,
    gmres,
    lsqr,
    minres,
    spdiags,
    spmv,
    svds,
)


def _tridiag[
    dtype: DType
](n: Int, sign: Scalar[dtype], ctx: DeviceContext) raises -> CSRMatrix[dtype]:
    """Diagonal `4, 4 sign, 4, ...` with `-1` beside it: positive definite at
    `sign = 1`, indefinite at `-1`."""
    var main_d = List[Scalar[dtype]](capacity=n)
    for i in range(n):
        main_d.append(Scalar[dtype](4.0) * (1 if i % 2 == 0 else sign))
    var off_d = List[Scalar[dtype]](length=n - 1, fill=Scalar[dtype](-1.0))
    var diags = List[List[Scalar[dtype]]]()
    diags.append(off_d.copy())
    diags.append(main_d.copy())
    diags.append(off_d.copy())
    var offsets: List[Int] = [-1, 0, 1]
    return spdiags[dtype](diags, offsets, n, n, ctx)


def _known[
    dtype: DType
](n: Int, ctx: DeviceContext) raises -> Dynamic[dtype, 1]:
    var x = List[Scalar[dtype]](capacity=n)
    for i in range(n):
        x.append(Scalar[dtype]((i % 9) - 4) * 0.25 + 0.5)
    return Dynamic[dtype, 1](row_major(_dyn_shape[1](n)), x^, ctx)


def _check[
    dtype: DType
](result: SparseSolveResult[dtype], x: Dynamic[dtype, 1], atol: Float64) raises:
    assert_true(result.converged)
    assert_true(not result.x.on_host())
    var got = result.x.to_host[DType.float64]()
    var want = x.to_host[DType.float64]()
    for i in range(len(want)):
        assert_almost_equal(got[i], want[i], atol=atol)


def test_linear_solvers_on_gpu() raises:
    var gpu = DeviceContext()
    # Past one reduction chunk, so the inner products take both passes.
    for n in [64, 3000]:
        var x = _known[DType.float32](n, gpu)
        var a = _tridiag[DType.float32](n, 1.0, gpu)
        var b = spmv(a, x)
        _check(cg(a, b, tol=1e-5), x, 1e-3)
        _check(cg(a, b, tol=1e-5, jacobi=True), x, 1e-3)
        _check(bicgstab(a, b, tol=1e-5), x, 1e-3)
        _check(bicgstab(a, b, tol=1e-5, jacobi=True), x, 1e-3)
        # A restart shorter than the run, so `x` is updated more than once.
        _check(gmres(a, b, tol=1e-5, restart=5), x, 1e-3)
        _check(gmres(a, b, tol=1e-5, jacobi=True), x, 1e-3)
        _check(lsqr(a, b, tol=1e-6), x, 1e-3)

        var indefinite = _tridiag[DType.float32](n, -1.0, gpu)
        _check(minres(indefinite, spmv(indefinite, x), tol=1e-5), x, 1e-3)


def test_float64_operands_on_gpu() raises:
    """No `float64` kernel is launched by default, so these solve on the host
    and return their answer to the device the operands came from."""
    var cpu = DeviceContext.cpu()
    var gpu = DeviceContext()
    var n = 50
    var x = _known[DType.float64](n, cpu)
    var a_h = _tridiag[DType.float64](n, 1.0, cpu)
    var b = spmv(a_h, x).to(gpu)
    var a = a_h.to(gpu)
    _check(cg(a, b, tol=1e-10), x, 1e-8)
    _check(gmres(a, b, tol=1e-10), x, 1e-8)
    _check(lsqr(a, b, tol=1e-12), x, 1e-8)
    var top = eigsh(a, k=2)
    assert_true(not top.eigenvectors.on_host())


def test_spectral_routines_on_gpu() raises:
    var cpu = DeviceContext.cpu()
    var gpu = DeviceContext()
    var n = 40
    var a_h = _tridiag[DType.float32](n, -1.0, cpu)
    var a = a_h.to(gpu)

    var top = eigsh(a, k=3)
    var top_h = eigsh(a_h, k=3)
    var vals = top.eigenvalues.to_host()
    var vecs = top.eigenvectors.to_host()
    for col in range(3):
        assert_almost_equal(vals[col], top_h.eigenvalues[col], atol=1e-4)
        # `A v = lambda v`, which holds whichever sign `v` came back with.
        var v = List[Float32](capacity=n)
        for i in range(n):
            v.append(vecs[i * 3 + col])
        var av = spmv(
            a_h,
            Dynamic[DType.float32, 1](
                row_major(_dyn_shape[1](n)), v.copy(), cpu
            ),
        )
        for i in range(n):
            assert_almost_equal(av[i], vals[col] * v[i], atol=1e-3)

    var general = eigs(a, k=2)
    var general_h = eigs(a_h, k=2)
    for i in range(2):
        assert_almost_equal(
            _abs(general.real.to_host()[i]),
            _abs(general_h.real[i]),
            atol=1e-3,
        )

    var sv = svds(a, k=3)
    var s = sv.s.to_host()
    var u = sv.u.to_host()
    var vt = sv.vt.to_host()
    var s_h = svds(a_h, k=3)
    for idx in range(3):
        assert_almost_equal(s[idx], s_h.s[idx], atol=1e-4)
        # `A v = s u` ties the two bases' signs together.
        var v = List[Float32](capacity=n)
        for i in range(n):
            v.append(vt[idx * n + i])
        var av = spmv(
            a_h,
            Dynamic[DType.float32, 1](
                row_major(_dyn_shape[1](n)), v.copy(), cpu
            ),
        )
        for i in range(n):
            assert_almost_equal(av[i], s[idx] * u[i * 3 + idx], atol=1e-3)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
