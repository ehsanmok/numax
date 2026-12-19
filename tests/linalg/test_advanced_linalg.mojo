"""Tests for M3.2 advanced dense linalg: full complex `eig`, generalized Schur
`qz`, `solve_discrete_are`, blocked `ldl` (`DynamicLDL`), `eig_banded`,
`expm_frechet`, and `Dynamic` parity across `pinv`, `expm`/`sqrtm`/`logm`,
`solve_sylvester`, and `solve_continuous_lyapunov`."""

from std.math import abs as _abs

from layout import row_major
from max.gpu.host import DeviceContext
from std.testing import TestSuite, assert_almost_equal

from numax.core.tensor import Dynamic, Static, _dyn_shape
from numax.linalg import (
    eig,
    eig_banded,
    eigh,
    expm,
    expm_frechet,
    ldl,
    logm,
    matmul,
    pinv,
    qz,
    solve_continuous_lyapunov,
    solve_discrete_are,
    solve_sylvester,
    sqrtm,
)


def test_full_complex_eig_real_and_complex_eigenpairs() raises:
    var ctx = DeviceContext.cpu()
    # Non-symmetric 4x4 with both real and complex-conjugate eigenvalues:
    # block [[0, -2], [2, 0]] (eigvals +-2i) coupled with [[3, 1], [0, 5]] (eigvals 3, 5)
    var a = Static[DType.float64, 4, 4](
        [
            0.0,
            -2.0,
            1.0,
            0.5,
            2.0,
            0.0,
            -0.5,
            1.0,
            0.0,
            0.0,
            3.0,
            1.0,
            0.0,
            0.0,
            0.0,
            5.0,
        ],
        ctx,
    )
    var res = eig(a)
    var w_re = res.values.re.to_host()
    var w_im = res.values.im.to_host()
    var v_re = res.vectors.re.to_host()
    var v_im = res.vectors.im.to_host()
    var ah = a.to_host()

    # Verify A @ v_j == lambda_j * v_j for every eigenpair j = 0..3!
    for j in range(4):
        var lr = w_re[j]
        var li = w_im[j]
        for i in range(4):
            var lhs_r = 0.0
            var lhs_i = 0.0
            for k in range(4):
                lhs_r += ah[i * 4 + k] * v_re[k * 4 + j]
                lhs_i += ah[i * 4 + k] * v_im[k * 4 + j]
            var rhs_r = lr * v_re[i * 4 + j] - li * v_im[i * 4 + j]
            var rhs_i = lr * v_im[i * 4 + j] + li * v_re[i * 4 + j]
            assert_almost_equal(lhs_r, rhs_r, atol=1e-10)
            assert_almost_equal(lhs_i, rhs_i, atol=1e-10)


def test_qz_decomposition_reconstruction_and_structure() raises:
    var ctx = DeviceContext.cpu()
    var a = Static[DType.float64, 4, 4](
        [
            2.0,
            1.0,
            3.0,
            -1.0,
            -1.0,
            4.0,
            0.5,
            2.0,
            0.0,
            1.5,
            -2.0,
            1.0,
            1.0,
            -0.5,
            2.0,
            3.0,
        ],
        ctx,
    )
    var b = Static[DType.float64, 4, 4](
        [
            3.0,
            0.5,
            1.0,
            0.0,
            0.5,
            4.0,
            -0.5,
            1.0,
            1.0,
            -0.5,
            5.0,
            0.5,
            0.0,
            1.0,
            0.5,
            3.0,
        ],
        ctx,
    )
    var aa, bb, q, z = qz(a, b).unpack()
    # Check Q @ AA @ Z^T == A and Q @ BB @ Z^T == B
    var zt = z.transpose()
    var a_rec = matmul(matmul(q, aa), zt)
    var b_rec = matmul(matmul(q, bb), zt)
    for i in range(16):
        assert_almost_equal(a_rec[i], a[i], atol=1e-10)
        assert_almost_equal(b_rec[i], b[i], atol=1e-10)

    # Check BB is upper triangular and AA is upper quasi-triangular
    for i in range(4):
        for j in range(i):
            assert_almost_equal(bb[i, j], 0.0, atol=1e-10)
        for j in range(i - 1):
            assert_almost_equal(aa[i, j], 0.0, atol=1e-10)

    # Check Q^T Q == I and Z^T Z == I
    var qtq = matmul(q.transpose(), q)
    var ztz = matmul(z.transpose(), z)
    for i in range(4):
        for j in range(4):
            var eye_ij = 1.0 if i == j else 0.0
            assert_almost_equal(qtq[i, j], eye_ij, atol=1e-10)
            assert_almost_equal(ztz[i, j], eye_ij, atol=1e-10)


def test_solve_discrete_are_riccati_residual() raises:
    var ctx = DeviceContext.cpu()
    # Classic 2-state discrete LQR double integrator
    var a = Dynamic[DType.float64, 2](
        row_major(_dyn_shape[2](2, 2)), [1.0, 1.0, 0.0, 1.0], ctx
    )
    var b = Dynamic[DType.float64, 2](
        row_major(_dyn_shape[2](2, 1)), [0.5, 1.0], ctx
    )
    var q = Dynamic[DType.float64, 2](
        row_major(_dyn_shape[2](2, 2)), [1.0, 0.0, 0.0, 1.0], ctx
    )
    var r = Dynamic[DType.float64, 2](
        row_major(_dyn_shape[2](1, 1)), [1.0], ctx
    )

    var x = solve_discrete_are(a, b, q, r)
    # Check Riccati residual: A^T X A - X - A^T X B (R + B^T X B)^{-1} B^T X A + Q == 0
    var at = a.transpose()
    var bt = b.transpose()
    var atxa = matmul(matmul(at, x), a)
    var atxb = matmul(matmul(at, x), b)  # 2x1
    var btxa = matmul(matmul(bt, x), a)  # 1x2
    var btxb = matmul(matmul(bt, x), b)  # 1x1
    var denom = r[0, 0] + btxb[0, 0]
    for i in range(2):
        for j in range(2):
            var resid = (
                atxa[i, j]
                - x[i, j]
                - (atxb[i, 0] * btxa[0, j]) / denom
                + q[i, j]
            )
            assert_almost_equal(resid, 0.0, atol=1e-11)


def test_eig_banded_and_expm_frechet() raises:
    var ctx = DeviceContext.cpu()
    # Pentadiagonal (kd=2) symmetric 6x6 matrix in upper banded form (3 x 6)
    var n = 6
    var ab = Static[DType.float64, 3, 6](
        [
            0.0,
            0.0,
            0.5,
            0.5,
            0.5,
            0.5,
            0.0,
            -1.0,
            -1.0,
            -1.0,
            -1.0,
            -1.0,
            4.0,
            4.0,
            4.0,
            4.0,
            4.0,
            4.0,
        ],
        ctx,
    )
    var dense_h = List[Float64](length=n * n, fill=0.0)
    for i in range(n):
        dense_h[i * n + i] = 4.0
        if i + 1 < n:
            dense_h[i * n + (i + 1)] = -1.0
            dense_h[(i + 1) * n + i] = -1.0
        if i + 2 < n:
            dense_h[i * n + (i + 2)] = 0.5
            dense_h[(i + 2) * n + i] = 0.5
    var dense = Dynamic[DType.float64, 2](
        row_major(_dyn_shape[2](n, n)), dense_h^, ctx
    )
    var ref_e = eigh(dense)
    var band_e = eig_banded(ab, lower=False)
    for i in range(n):
        assert_almost_equal(band_e.values[i], ref_e.values[i], atol=1e-10)

    # expm_frechet vs central finite difference (expm(A + hE) - expm(A - hE)) / (2h)
    var a = Static[DType.float64, 3, 3](
        [0.4, -0.2, 0.1, 0.3, 0.5, -0.1, -0.2, 0.1, 0.6], ctx
    )
    var e = Static[DType.float64, 3, 3](
        [0.1, 0.2, -0.1, -0.3, 0.05, 0.2, 0.15, -0.2, 0.1], ctx
    )
    var ea, frechet = expm_frechet(a, e)
    var ea_ref = expm(a)
    var h = 1e-6
    var a_plus = a + (e * h)
    var a_minus = a - (e * h)
    var ep = expm(a_plus)
    var em = expm(a_minus)
    for i in range(9):
        assert_almost_equal(ea[i], ea_ref[i], atol=1e-12)
        var fd = (ep[i] - em[i]) / (2.0 * h)
        assert_almost_equal(frechet[i], fd, atol=1e-7)


def test_blocked_ldl_and_dynamic_linalg_parity() raises:
    var ctx = DeviceContext.cpu()
    # Blocked Dynamic LDL (using small block=4 on 10x10 indefinite symmetric matrix)
    var n = 10
    var sym_h = List[Float64](length=n * n, fill=0.0)
    for i in range(n):
        sym_h[i * n + i] = 0.0 if (i % 3 == 0) else Float64((i % 5) - 2) * 2.0
        for j in range(i + 1, n):
            var v = Float64(((i + 2 * j) % 7) - 3) * 0.5
            sym_h[i * n + j] = v
            sym_h[j * n + i] = v
    var sym = Dynamic[DType.float64, 2](
        row_major(_dyn_shape[2](n, n)), sym_h.copy(), ctx
    )
    var f_ldl = ldl(sym, block=4)
    var rec = matmul(matmul(f_ldl.lu, f_ldl.d), f_ldl.lu.transpose())
    for i in range(n * n):
        assert_almost_equal(rec[i], sym_h[i], atol=1e-10)

    # Dynamic pinv
    var rect = Dynamic[DType.float64, 2](
        row_major(_dyn_shape[2](3, 2)),
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        ctx,
    )
    var p = pinv(rect)
    var prod = matmul(p, rect)
    for i in range(2):
        for j in range(2):
            assert_almost_equal(prod[i, j], 1.0 if i == j else 0.0, atol=1e-10)

    # Dynamic expm, logm, sqrtm roundtrips
    var spd = Dynamic[DType.float64, 2](
        row_major(_dyn_shape[2](3, 3)),
        [4.0, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.0],
        ctx,
    )
    var s = sqrtm(spd)
    var s2 = matmul(s, s)
    var l = logm(spd)
    var el = expm(l)
    for i in range(9):
        assert_almost_equal(s2[i], spd[i], atol=1e-10)
        assert_almost_equal(el[i], spd[i], atol=1e-10)

    # Dynamic solve_sylvester and solve_continuous_lyapunov
    var a_dyn = Dynamic[DType.float64, 2](
        row_major(_dyn_shape[2](2, 2)), [-3.0, 1.0, 0.0, -2.0], ctx
    )
    var b_dyn = Dynamic[DType.float64, 2](
        row_major(_dyn_shape[2](2, 2)), [-4.0, 0.5, 0.0, -1.0], ctx
    )
    var q_dyn = Dynamic[DType.float64, 2](
        row_major(_dyn_shape[2](2, 2)), [1.0, 2.0, 3.0, 4.0], ctx
    )
    var x_syl = solve_sylvester(a_dyn, b_dyn, q_dyn)
    var lhs_syl = matmul(a_dyn, x_syl) + matmul(x_syl, b_dyn)
    for i in range(4):
        assert_almost_equal(lhs_syl[i], q_dyn[i], atol=1e-10)

    var x_lyap = solve_continuous_lyapunov(a_dyn, q_dyn)
    var lhs_lyap = matmul(a_dyn, x_lyap) + matmul(x_lyap, a_dyn.transpose())
    for i in range(4):
        assert_almost_equal(lhs_lyap[i], q_dyn[i], atol=1e-10)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
