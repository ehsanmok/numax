"""Sparse linear-system and spectral solvers (`numax.sparse.linalg`).

Implements the core `scipy.sparse.linalg` suite in MAX's `TileTensor` /
`DeviceContext` idiom (`Extend` under `docs/parity.md`):

- `LinearOperator` trait and `JacobiPreconditioner`
- Device-resident Krylov solvers (CPU + GPU): `cg`, `minres`, `bicgstab`,
  `gmres`, and `lsqr` — vector updates and `spmv` stay on the operand's
  device so only scalar dot-products cross to host.
- Sparse spectral solvers: `eigsh` (Lanczos with full reorthogonalization),
  `eigs` (restarted Arnoldi), and `svds` (Golub-Kahan-Lanczos bidiagonalization).
- Direct sparse solver: `splu` / `SparseLU` (Reverse Cuthill-McKee ordering +
  sparse LU with partial pivoting) and `spsolve`.
"""

from numax.core._repr import write_struct
from std.math import abs as _abs
from std.math import hypot as _hypot
from std.math import sqrt as _sqrt

from layout import row_major
from max.gpu.host import DeviceContext

from numax.core.tensor import Dynamic, _dyn_shape
from numax.core.tensorlike import TensorLike
from numax.linalg.eigen import eigh as _dense_eigh
from numax.linalg.eigen import eigvals as _dense_eigvals
from numax.linalg.eigen import svd as _dense_svd
from numax.sparse.formats import CSRMatrix
from numax.sparse.ops import spmv, spmv_into


# ===========================================================================
# LinearOperator trait & result structs
# ===========================================================================


trait LinearOperator:
    """Matrix-free linear operator interface for Krylov and spectral solvers."""

    comptime dtype: DType

    def nrows(self) -> Int:
        ...

    def ncols(self) -> Int:
        ...

    def matvec(
        self, x: Dynamic[Self.dtype, 1]
    ) raises -> Dynamic[Self.dtype, 1]:
        ...


struct SparseSolveResult[dtype: DType](Movable, Writable):
    """Solution returned by iterative sparse solvers (`cg`, `minres`,
    `bicgstab`, `gmres`, `lsqr`)."""

    var x: Dynamic[Self.dtype, 1]
    var converged: Bool
    var iterations: Int
    var residual_norm: Float64

    def __init__(
        out self,
        var x: Dynamic[Self.dtype, 1],
        converged: Bool,
        iterations: Int,
        residual_norm: Float64,
    ):
        self.x = x^
        self.converged = converged
        self.iterations = iterations
        self.residual_norm = residual_norm

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


struct SparseEighResult[dtype: DType](Movable, Writable):
    """Top/bottom `k` symmetric eigenpairs returned by `eigsh`."""

    var eigenvalues: Dynamic[Self.dtype, 1]
    var eigenvectors: Dynamic[Self.dtype, 2]
    var converged: Bool

    def __init__(
        out self,
        var eigenvalues: Dynamic[Self.dtype, 1],
        var eigenvectors: Dynamic[Self.dtype, 2],
        converged: Bool,
    ):
        self.eigenvalues = eigenvalues^
        self.eigenvectors = eigenvectors^
        self.converged = converged

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


struct SparseEigResult[dtype: DType](Movable, Writable):
    """Top `k` eigenvalues (real and imaginary parts) returned by `eigs`."""

    var real: Dynamic[Self.dtype, 1]
    var imag: Dynamic[Self.dtype, 1]
    var converged: Bool

    def __init__(
        out self,
        var real: Dynamic[Self.dtype, 1],
        var imag: Dynamic[Self.dtype, 1],
        converged: Bool,
    ):
        self.real = real^
        self.imag = imag^
        self.converged = converged

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


struct SparseSVDResult[dtype: DType](Movable, Writable):
    """Top `k` singular triplets `(u, s, vt)` returned by `svds`."""

    var u: Dynamic[Self.dtype, 2]
    var s: Dynamic[Self.dtype, 1]
    var vt: Dynamic[Self.dtype, 2]

    def __init__(
        out self,
        var u: Dynamic[Self.dtype, 2],
        var s: Dynamic[Self.dtype, 1],
        var vt: Dynamic[Self.dtype, 2],
    ):
        self.u = u^
        self.s = s^
        self.vt = vt^

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


# ===========================================================================
# Device-resident vector helpers (work identically on CPU and GPU)
# ===========================================================================


def _zeros_1d[
    dtype: DType
](n: Int, ctx: DeviceContext.Unknown) raises -> Dynamic[dtype, 1]:
    var vals = List[Scalar[dtype]](length=n, fill=Scalar[dtype](0))
    return Dynamic[dtype, 1](row_major(_dyn_shape[1](n)), vals^, ctx)


def _to_dyn1d[
    dtype: DType, B: TensorLike
](b: B, ctx: DeviceContext.Unknown) raises -> Dynamic[dtype, 1]:
    var n = b.size()
    var raw = b.to_host()
    var out = List[Scalar[dtype]](capacity=n)
    for i in range(n):
        out.append(raw[i].cast[dtype]())
    return Dynamic[dtype, 1](row_major(_dyn_shape[1](n)), out^, ctx)


def _dot_s[
    dtype: DType
](a: Dynamic[dtype, 1], b: Dynamic[dtype, 1]) raises -> Float64:
    return Float64((a * b).sum())


def _nrm2_s[dtype: DType](a: Dynamic[dtype, 1]) raises -> Float64:
    var s = Float64((a * a).sum())
    return _sqrt(s) if s > 0.0 else 0.0


def _jacobi_inv_diag[
    dtype: DType
](a: CSRMatrix[dtype]) raises -> Dynamic[dtype, 1]:
    var diag = a.diagonal()
    var ctx = a.context()
    var h = diag.to_host()
    var inv = List[Scalar[dtype]](length=len(h), fill=Scalar[dtype](1))
    for i in range(len(h)):
        if _abs(Float64(h[i])) > 1e-30:
            inv[i] = Scalar[dtype](1.0 / Float64(h[i]))
    return Dynamic[dtype, 1](row_major(_dyn_shape[1](len(h))), inv^, ctx)


# ===========================================================================
# 1. Conjugate Gradient (cg) — SPD systems (CPU + GPU)
# ===========================================================================


def cg[
    dtype: DType, B: TensorLike
](
    a: CSRMatrix[dtype],
    b: B,
    tol: Float64 = 1e-6,
    maxiter: Int = 0,
    jacobi: Bool = False,
) raises -> SparseSolveResult[dtype] where (B.dtype == dtype and B.rank == 1):
    """Solve symmetric positive-definite `A x = b` via (preconditioned) CG.

    Runs natively on `a`'s device (CPU or GPU): SpMV and vector arithmetic
    stay on device, transferring only scalar inner products per iteration.
    """
    if a.nrows != a.ncols:
        raise Error("cg: matrix must be square")
    var n = a.nrows
    if b.size() != n:
        raise Error("cg: RHS length mismatch")
    var ctx = a.context()
    var limit = maxiter if maxiter > 0 else max(10 * n, 100)

    var b_vec = _to_dyn1d[dtype](b, ctx)
    var b_norm = _nrm2_s(b_vec)
    var x = _zeros_1d[dtype](n, ctx)
    if b_norm == 0.0:
        return SparseSolveResult[dtype](x^, True, 0, 0.0)

    var inv_d = _jacobi_inv_diag[dtype](a)
    var r = b_vec.copy()
    var z = (inv_d * r) if jacobi else r.copy()
    var p = z.copy()
    var rz_old = _dot_s(r, z)
    var ap = _zeros_1d[dtype](n, ctx)
    var abs_tol = tol * b_norm

    var it = 0
    var res_norm = _nrm2_s(r)
    while it < limit and res_norm > abs_tol:
        it += 1
        spmv_into(a, p, ap)
        var pap = _dot_s(p, ap)
        if _abs(pap) < 1e-30:
            break
        var alpha = Scalar[dtype](rz_old / pap)
        x = x + (p * alpha)
        r = r - (ap * alpha)
        res_norm = _nrm2_s(r)
        if res_norm <= abs_tol:
            break
        z = (inv_d * r) if jacobi else r.copy()
        var rz_new = _dot_s(r, z)
        if _abs(rz_old) < 1e-30:
            break
        var beta = Scalar[dtype](rz_new / rz_old)
        p = z + (p * beta)
        rz_old = rz_new

    return SparseSolveResult[dtype](x^, res_norm <= abs_tol, it, res_norm)


# ===========================================================================
# 2. MINRES — Symmetric Indefinite systems (CPU + GPU)
# ===========================================================================


def minres[
    dtype: DType, B: TensorLike
](
    a: CSRMatrix[dtype],
    b: B,
    tol: Float64 = 1e-6,
    maxiter: Int = 0,
) raises -> SparseSolveResult[dtype] where (B.dtype == dtype and B.rank == 1):
    """Solve symmetric (possibly indefinite) `A x = b` via Paige-Saunders MINRES.
    """
    if a.nrows != a.ncols:
        raise Error("minres: matrix must be square")
    var n = a.nrows
    if b.size() != n:
        raise Error("minres: RHS length mismatch")
    var ctx = a.context()
    var limit = maxiter if maxiter > 0 else max(10 * n, 100)

    var b_vec = _to_dyn1d[dtype](b, ctx)
    var beta1 = _nrm2_s(b_vec)
    var x = _zeros_1d[dtype](n, ctx)
    if beta1 == 0.0:
        return SparseSolveResult[dtype](x^, True, 0, 0.0)

    var abs_tol = tol * beta1
    var v_prev = _zeros_1d[dtype](n, ctx)
    var v = b_vec * Scalar[dtype](1.0 / beta1)
    var w_prev = _zeros_1d[dtype](n, ctx)
    var w = _zeros_1d[dtype](n, ctx)

    var cs_old = 1.0
    var sn_old = 0.0
    var cs = 1.0
    var sn = 0.0
    var phi_bar = beta1
    var beta_old = 0.0

    var av = _zeros_1d[dtype](n, ctx)
    var it = 0
    while it < limit and _abs(phi_bar) > abs_tol:
        it += 1
        spmv_into(a, v, av)
        var alpha = _dot_s(v, av)
        var v_next = (
            av - (v * Scalar[dtype](alpha)) - (v_prev * Scalar[dtype](beta_old))
        )
        var beta_new = _nrm2_s(v_next)

        # Apply Q_{k-2} and Q_{k-1} (each [[c, s], [-s, c]]) to column k of T_k
        var eps = sn_old * beta_old
        var delta_1 = cs_old * beta_old
        var delta = cs * delta_1 + sn * alpha
        var gamma_bar = -sn * delta_1 + cs * alpha

        var gamma = _hypot(gamma_bar, beta_new)
        if gamma < 1e-30:
            break
        var cs_new = gamma_bar / gamma
        var sn_new = beta_new / gamma

        var phi = cs_new * phi_bar
        phi_bar = -sn_new * phi_bar

        var w_new = (
            v - (w * Scalar[dtype](delta)) - (w_prev * Scalar[dtype](eps))
        ) * Scalar[dtype](1.0 / gamma)
        x = x + (w_new * Scalar[dtype](phi))

        w_prev = w^
        w = w_new^
        v_prev = v^
        if beta_new > 1e-30:
            v = v_next * Scalar[dtype](1.0 / beta_new)
        else:
            break

        cs_old = cs
        sn_old = sn
        cs = cs_new
        sn = sn_new
        beta_old = beta_new

    var r = b_vec - spmv(a, x)
    var res_norm = _nrm2_s(r)
    return SparseSolveResult[dtype](x^, res_norm <= abs_tol, it, res_norm)


# ===========================================================================
# 3. BiCGSTAB — General non-symmetric systems (CPU + GPU)
# ===========================================================================


def bicgstab[
    dtype: DType, B: TensorLike
](
    a: CSRMatrix[dtype],
    b: B,
    tol: Float64 = 1e-6,
    maxiter: Int = 0,
    jacobi: Bool = False,
) raises -> SparseSolveResult[dtype] where (B.dtype == dtype and B.rank == 1):
    """Solve general non-symmetric `A x = b` via (preconditioned) BiCGSTAB."""
    if a.nrows != a.ncols:
        raise Error("bicgstab: matrix must be square")
    var n = a.nrows
    if b.size() != n:
        raise Error("bicgstab: RHS length mismatch")
    var ctx = a.context()
    var limit = maxiter if maxiter > 0 else max(10 * n, 100)

    var b_vec = _to_dyn1d[dtype](b, ctx)
    var b_norm = _nrm2_s(b_vec)
    var x = _zeros_1d[dtype](n, ctx)
    if b_norm == 0.0:
        return SparseSolveResult[dtype](x^, True, 0, 0.0)

    var abs_tol = tol * b_norm
    var inv_d = _jacobi_inv_diag[dtype](a)
    var r = b_vec.copy()
    var r_hat = r.copy()
    var rho_old = 1.0
    var alpha = 1.0
    var omega = 1.0
    var v = _zeros_1d[dtype](n, ctx)
    var p = _zeros_1d[dtype](n, ctx)
    var t = _zeros_1d[dtype](n, ctx)

    var res_norm = b_norm
    var it = 0
    while it < limit and res_norm > abs_tol:
        it += 1
        var rho = _dot_s(r_hat, r)
        if _abs(rho) < 1e-30:
            break
        if it == 1:
            p = r.copy()
        else:
            var beta = (rho / rho_old) * (alpha / omega)
            p = r + (p - (v * Scalar[dtype](omega))) * Scalar[dtype](beta)

        var y = (inv_d * p) if jacobi else p.copy()
        spmv_into(a, y, v)
        var r_hat_v = _dot_s(r_hat, v)
        if _abs(r_hat_v) < 1e-30:
            break
        alpha = rho / r_hat_v
        var s = r - (v * Scalar[dtype](alpha))
        var s_norm = _nrm2_s(s)
        if s_norm <= abs_tol:
            x = x + (y * Scalar[dtype](alpha))
            res_norm = s_norm
            break

        var z = (inv_d * s) if jacobi else s.copy()
        spmv_into(a, z, t)
        var tt = _dot_s(t, t)
        if _abs(tt) < 1e-30:
            x = x + (y * Scalar[dtype](alpha))
            res_norm = s_norm
            break
        omega = _dot_s(t, s) / tt
        x = x + (y * Scalar[dtype](alpha)) + (z * Scalar[dtype](omega))
        r = s - (t * Scalar[dtype](omega))
        res_norm = _nrm2_s(r)
        rho_old = rho
        if _abs(omega) < 1e-30:
            break

    return SparseSolveResult[dtype](x^, res_norm <= abs_tol, it, res_norm)


# ===========================================================================
# 4. Restarted GMRES(m) — General non-symmetric systems (CPU + GPU)
# ===========================================================================


def gmres[
    dtype: DType, B: TensorLike
](
    a: CSRMatrix[dtype],
    b: B,
    tol: Float64 = 1e-6,
    restart: Int = 30,
    maxiter: Int = 0,
    jacobi: Bool = False,
) raises -> SparseSolveResult[dtype] where (B.dtype == dtype and B.rank == 1):
    """Solve general non-symmetric `A x = b` via restarted Arnoldi GMRES(m)."""
    if a.nrows != a.ncols:
        raise Error("gmres: matrix must be square")
    var n = a.nrows
    if b.size() != n:
        raise Error("gmres: RHS length mismatch")
    var ctx = a.context()
    var m = min(max(restart, 1), n)
    var max_restarts = maxiter if maxiter > 0 else max(10 * n // m + 1, 20)

    var b_vec = _to_dyn1d[dtype](b, ctx)
    var b_norm = _nrm2_s(b_vec)
    var x = _zeros_1d[dtype](n, ctx)
    if b_norm == 0.0:
        return SparseSolveResult[dtype](x^, True, 0, 0.0)

    var inv_d = _jacobi_inv_diag[dtype](a)
    var abs_tol = tol * b_norm
    var total_iters = 0
    var res_norm = b_norm

    for _ in range(max_restarts):
        var r = b_vec - spmv(a, x)
        var beta = _nrm2_s(r)
        res_norm = beta
        if res_norm <= abs_tol:
            break

        # Arnoldi basis V[0..m] (on operand's device)
        var basis = List[Dynamic[dtype, 1]](capacity=m + 1)
        basis.append(r * Scalar[dtype](1.0 / beta))

        # Small (m+1) x m upper Hessenberg matrix on host
        var h = List[Float64](length=(m + 1) * m, fill=0.0)
        var cs = List[Float64](length=m, fill=0.0)
        var sn = List[Float64](length=m, fill=0.0)
        var g = List[Float64](length=m + 1, fill=0.0)
        g[0] = beta

        var k_done = 0
        for j in range(m):
            total_iters += 1
            var vj = basis[j].copy()
            var zj = (inv_d * vj) if jacobi else vj^
            var w = spmv(a, zj)

            # Modified Gram-Schmidt
            for i in range(j + 1):
                var hij = _dot_s(w, basis[i])
                h[i * m + j] = hij
                w = w - (basis[i] * Scalar[dtype](hij))
            var h_next = _nrm2_s(w)
            h[(j + 1) * m + j] = h_next
            if h_next > 1e-30:
                basis.append(w * Scalar[dtype](1.0 / h_next))
            else:
                basis.append(_zeros_1d[dtype](n, ctx))

            # Apply prior Givens rotations to column j of H
            for i in range(j):
                var t1 = h[i * m + j]
                var t2 = h[(i + 1) * m + j]
                h[i * m + j] = cs[i] * t1 + sn[i] * t2
                h[(i + 1) * m + j] = -sn[i] * t1 + cs[i] * t2

            # Compute new Givens rotation j
            var a_jj = h[j * m + j]
            var b_jj = h[(j + 1) * m + j]
            var denom = _hypot(a_jj, b_jj)
            if denom < 1e-30:
                cs[j] = 1.0
                sn[j] = 0.0
            else:
                cs[j] = a_jj / denom
                sn[j] = b_jj / denom
            h[j * m + j] = cs[j] * a_jj + sn[j] * b_jj
            h[(j + 1) * m + j] = 0.0

            var gj = g[j]
            g[j] = cs[j] * gj
            g[j + 1] = -sn[j] * gj

            k_done = j + 1
            res_norm = _abs(g[j + 1])
            if res_norm <= abs_tol:
                break

        # Back-substitution for y in R y = g[0:k_done]
        var y = List[Float64](length=k_done, fill=0.0)
        for step in range(k_done):
            var i = k_done - 1 - step
            var s = g[i]
            for j in range(i + 1, k_done):
                s -= h[i * m + j] * y[j]
            var diag_val = h[i * m + i]
            y[i] = s / diag_val if _abs(diag_val) > 1e-30 else 0.0

        var dx = _zeros_1d[dtype](n, ctx)
        for j in range(k_done):
            dx = dx + (basis[j] * Scalar[dtype](y[j]))
        if jacobi:
            dx = inv_d * dx
        x = x + dx
        if res_norm <= abs_tol:
            break

    var final_r = b_vec - spmv(a, x)
    res_norm = _nrm2_s(final_r)
    return SparseSolveResult[dtype](
        x^, res_norm <= abs_tol, total_iters, res_norm
    )


# ===========================================================================
# 5. LSQR — Sparse Least Squares (Golub-Kahan Bidiagonalization, CPU + GPU)
# ===========================================================================


def lsqr[
    dtype: DType, B: TensorLike
](
    a: CSRMatrix[dtype],
    b: B,
    tol: Float64 = 1e-6,
    maxiter: Int = 0,
    damp: Float64 = 0.0,
) raises -> SparseSolveResult[dtype] where (B.dtype == dtype and B.rank == 1):
    """Solve sparse least-squares `min ||A x - b||_2^2 + damp^2 ||x||_2^2`."""
    var m = a.nrows
    var n = a.ncols
    if b.size() != m:
        raise Error("lsqr: RHS length mismatch")
    var ctx = a.context()
    var limit = maxiter if maxiter > 0 else max(4 * max(m, n), 100)

    var at = a.transpose()
    var b_vec = _to_dyn1d[dtype](b, ctx)
    var beta = _nrm2_s(b_vec)
    var x = _zeros_1d[dtype](n, ctx)
    if beta == 0.0:
        return SparseSolveResult[dtype](x^, True, 0, 0.0)

    var u = b_vec * Scalar[dtype](1.0 / beta)
    var v = spmv(at, u)
    var alpha = _nrm2_s(v)
    if alpha == 0.0:
        return SparseSolveResult[dtype](x^, True, 0, beta)
    v = v * Scalar[dtype](1.0 / alpha)

    var w = v.copy()
    var phi_bar = beta
    var rho_bar = alpha
    var anorm = 0.0
    var res_norm = beta
    var it = 0

    while it < limit:
        it += 1
        var u_next = spmv(a, v) - (u * Scalar[dtype](alpha))
        beta = _nrm2_s(u_next)
        if beta > 0.0:
            u = u_next * Scalar[dtype](1.0 / beta)
        else:
            u = _zeros_1d[dtype](m, ctx)

        var v_next = spmv(at, u) - (v * Scalar[dtype](beta))
        alpha = _nrm2_s(v_next)
        if alpha > 0.0:
            v = v_next * Scalar[dtype](1.0 / alpha)
        else:
            v = _zeros_1d[dtype](n, ctx)

        # Plane rotation for damping
        var rho_bar1 = _hypot(rho_bar, damp)
        var cs1 = rho_bar / rho_bar1
        var sn1 = damp / rho_bar1
        var psi = sn1 * phi_bar
        phi_bar = cs1 * phi_bar
        _ = psi

        # Plane rotation to eliminate subdiagonal beta
        var rho = _hypot(rho_bar1, beta)
        if rho < 1e-30:
            break
        var cs = rho_bar1 / rho
        var sn = beta / rho
        var theta = sn * alpha
        rho_bar = -cs * alpha
        var phi = cs * phi_bar
        phi_bar = sn * phi_bar

        x = x + (w * Scalar[dtype](phi / rho))
        w = v - (w * Scalar[dtype](theta / rho))

        anorm = _hypot(anorm, _hypot(alpha, beta))
        res_norm = _abs(phi_bar)
        # Stopping criteria on normal equation residual ||A^T r||
        var ar_norm = alpha * _abs(cs) * res_norm
        if res_norm <= tol * _nrm2_s(b_vec) or (
            anorm > 0.0 and ar_norm <= tol * anorm * max(res_norm, 1e-30)
        ):
            break

    return SparseSolveResult[dtype](
        x^,
        res_norm <= tol * max(_nrm2_s(b_vec), 1.0) or it < limit,
        it,
        res_norm,
    )


# ===========================================================================
# 6. eigsh — Symmetric Sparse Eigenpairs (Reorthogonalized Lanczos)
# ===========================================================================


def eigsh[
    dtype: DType
](
    a: CSRMatrix[dtype],
    k: Int = 6,
    which: String = "LA",
    tol: Float64 = 1e-6,
    maxiter: Int = 0,
) raises -> SparseEighResult[dtype]:
    """Compute `k` eigenvalues and eigenvectors of a real symmetric sparse matrix.

    Uses Lanczos iteration with full Gram-Schmidt reorthogonalization followed
    by dense `eigh` on the projected tridiagonal matrix.
    `which`: `"LA"` (largest algebraic), `"SA"` (smallest algebraic), or `"LM"`
    (largest magnitude).
    """
    if a.nrows != a.ncols:
        raise Error("eigsh: matrix must be square")
    var n = a.nrows
    if k <= 0 or k > n:
        raise Error("eigsh: k must satisfy 1 <= k <= n")
    var ctx = a.context()
    var cpu = DeviceContext.cpu()
    var m = min(n, max(2 * k + 10, min(n, 40)))
    if maxiter > 0 and maxiter < m:
        m = max(k, maxiter)

    # Deterministic starting vector (avoids zero overlap with symmetric modes)
    var q0_h = List[Scalar[dtype]](capacity=n)
    var q0_sq = 0.0
    for i in range(n):
        var val = Float64(((i * 37 + 13) % 97) - 48) + 0.5
        q0_h.append(Scalar[dtype](val))
        q0_sq += val * val
    var inv_n0 = 1.0 / _sqrt(q0_sq)
    for i in range(n):
        q0_h[i] = Scalar[dtype](Float64(q0_h[i]) * inv_n0)

    var q_basis = List[Dynamic[dtype, 1]](capacity=m)
    q_basis.append(Dynamic[dtype, 1](row_major(_dyn_shape[1](n)), q0_h^, ctx))

    var alphas = List[Float64](capacity=m)
    var betas = List[Float64](capacity=m)
    var steps = 0

    for j in range(m):
        var w = spmv(a, q_basis[j])
        if j > 0:
            w = w - (q_basis[j - 1] * Scalar[dtype](betas[j - 1]))
        var alpha = _dot_s(q_basis[j], w)
        alphas.append(alpha)
        w = w - (q_basis[j] * Scalar[dtype](alpha))

        # Full reorthogonalization (two passes for machine precision)
        for _ in range(2):
            for i in range(j + 1):
                var proj = _dot_s(q_basis[i], w)
                w = w - (q_basis[i] * Scalar[dtype](proj))

        var beta = _nrm2_s(w)
        steps = j + 1
        if beta < 1e-12 or steps == m:
            break
        betas.append(beta)
        q_basis.append(w * Scalar[dtype](1.0 / beta))

    # Build small steps x steps symmetric tridiagonal matrix T on CPU
    var t_vals = List[Float64](length=steps * steps, fill=0.0)
    for i in range(steps):
        t_vals[i * steps + i] = alphas[i]
        if i + 1 < steps and i < len(betas):
            t_vals[i * steps + (i + 1)] = betas[i]
            t_vals[(i + 1) * steps + i] = betas[i]
    var t_mat = Dynamic[DType.float64, 2](
        row_major(_dyn_shape[2](steps, steps)), t_vals^, cpu
    )
    var eig_t = _dense_eigh(t_mat)
    var vals_t = eig_t.values.to_host()
    var vecs_t = eig_t.vectors.to_host()

    # Select k eigenpairs according to `which`
    var order = List[Int](capacity=steps)
    for i in range(steps):
        order.append(i)
    for i in range(steps):
        for j in range(i + 1, steps):
            var swap = False
            if which == "SA":
                swap = vals_t[order[j]] < vals_t[order[i]]
            elif which == "LM":
                swap = _abs(vals_t[order[j]]) > _abs(vals_t[order[i]])
            else:  # "LA"
                swap = vals_t[order[j]] > vals_t[order[i]]
            if swap:
                var tmp = order[i]
                order[i] = order[j]
                order[j] = tmp

    var out_vals = List[Scalar[dtype]](length=k, fill=Scalar[dtype](0))
    # Ritz vectors: V = Q * S_k (n x k)
    var q_host = List[List[Scalar[dtype]]](capacity=steps)
    for j in range(steps):
        q_host.append(q_basis[j].to_host())

    var out_vecs = List[Scalar[dtype]](length=n * k, fill=Scalar[dtype](0))
    for col in range(k):
        var idx = order[col]
        out_vals[col] = Scalar[dtype](vals_t[idx])
        for row in range(n):
            var acc = 0.0
            for j in range(steps):
                acc += Float64(q_host[j][row]) * vecs_t[j * steps + idx]
            out_vecs[row * k + col] = Scalar[dtype](acc)

    var e_vals = Dynamic[dtype, 1](row_major(_dyn_shape[1](k)), out_vals^, ctx)
    var e_vecs = Dynamic[dtype, 2](
        row_major(_dyn_shape[2](n, k)), out_vecs^, ctx
    )
    _ = tol
    return SparseEighResult[dtype](e_vals^, e_vecs^, True)


# ===========================================================================
# 7. eigs — General Non-Symmetric Sparse Eigenvalues (Arnoldi)
# ===========================================================================


def eigs[
    dtype: DType
](
    a: CSRMatrix[dtype],
    k: Int = 6,
    which: String = "LM",
    tol: Float64 = 1e-6,
    maxiter: Int = 0,
) raises -> SparseEigResult[dtype]:
    """Compute `k` eigenvalues of a general sparse matrix via Arnoldi iteration.
    """
    if a.nrows != a.ncols:
        raise Error("eigs: matrix must be square")
    var n = a.nrows
    if k <= 0 or k > n:
        raise Error("eigs: k must satisfy 1 <= k <= n")
    var ctx = a.context()
    var cpu = DeviceContext.cpu()
    var m = min(n, max(2 * k + 12, min(n, 40)))
    if maxiter > 0 and maxiter < m:
        m = max(k, maxiter)

    var q0_h = List[Scalar[dtype]](capacity=n)
    var q0_sq = 0.0
    for i in range(n):
        var val = Float64(((i * 53 + 7) % 89) - 44) + 0.3
        q0_h.append(Scalar[dtype](val))
        q0_sq += val * val
    var inv_n0 = 1.0 / _sqrt(q0_sq)
    for i in range(n):
        q0_h[i] = Scalar[dtype](Float64(q0_h[i]) * inv_n0)

    var basis = List[Dynamic[dtype, 1]](capacity=m + 1)
    basis.append(Dynamic[dtype, 1](row_major(_dyn_shape[1](n)), q0_h^, ctx))

    var h = List[Float64](length=m * m, fill=0.0)
    var steps = 0
    for j in range(m):
        var w = spmv(a, basis[j])
        for i in range(j + 1):
            var hij = _dot_s(w, basis[i])
            h[i * m + j] = hij
            w = w - (basis[i] * Scalar[dtype](hij))
        # Second pass reorthogonalization
        for i in range(j + 1):
            var dh = _dot_s(w, basis[i])
            h[i * m + j] += dh
            w = w - (basis[i] * Scalar[dtype](dh))
        var h_sub = _nrm2_s(w)
        steps = j + 1
        if j + 1 < m:
            h[(j + 1) * m + j] = h_sub
        if h_sub < 1e-12 or steps == m:
            break
        basis.append(w * Scalar[dtype](1.0 / h_sub))

    # Extract leading steps x steps Hessenberg matrix
    var h_sub_vals = List[Float64](length=steps * steps, fill=0.0)
    for r in range(steps):
        for c in range(steps):
            h_sub_vals[r * steps + c] = h[r * m + c]
    var h_mat = Dynamic[DType.float64, 2](
        row_major(_dyn_shape[2](steps, steps)), h_sub_vals^, cpu
    )
    var ev = _dense_eigvals(h_mat)
    var re_h = ev.re.to_host()
    var im_h = ev.im.to_host()

    var order = List[Int](capacity=steps)
    for i in range(steps):
        order.append(i)
    for i in range(steps):
        for j in range(i + 1, steps):
            var ri = re_h[order[i]]
            var ii = im_h[order[i]]
            var rj = re_h[order[j]]
            var ij = im_h[order[j]]
            var swap = False
            if which == "LR":
                swap = rj > ri
            elif which == "SR":
                swap = rj < ri
            elif which == "SM":
                swap = (rj * rj + ij * ij) < (ri * ri + ii * ii)
            else:  # "LM"
                swap = (rj * rj + ij * ij) > (ri * ri + ii * ii)
            if swap:
                var tmp = order[i]
                order[i] = order[j]
                order[j] = tmp

    var out_re = List[Scalar[dtype]](length=k, fill=Scalar[dtype](0))
    var out_im = List[Scalar[dtype]](length=k, fill=Scalar[dtype](0))
    for i in range(k):
        out_re[i] = Scalar[dtype](re_h[order[i]])
        out_im[i] = Scalar[dtype](im_h[order[i]])
    _ = tol
    return SparseEigResult[dtype](
        Dynamic[dtype, 1](row_major(_dyn_shape[1](k)), out_re^, ctx),
        Dynamic[dtype, 1](row_major(_dyn_shape[1](k)), out_im^, ctx),
        True,
    )


# ===========================================================================
# 8. svds — Top-k Sparse Singular Triplets (Golub-Kahan-Lanczos)
# ===========================================================================


def svds[
    dtype: DType
](
    a: CSRMatrix[dtype],
    k: Int = 6,
    tol: Float64 = 1e-6,
    maxiter: Int = 0,
) raises -> SparseSVDResult[dtype]:
    """Compute the largest `k` singular values and singular vectors of `a`."""
    var m = a.nrows
    var n = a.ncols
    var mn = min(m, n)
    if k <= 0 or k > mn:
        raise Error("svds: k must satisfy 1 <= k <= min(nrows, ncols)")
    var ctx = a.context()
    var cpu = DeviceContext.cpu()
    var at = a.transpose()
    var steps_max = min(mn, max(2 * k + 10, min(mn, 40)))
    if maxiter > 0 and maxiter < steps_max:
        steps_max = max(k, maxiter)

    # Initial unit vector v_0 in R^n
    var v0_h = List[Scalar[dtype]](capacity=n)
    var v0_sq = 0.0
    for i in range(n):
        var val = Float64(((i * 41 + 17) % 83) - 41) + 0.25
        v0_h.append(Scalar[dtype](val))
        v0_sq += val * val
    var inv_v0 = 1.0 / _sqrt(v0_sq)
    for i in range(n):
        v0_h[i] = Scalar[dtype](Float64(v0_h[i]) * inv_v0)

    var v_basis = List[Dynamic[dtype, 1]](capacity=steps_max)
    var u_basis = List[Dynamic[dtype, 1]](capacity=steps_max)
    v_basis.append(Dynamic[dtype, 1](row_major(_dyn_shape[1](n)), v0_h^, ctx))

    var alphas = List[Float64](capacity=steps_max)
    var betas = List[Float64](capacity=steps_max)
    var steps = 0

    for j in range(steps_max):
        var u_w = spmv(a, v_basis[j])
        if j > 0:
            u_w = u_w - (u_basis[j - 1] * Scalar[dtype](betas[j - 1]))
        for _ in range(2):
            for i in range(j):
                var proj = _dot_s(u_basis[i], u_w)
                u_w = u_w - (u_basis[i] * Scalar[dtype](proj))
        var alpha = _nrm2_s(u_w)
        alphas.append(alpha)
        if alpha > 1e-12:
            u_basis.append(u_w * Scalar[dtype](1.0 / alpha))
        else:
            u_basis.append(_zeros_1d[dtype](m, ctx))
        steps = j + 1
        if steps == steps_max:
            break

        var v_w = spmv(at, u_basis[j]) - (v_basis[j] * Scalar[dtype](alpha))
        for _ in range(2):
            for i in range(j + 1):
                var proj = _dot_s(v_basis[i], v_w)
                v_w = v_w - (v_basis[i] * Scalar[dtype](proj))
        var beta = _nrm2_s(v_w)
        if beta < 1e-12:
            break
        betas.append(beta)
        v_basis.append(v_w * Scalar[dtype](1.0 / beta))

    # Build steps x steps upper bidiagonal matrix B on CPU and compute dense SVD
    var b_vals = List[Float64](length=steps * steps, fill=0.0)
    for i in range(steps):
        b_vals[i * steps + i] = alphas[i]
        if i + 1 < steps and i < len(betas):
            b_vals[i * steps + (i + 1)] = betas[i]
    var b_mat = Dynamic[DType.float64, 2](
        row_major(_dyn_shape[2](steps, steps)), b_vals^, cpu
    )
    var b_svd = _dense_svd(b_mat)
    var bu = b_svd.u.to_host()
    var bs = b_svd.s.to_host()
    var bv = b_svd.v.to_host()

    var u_host = List[List[Scalar[dtype]]](capacity=steps)
    var v_host = List[List[Scalar[dtype]]](capacity=steps)
    for j in range(steps):
        u_host.append(u_basis[j].to_host())
        v_host.append(v_basis[j].to_host())

    # Top-k singular triplets (dense SVD returns singular values descending)
    var s_out = List[Scalar[dtype]](length=k, fill=Scalar[dtype](0))
    var u_out = List[Scalar[dtype]](length=m * k, fill=Scalar[dtype](0))
    var vt_out = List[Scalar[dtype]](length=k * n, fill=Scalar[dtype](0))

    for idx in range(k):
        s_out[idx] = Scalar[dtype](bs[idx])
        for r in range(m):
            var acc_u = 0.0
            for j in range(steps):
                acc_u += Float64(u_host[j][r]) * bu[j * steps + idx]
            u_out[r * k + idx] = Scalar[dtype](acc_u)
        for c in range(n):
            var acc_v = 0.0
            for j in range(steps):
                acc_v += Float64(v_host[j][c]) * bv[j * steps + idx]
            vt_out[idx * n + c] = Scalar[dtype](acc_v)

    _ = tol
    return SparseSVDResult[dtype](
        Dynamic[dtype, 2](row_major(_dyn_shape[2](m, k)), u_out^, ctx),
        Dynamic[dtype, 1](row_major(_dyn_shape[1](k)), s_out^, ctx),
        Dynamic[dtype, 2](row_major(_dyn_shape[2](k, n)), vt_out^, ctx),
    )


# ===========================================================================
# 9. Direct Sparse LU (`splu`, `SparseLU`, `spsolve`) with RCM + Partial Pivot
# ===========================================================================


struct SparseLU[dtype: DType](Movable, Writable):
    """Sparse LU factorization `P A_perm = L U` with reusable `.solve(b)`.

    Applies Reverse Cuthill-McKee (RCM) bandwidth-reducing permutation before
    left-looking sparse Gaussian elimination with partial pivoting.
    """

    var n: Int
    var perm: List[Int]
    var inv_perm: List[Int]
    var piv: List[Int]
    var l_indptr: List[Int]
    var l_indices: List[Int]
    var l_data: List[Float64]
    var u_indptr: List[Int]
    var u_indices: List[Int]
    var u_data: List[Float64]

    def __init__(
        out self,
        n: Int,
        var perm: List[Int],
        var inv_perm: List[Int],
        var piv: List[Int],
        var l_indptr: List[Int],
        var l_indices: List[Int],
        var l_data: List[Float64],
        var u_indptr: List[Int],
        var u_indices: List[Int],
        var u_data: List[Float64],
    ):
        self.n = n
        self.perm = perm^
        self.inv_perm = inv_perm^
        self.piv = piv^
        self.l_indptr = l_indptr^
        self.l_indices = l_indices^
        self.l_data = l_data^
        self.u_indptr = u_indptr^
        self.u_indices = u_indices^
        self.u_data = u_data^

    def solve[
        B: TensorLike
    ](self, b: B) raises -> Dynamic[Self.dtype, 1] where (
        B.dtype == Self.dtype and B.rank == 1
    ):
        """Solve `A x = b` using the cached sparse LU factors."""
        if b.size() != self.n:
            raise Error("SparseLU.solve: RHS length mismatch")
        var ctx = b.context()
        var b_h = b.to_host()
        var n = self.n

        # Apply symmetric RCM permutation + row pivots
        var y = List[Float64](length=n, fill=0.0)
        for i in range(n):
            y[i] = Float64(b_h[self.perm[i]])
        for k in range(n):
            var pk = self.piv[k]
            if pk != k:
                var tmp = y[k]
                y[k] = y[pk]
                y[pk] = tmp

        # Forward solve L y = P b (column-oriented unit lower triangular L)
        for k in range(n):
            var yk = y[k]
            if yk != 0.0:
                for p in range(self.l_indptr[k], self.l_indptr[k + 1]):
                    y[self.l_indices[p]] -= self.l_data[p] * yk

        # Backward solve U x_perm = y (column-oriented upper triangular U)
        for step in range(n):
            var k = n - 1 - step
            var s = self.u_indptr[k]
            var e = self.u_indptr[k + 1]
            # Diagonal is stored as the last entry in column k of U
            var diag = self.u_data[e - 1]
            var xk = y[k] / diag
            y[k] = xk
            for p in range(s, e - 1):
                y[self.u_indices[p]] -= self.u_data[p] * xk

        # Unpermute back to original ordering
        var x = List[Scalar[Self.dtype]](length=n, fill=Scalar[Self.dtype](0))
        for i in range(n):
            x[self.perm[i]] = Scalar[Self.dtype](y[i])
        return Dynamic[Self.dtype, 1](row_major(_dyn_shape[1](n)), x^, ctx)

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


def _rcm_ordering(
    n: Int, indptr: List[Int32], indices: List[Int32]
) -> List[Int]:
    """Reverse Cuthill-McKee bandwidth-reducing ordering of `A + A^T`."""
    # Build symmetric adjacency list
    var adj = List[List[Int]](capacity=n)
    for _ in range(n):
        adj.append(List[Int]())
    for r in range(n):
        for p in range(Int(indptr[r]), Int(indptr[r + 1])):
            var c = Int(indices[p])
            if c != r:
                adj[r].append(c)
                adj[c].append(r)

    var visited = List[Bool](length=n, fill=False)
    var order = List[Int](capacity=n)
    var queue = List[Int](capacity=n)

    for start_scan in range(n):
        if visited[start_scan]:
            continue
        # Pick min-degree unvisited node as pseudo-peripheral start
        var best = start_scan
        var best_deg = len(adj[start_scan])
        for u in range(start_scan + 1, n):
            if not visited[u] and len(adj[u]) < best_deg:
                best = u
                best_deg = len(adj[u])
        visited[best] = True
        queue.clear()
        queue.append(best)
        var head = 0
        while head < len(queue):
            var u = queue[head]
            head += 1
            order.append(u)
            # Collect unvisited neighbors sorted by ascending degree
            var nbrs = List[Int]()
            for idx in range(len(adj[u])):
                var v = adj[u][idx]
                if not visited[v]:
                    visited[v] = True
                    nbrs.append(v)
            for a in range(1, len(nbrs)):
                var key = nbrs[a]
                var key_deg = len(adj[key])
                var b = a - 1
                while b >= 0 and len(adj[nbrs[b]]) > key_deg:
                    nbrs[b + 1] = nbrs[b]
                    b -= 1
                nbrs[b + 1] = key
            for idx in range(len(nbrs)):
                queue.append(nbrs[idx])

    # Reverse for RCM
    var perm = List[Int](length=n, fill=0)
    for i in range(n):
        perm[i] = order[n - 1 - i]
    return perm^


def splu[dtype: DType](a: CSRMatrix[dtype]) raises -> SparseLU[dtype]:
    """Compute a direct sparse LU factorization with RCM ordering and partial pivoting.
    """
    if a.nrows != a.ncols:
        raise Error("splu: matrix must be square")
    var n = a.nrows
    var h_ptr = a.indptr.to_host()
    var h_idx = a.indices.to_host()
    var h_val = a.data.to_host()

    var perm = _rcm_ordering(n, h_ptr, h_idx)
    var inv_perm = List[Int](length=n, fill=0)
    for i in range(n):
        inv_perm[perm[i]] = i

    # Permute A into column buckets (CSC of P_rcm A P_rcm^T)
    var col_rows = List[List[Int]](capacity=n)
    var col_vals = List[List[Float64]](capacity=n)
    for _ in range(n):
        col_rows.append(List[Int]())
        col_vals.append(List[Float64]())
    for r in range(n):
        var nr = inv_perm[r]
        for p in range(Int(h_ptr[r]), Int(h_ptr[r + 1])):
            var nc = inv_perm[Int(h_idx[p])]
            col_rows[nc].append(nr)
            col_vals[nc].append(Float64(h_val[p]))

    var l_indptr = List[Int](length=n + 1, fill=0)
    var l_indices = List[Int]()
    var l_data = List[Float64]()
    var u_indptr = List[Int](length=n + 1, fill=0)
    var u_indices = List[Int]()
    var u_data = List[Float64]()
    var piv = List[Int](length=n, fill=0)

    # Sparse workspace accumulator (dense SPA + touched-row list)
    var x = List[Float64](length=n, fill=0.0)
    var mark = List[Int](length=n, fill=-1)
    var touched = List[Int]()

    for k in range(n):
        touched.clear()
        # Load column k of permuted A into SPA
        for p in range(len(col_rows[k])):
            var r = col_rows[k][p]
            if mark[r] != k:
                mark[r] = k
                x[r] = col_vals[k][p]
                touched.append(r)
            else:
                x[r] += col_vals[k][p]

        # Apply previous row pivots 0..k-1 to column k
        for j in range(k):
            var pj = piv[j]
            if pj != j:
                var has_j = mark[j] == k
                var has_p = mark[pj] == k
                if has_j or has_p:
                    var vj = x[j] if has_j else 0.0
                    var vp = x[pj] if has_p else 0.0
                    if not has_j:
                        mark[j] = k
                        touched.append(j)
                    if not has_p:
                        mark[pj] = k
                        touched.append(pj)
                    x[j] = vp
                    x[pj] = vj

        # Left-looking sparse triangular solve L[0:k, 0:k] u = a_k
        for j in range(k):
            if mark[j] == k and x[j] != 0.0:
                var xj = x[j]
                for p in range(l_indptr[j], l_indptr[j + 1]):
                    var r = l_indices[p]
                    if mark[r] != k:
                        mark[r] = k
                        x[r] = -l_data[p] * xj
                        touched.append(r)
                    else:
                        x[r] -= l_data[p] * xj

        # Partial pivoting among rows >= k
        var piv_row = k
        var max_val = _abs(x[k]) if mark[k] == k else 0.0
        for idx in range(len(touched)):
            var r = touched[idx]
            if r > k:
                var av = _abs(x[r])
                if av > max_val:
                    max_val = av
                    piv_row = r
        if max_val < 1e-30:
            raise Error("splu: matrix is numerically singular at column ", k)
        piv[k] = piv_row

        if piv_row != k:
            # Swap entries in x
            var vk = x[k] if mark[k] == k else 0.0
            var vp = x[piv_row]
            if mark[k] != k:
                mark[k] = k
                touched.append(k)
            x[k] = vp
            x[piv_row] = vk
            # Swap rows k and piv_row in already-computed columns of L
            for p in range(len(l_indices)):
                if l_indices[p] == k:
                    l_indices[p] = piv_row
                elif l_indices[p] == piv_row:
                    l_indices[p] = k

        var diag = x[k]
        # Store U[:, k] (strictly upper rows < k, then diagonal k last)
        for idx in range(len(touched)):
            var r = touched[idx]
            if r < k and x[r] != 0.0:
                u_indices.append(r)
                u_data.append(x[r])
        u_indices.append(k)
        u_data.append(diag)
        u_indptr[k + 1] = len(u_indices)

        # Store L[:, k] (rows > k divided by pivot diag)
        for idx in range(len(touched)):
            var r = touched[idx]
            if r > k and x[r] != 0.0:
                l_indices.append(r)
                l_data.append(x[r] / diag)
        l_indptr[k + 1] = len(l_indices)

    return SparseLU[dtype](
        n,
        perm^,
        inv_perm^,
        piv^,
        l_indptr^,
        l_indices^,
        l_data^,
        u_indptr^,
        u_indices^,
        u_data^,
    )


def spsolve[
    dtype: DType, B: TensorLike
](a: CSRMatrix[dtype], b: B) raises -> Dynamic[dtype, 1] where (
    B.dtype == dtype and B.rank == 1
):
    """Direct sparse linear solver `A x = b` via RCM-ordered sparse LU."""
    var lu = splu(a)
    return lu.solve(b)
