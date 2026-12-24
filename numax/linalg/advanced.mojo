"""Advanced dense linear algebra: full complex `eig`, generalized Schur `qz`,
discrete-time algebraic Riccati `solve_discrete_are`, symmetric banded
`eig_banded`, and Fréchet derivative `expm_frechet`.

All routines accept any `TensorLike` (`Static` or `Dynamic`) and follow SciPy
conventions (`scipy.linalg.eig`, `qz`, `solve_discrete_are`, `eig_banded`,
`expm_frechet`).
"""

from numax.core._repr import write_struct
from std.math import abs as _abs
from std.math import hypot as _hypot
from std.math import sqrt as _sqrt

from layout import row_major
from max.gpu.host import DeviceContext

from numax.core.complex_tensor import DynamicComplex
from numax.core.tensor import Dynamic, _dyn_shape
from numax.core.tensorlike import TensorLike
from numax.linalg.eigen import DynamicEigh, schur as _schur


# ===========================================================================
# Internal dense Float64 linear algebra helpers (for host Tier-2 routines)
# ===========================================================================


def _f64_matmul(
    a: List[Float64], b: List[Float64], m: Int, k: Int, n: Int
) -> List[Float64]:
    var c = List[Float64](length=m * n, fill=0.0)
    for i in range(m):
        var a_base = i * k
        var c_base = i * n
        for p in range(k):
            var aip = a[a_base + p]
            if aip != 0.0:
                var b_base = p * n
                for j in range(n):
                    c[c_base + j] += aip * b[b_base + j]
    return c^


def _f64_transpose(a: List[Float64], m: Int, n: Int) -> List[Float64]:
    var out = List[Float64](length=m * n, fill=0.0)
    for i in range(m):
        for j in range(n):
            out[j * m + i] = a[i * n + j]
    return out^


def _f64_solve(
    a_in: List[Float64], b_in: List[Float64], n: Int, nrhs: Int
) raises -> List[Float64]:
    """Dense Gaussian elimination with partial pivoting for `n x n` `A X = B`.
    """
    var a = a_in.copy()
    var b = b_in.copy()
    for k in range(n):
        var piv = k
        var max_v = _abs(a[k * n + k])
        for i in range(k + 1, n):
            var v = _abs(a[i * n + k])
            if v > max_v:
                max_v = v
                piv = i
        if max_v < 1e-30:
            raise Error("numax.linalg: singular matrix in linear solve")
        if piv != k:
            for j in range(k, n):
                var tmp = a[k * n + j]
                a[k * n + j] = a[piv * n + j]
                a[piv * n + j] = tmp
            for j in range(nrhs):
                var tmp = b[k * nrhs + j]
                b[k * nrhs + j] = b[piv * nrhs + j]
                b[piv * nrhs + j] = tmp
        var diag = a[k * n + k]
        for i in range(k + 1, n):
            var factor = a[i * n + k] / diag
            a[i * n + k] = 0.0
            for j in range(k + 1, n):
                a[i * n + j] -= factor * a[k * n + j]
            for j in range(nrhs):
                b[i * nrhs + j] -= factor * b[k * nrhs + j]
    var x = List[Float64](length=n * nrhs, fill=0.0)
    for step in range(n):
        var i = n - 1 - step
        var diag = a[i * n + i]
        for j in range(nrhs):
            var s = b[i * nrhs + j]
            for p in range(i + 1, n):
                s -= a[i * n + p] * x[p * nrhs + j]
            x[i * nrhs + j] = s / diag
    return x^


def _f64_expm_pade13(a_in: List[Float64], n: Int) raises -> List[Float64]:
    """Scaling-and-squaring [13/13] Padé approximant (Higham 2005) on `n x n`.
    """
    # Compute 1-norm of A
    var norm1 = 0.0
    for j in range(n):
        var col_sum = 0.0
        for i in range(n):
            col_sum += _abs(a_in[i * n + j])
        if col_sum > norm1:
            norm1 = col_sum

    var theta13 = 5.371920351148152
    var s = 0
    var scaled = a_in.copy()
    if norm1 > theta13:
        var ratio = norm1 / theta13
        var p2 = 1.0
        while p2 < ratio:
            p2 *= 2.0
            s += 1
        var inv_p2 = 1.0 / p2
        for i in range(n * n):
            scaled[i] *= inv_p2

    var a2 = _f64_matmul(scaled, scaled, n, n, n)
    var a4 = _f64_matmul(a2, a2, n, n, n)
    var a6 = _f64_matmul(a4, a2, n, n, n)

    var b0 = 64764752532480000.0
    var b1 = 32382376266240000.0
    var b2 = 7771770303897600.0
    var b3 = 1187353796428800.0
    var b4 = 129060195264000.0
    var b5 = 10559470521600.0
    var b6 = 670442572800.0
    var b7 = 33522128640.0
    var b8 = 1323241920.0
    var b9 = 40840800.0
    var b10 = 960960.0
    var b11 = 16380.0
    var b12 = 182.0
    var b13 = 1.0

    # U_hi = b13*A6 + b11*A4 + b9*A2
    var u_hi = List[Float64](length=n * n, fill=0.0)
    var v_hi = List[Float64](length=n * n, fill=0.0)
    for i in range(n * n):
        u_hi[i] = b13 * a6[i] + b11 * a4[i] + b9 * a2[i]
        v_hi[i] = b12 * a6[i] + b10 * a4[i] + b8 * a2[i]

    var u_part = _f64_matmul(a6, u_hi, n, n, n)
    var v = _f64_matmul(a6, v_hi, n, n, n)
    for i in range(n * n):
        u_part[i] += b7 * a6[i] + b5 * a4[i] + b3 * a2[i]
        v[i] += b6 * a6[i] + b4 * a4[i] + b2 * a2[i]
    for i in range(n):
        u_part[i * n + i] += b1
        v[i * n + i] += b0

    var u = _f64_matmul(scaled, u_part, n, n, n)
    # Solve (V - U) R = (V + U)
    var lhs = List[Float64](length=n * n, fill=0.0)
    var rhs = List[Float64](length=n * n, fill=0.0)
    for i in range(n * n):
        lhs[i] = v[i] - u[i]
        rhs[i] = v[i] + u[i]
    var r = _f64_solve(lhs, rhs, n, n)
    for _ in range(s):
        r = _f64_matmul(r, r, n, n, n)
    return r^


def _to_f64_list[T: TensorLike](a: T) raises -> List[Float64]:
    var raw = a.to_host()
    var out = List[Float64](capacity=len(raw))
    for i in range(len(raw)):
        out.append(Float64(raw[i]))
    return out^


def _from_f64_2d[
    dtype: DType
](
    vals: List[Float64], m: Int, n: Int, ctx: DeviceContext.Unknown
) raises -> Dynamic[dtype, 2]:
    var out = List[Scalar[dtype]](capacity=m * n)
    for i in range(m * n):
        out.append(Scalar[dtype](vals[i]))
    return Dynamic[dtype, 2](row_major(_dyn_shape[2](m, n)), out^, ctx)


def _from_f64_1d[
    dtype: DType
](vals: List[Float64], n: Int, ctx: DeviceContext.Unknown) raises -> Dynamic[
    dtype, 1
]:
    var out = List[Scalar[dtype]](capacity=n)
    for i in range(n):
        out.append(Scalar[dtype](vals[i]))
    return Dynamic[dtype, 1](row_major(_dyn_shape[1](n)), out^, ctx)


# ===========================================================================
# 1. Full non-symmetric `eig` (eigenvalues + right eigenvectors in ComplexTensor)
# ===========================================================================


struct EigenResult[dtype: DType](Movable, Writable):
    """Eigenvalues and right eigenvectors of a general real square matrix.

    `values` is a 1D `DynamicComplex[dtype, 1]` of length `n` and `vectors` is
    a 2D `DynamicComplex[dtype, 2]` of shape `(n, n)` whose column `j` is the
    unit-normalized right eigenvector for `values[j]`, satisfying
    `A @ vectors[:, j] = values[j] * vectors[:, j]`.
    """

    var values: DynamicComplex[Self.dtype, 1]
    var vectors: DynamicComplex[Self.dtype, 2]

    def __init__(
        out self,
        var values: DynamicComplex[Self.dtype, 1],
        var vectors: DynamicComplex[Self.dtype, 2],
    ):
        self.values = values^
        self.vectors = vectors^

    def unpack(
        deinit self,
    ) -> Tuple[DynamicComplex[Self.dtype, 1], DynamicComplex[Self.dtype, 2]]:
        return (self.values^, self.vectors^)

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


def _cdiv(
    ar: Float64, ai: Float64, br: Float64, bi: Float64
) -> Tuple[Float64, Float64]:
    """Numerically stable complex division `(ar + i*ai) / (br + i*bi)`."""
    if _abs(br) >= _abs(bi):
        if br == 0.0:
            return (0.0, 0.0)
        var r = bi / br
        var d = br + bi * r
        return ((ar + ai * r) / d, (ai - ar * r) / d)
    else:
        var r = br / bi
        var d = bi + br * r
        return ((ar * r + ai) / d, (ai * r - ar) / d)


def _solve_2x2_complex(
    a00r: Float64,
    a00i: Float64,
    a01r: Float64,
    a01i: Float64,
    a10r: Float64,
    a10i: Float64,
    a11r: Float64,
    a11i: Float64,
    b0r: Float64,
    b0i: Float64,
    b1r: Float64,
    b1i: Float64,
) -> Tuple[Float64, Float64, Float64, Float64]:
    """Solve a 2x2 complex linear system `(A_c) x = b` via Cramer's rule with scaling.
    """
    var dr = (a00r * a11r - a00i * a11i) - (a01r * a10r - a01i * a10i)
    var di = (a00r * a11i + a00i * a11r) - (a01r * a10i + a01i * a10r)
    if _hypot(dr, di) < 1e-30:
        dr = 1e-30
        di = 0.0
    var n0r = (b0r * a11r - b0i * a11i) - (a01r * b1r - a01i * b1i)
    var n0i = (b0r * a11i + b0i * a11r) - (a01r * b1i + a01i * b1r)
    var n1r = (a00r * b1r - a00i * b1i) - (b0r * a10r - b0i * a10i)
    var n1i = (a00r * b1i + a00i * b1r) - (b0r * a10i + b0i * a10r)
    var x0 = _cdiv(n0r, n0i, dr, di)
    var x1 = _cdiv(n1r, n1i, dr, di)
    return (x0[0], x0[1], x1[0], x1[1])


def eig[
    T: TensorLike
](a: T) raises -> EigenResult[T.dtype] where (
    T.dtype.is_floating_point() and T.rank == 2
):
    """**Tier 2.** Eigenvalues and right eigenvectors of a general real square
    matrix `a`, returning `ComplexTensor` values and vectors (`scipy.linalg.eig`).

    Computes the real Schur form `A = Z T Z^T`, extracts all real 1x1 and
    complex-conjugate 2x2 Schur blocks, solves for the right eigenvectors of
    `T` via `dtrevc`-style back-substitution, and back-transforms `V = Z @ Y`.
    """
    var n = a.dim_at(0)
    if a.dim_at(1) != n:
        raise Error("eig: input matrix must be square")
    var ctx = a.context()
    var cpu = DeviceContext.cpu()
    var a_f64 = _to_f64_list(a)
    var a_dyn = Dynamic[DType.float64, 2](
        row_major(_dyn_shape[2](n, n)), a_f64^, cpu
    )
    var sf = _schur(a_dyn)
    var t = sf.t.to_host()
    var z = sf.z.to_host()

    var w_re = List[Float64](length=n, fill=0.0)
    var w_im = List[Float64](length=n, fill=0.0)
    # Right eigenvectors of T in complex (re, im) column-major storage [i * n + j]
    var y_re = List[Float64](length=n * n, fill=0.0)
    var y_im = List[Float64](length=n * n, fill=0.0)

    # Identify 1x1 and 2x2 blocks along T's diagonal
    var is_2x2 = List[Bool](length=n, fill=False)
    var k = 0
    while k < n:
        if k + 1 < n and _abs(t[(k + 1) * n + k]) > 1e-13 * (
            _abs(t[k * n + k]) + _abs(t[(k + 1) * n + (k + 1)]) + 1e-30
        ):
            is_2x2[k] = True
            var a11 = t[k * n + k]
            var a12 = t[k * n + (k + 1)]
            var a21 = t[(k + 1) * n + k]
            var a22 = t[(k + 1) * n + (k + 1)]
            var tr = 0.5 * (a11 + a22)
            var d = 0.5 * (a11 - a22)
            var disc = d * d + a12 * a21
            if disc < 0.0:
                var im = _sqrt(-disc)
                w_re[k] = tr
                w_im[k] = im
                w_re[k + 1] = tr
                w_im[k + 1] = -im
            else:
                var sd = _sqrt(disc)
                w_re[k] = tr + sd
                w_im[k] = 0.0
                w_re[k + 1] = tr - sd
                w_im[k + 1] = 0.0
            k += 2
        else:
            w_re[k] = t[k * n + k]
            w_im[k] = 0.0
            k += 1

    # Back-substitute right eigenvectors of quasi-upper-triangular T
    var col = 0
    while col < n:
        if is_2x2[col] and w_im[col] != 0.0:
            # Complex conjugate pair at rows (col, col+1)
            var lr = w_re[col]
            var li = w_im[col]
            var a11 = t[col * n + col]
            var a12 = t[col * n + (col + 1)]
            var a21 = t[(col + 1) * n + col]
            var a22 = t[(col + 1) * n + (col + 1)]
            # Solve (T_{col:col+2} - lambda I) [v0, v1]^T = 0
            if _abs(a12) >= _abs(a21):
                y_re[col * n + col] = a12
                y_im[col * n + col] = 0.0
                y_re[(col + 1) * n + col] = lr - a11
                y_im[(col + 1) * n + col] = li
            else:
                y_re[col * n + col] = lr - a22
                y_im[col * n + col] = li
                y_re[(col + 1) * n + col] = a21
                y_im[(col + 1) * n + col] = 0.0

            # Walk upward over blocks above `col`
            var r = col - 1
            while r >= 0:
                if r > 0 and is_2x2[r - 1]:
                    var r0 = r - 1
                    var r1 = r
                    var b0r = 0.0
                    var b0i = 0.0
                    var b1r = 0.0
                    var b1i = 0.0
                    for p in range(r1 + 1, col + 2):
                        b0r -= t[r0 * n + p] * y_re[p * n + col]
                        b0i -= t[r0 * n + p] * y_im[p * n + col]
                        b1r -= t[r1 * n + p] * y_re[p * n + col]
                        b1i -= t[r1 * n + p] * y_im[p * n + col]
                    var sol = _solve_2x2_complex(
                        t[r0 * n + r0] - lr,
                        -li,
                        t[r0 * n + r1],
                        0.0,
                        t[r1 * n + r0],
                        0.0,
                        t[r1 * n + r1] - lr,
                        -li,
                        b0r,
                        b0i,
                        b1r,
                        b1i,
                    )
                    y_re[r0 * n + col] = sol[0]
                    y_im[r0 * n + col] = sol[1]
                    y_re[r1 * n + col] = sol[2]
                    y_im[r1 * n + col] = sol[3]
                    r -= 2
                else:
                    var br = 0.0
                    var bi = 0.0
                    for p in range(r + 1, col + 2):
                        br -= t[r * n + p] * y_re[p * n + col]
                        bi -= t[r * n + p] * y_im[p * n + col]
                    var sol = _cdiv(br, bi, t[r * n + r] - lr, -li)
                    y_re[r * n + col] = sol[0]
                    y_im[r * n + col] = sol[1]
                    r -= 1

            # Conjugate partner in column col + 1
            for i in range(n):
                y_re[i * n + (col + 1)] = y_re[i * n + col]
                y_im[i * n + (col + 1)] = -y_im[i * n + col]
            col += 2
        else:
            # Real eigenvalue at `col`
            var lam = w_re[col]
            y_re[col * n + col] = 1.0
            var r = col - 1
            while r >= 0:
                if r > 0 and is_2x2[r - 1]:
                    var r0 = r - 1
                    var r1 = r
                    var b0 = 0.0
                    var b1 = 0.0
                    for p in range(r1 + 1, col + 1):
                        b0 -= t[r0 * n + p] * y_re[p * n + col]
                        b1 -= t[r1 * n + p] * y_re[p * n + col]
                    var sol = _solve_2x2_complex(
                        t[r0 * n + r0] - lam,
                        0.0,
                        t[r0 * n + r1],
                        0.0,
                        t[r1 * n + r0],
                        0.0,
                        t[r1 * n + r1] - lam,
                        0.0,
                        b0,
                        0.0,
                        b1,
                        0.0,
                    )
                    y_re[r0 * n + col] = sol[0]
                    y_re[r1 * n + col] = sol[2]
                    r -= 2
                else:
                    var br = 0.0
                    for p in range(r + 1, col + 1):
                        br -= t[r * n + p] * y_re[p * n + col]
                    var d = t[r * n + r] - lam
                    y_re[r * n + col] = br / d if _abs(d) > 1e-30 else 0.0
                    r -= 1
            col += 1

    # Back-transform V = Z @ Y and unit-normalize columns
    var v_re = _f64_matmul(z, y_re, n, n, n)
    var v_im = _f64_matmul(z, y_im, n, n, n)
    for j in range(n):
        var nsq = 0.0
        for i in range(n):
            var vr = v_re[i * n + j]
            var vi = v_im[i * n + j]
            nsq += vr * vr + vi * vi
        if nsq > 0.0:
            var inv_n = 1.0 / _sqrt(nsq)
            for i in range(n):
                v_re[i * n + j] *= inv_n
                v_im[i * n + j] *= inv_n

    var vals = DynamicComplex[T.dtype, 1](
        _from_f64_1d[T.dtype](w_re, n, ctx),
        _from_f64_1d[T.dtype](w_im, n, ctx),
    )
    var vecs = DynamicComplex[T.dtype, 2](
        _from_f64_2d[T.dtype](v_re, n, n, ctx),
        _from_f64_2d[T.dtype](v_im, n, n, ctx),
    )
    return EigenResult[T.dtype](vals^, vecs^)


# ===========================================================================
# 2. Generalized Real Schur Decomposition (`qz`)
# ===========================================================================


struct QZResult[dtype: DType](Movable, Writable):
    """Generalized real Schur decomposition `(AA, BB, Q, Z)` of pencil `(A, B)`.

    Satisfies `A = Q @ AA @ Z^T` and `B = Q @ BB @ Z^T` with orthogonal `Q`,
    `Z`, upper-triangular `BB`, and quasi-upper-triangular `AA`.
    """

    var aa: Dynamic[Self.dtype, 2]
    var bb: Dynamic[Self.dtype, 2]
    var q: Dynamic[Self.dtype, 2]
    var z: Dynamic[Self.dtype, 2]

    def __init__(
        out self,
        var aa: Dynamic[Self.dtype, 2],
        var bb: Dynamic[Self.dtype, 2],
        var q: Dynamic[Self.dtype, 2],
        var z: Dynamic[Self.dtype, 2],
    ):
        self.aa = aa^
        self.bb = bb^
        self.q = q^
        self.z = z^

    def unpack(
        deinit self,
    ) -> Tuple[
        Dynamic[Self.dtype, 2],
        Dynamic[Self.dtype, 2],
        Dynamic[Self.dtype, 2],
        Dynamic[Self.dtype, 2],
    ]:
        return (self.aa^, self.bb^, self.q^, self.z^)

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


def _givens(a: Float64, b: Float64) -> Tuple[Float64, Float64]:
    """Compute `(c, s)` such that `[[c, s], [-s, c]] @ [a, b]^T = [r, 0]^T`."""
    if b == 0.0:
        return (1.0, 0.0)
    var r = _hypot(a, b)
    return (a / r, b / r)


def _rot_rows(
    mut m: List[Float64],
    n: Int,
    r1: Int,
    r2: Int,
    c: Float64,
    s: Float64,
    col_start: Int,
):
    for j in range(col_start, n):
        var t1 = m[r1 * n + j]
        var t2 = m[r2 * n + j]
        m[r1 * n + j] = c * t1 + s * t2
        m[r2 * n + j] = -s * t1 + c * t2


def _rot_cols(
    mut m: List[Float64],
    n: Int,
    c1: Int,
    c2: Int,
    c: Float64,
    s: Float64,
    row_end: Int,
):
    for i in range(row_end):
        var t1 = m[i * n + c1]
        var t2 = m[i * n + c2]
        m[i * n + c1] = c * t1 + s * t2
        m[i * n + c2] = -s * t1 + c * t2


def qz[
    A: TensorLike, B: TensorLike
](a: A, b: B) raises -> QZResult[A.dtype] where (
    A.dtype.is_floating_point()
    and A.rank == 2
    and B.dtype == A.dtype
    and B.rank == 2
):
    """**Tier 2.** Generalized real Schur (QZ) decomposition of `(A, B)`.

    Computes orthogonal `Q`, `Z`, upper-triangular `BB`, and quasi-upper-triangular
    `AA` such that `A = Q @ AA @ Z^T` and `B = Q @ BB @ Z^T` (`scipy.linalg.qz`).
    """
    var n = a.dim_at(0)
    if a.dim_at(1) != n or b.dim_at(0) != n or b.dim_at(1) != n:
        raise Error("qz: A and B must be square matrices of the same order")
    var ctx = a.context()
    var aa = _to_f64_list(a)
    var bb = _to_f64_list(b)
    var q = List[Float64](length=n * n, fill=0.0)
    var z = List[Float64](length=n * n, fill=0.0)
    for i in range(n):
        q[i * n + i] = 1.0
        z[i * n + i] = 1.0

    # Step 1: Reduce B to upper triangular via Givens QR from the left
    for j in range(n):
        for i in range(n - 1, j, -1):
            if bb[i * n + j] != 0.0:
                var g = _givens(bb[(i - 1) * n + j], bb[i * n + j])
                _rot_rows(bb, n, i - 1, i, g[0], g[1], j)
                bb[i * n + j] = 0.0
                _rot_rows(aa, n, i - 1, i, g[0], g[1], 0)
                _rot_cols(q, n, i - 1, i, g[0], g[1], n)

    # Step 2: Reduce (AA, BB) to Hessenberg-triangular form
    for j in range(n - 2):
        for i in range(n - 1, j + 1, -1):
            # Zero AA[i, j] using row rotation (i-1, i)
            if aa[i * n + j] != 0.0:
                var g1 = _givens(aa[(i - 1) * n + j], aa[i * n + j])
                _rot_rows(aa, n, i - 1, i, g1[0], g1[1], j)
                aa[i * n + j] = 0.0
                _rot_rows(bb, n, i - 1, i, g1[0], g1[1], i - 1)
                _rot_cols(q, n, i - 1, i, g1[0], g1[1], n)
            # Zero bulge BB[i, i-1] using column rotation (i-1, i)
            if bb[i * n + (i - 1)] != 0.0:
                var g2 = _givens(bb[i * n + i], -bb[i * n + (i - 1)])
                # Apply right rotation so new BB[i, i-1] = 0
                _rot_cols(bb, n, i - 1, i, g2[0], g2[1], i + 1)
                bb[i * n + (i - 1)] = 0.0
                _rot_cols(aa, n, i - 1, i, g2[0], g2[1], n)
                _rot_cols(z, n, i - 1, i, g2[0], g2[1], n)

    # Step 3: Implicit QZ iteration with Wilkinson shift
    var eps = 1e-14
    var hi = n - 1
    var max_iters = 60 * max(n, 1)
    var it = 0
    while hi > 0 and it < max_iters:
        it += 1
        # Deflate negligible subdiagonals of AA
        var lo = hi
        while lo > 0:
            var scale = _abs(aa[(lo - 1) * n + (lo - 1)]) + _abs(
                aa[lo * n + lo]
            )
            if scale == 0.0:
                scale = 1.0
            if _abs(aa[lo * n + (lo - 1)]) <= eps * scale:
                aa[lo * n + (lo - 1)] = 0.0
                break
            lo -= 1

        if lo == hi:
            hi -= 1
            continue

        # Check if 2x2 block at (hi-1, hi) has complex conjugate eigenvalues
        if lo == hi - 1:
            var b11 = bb[lo * n + lo]
            var b12 = bb[lo * n + hi]
            var b22 = bb[hi * n + hi]
            var a11 = aa[lo * n + lo]
            var a12 = aa[lo * n + hi]
            var a21 = aa[hi * n + lo]
            var a22 = aa[hi * n + hi]
            if _abs(b11) > 1e-15 and _abs(b22) > 1e-15:
                # M = A * B^{-1}
                var m11 = a11 / b11
                var m12 = (a12 - m11 * b12) / b22
                var m21 = a21 / b11
                var m22 = (a22 - m21 * b12) / b22
                var d = 0.5 * (m11 - m22)
                if d * d + m12 * m21 < 0.0:
                    # Complex 2x2 block — already in real generalized Schur form!
                    hi -= 2
                    continue

        # Compute single real Wilkinson shift mu from trailing 2x2 of A B^{-1}
        var b_hi = bb[hi * n + hi]
        var b_p = bb[(hi - 1) * n + (hi - 1)]
        var mu: Float64
        if _abs(b_hi) > 1e-15 and _abs(b_p) > 1e-15:
            var m11 = aa[(hi - 1) * n + (hi - 1)] / b_p
            var m12 = (
                aa[(hi - 1) * n + hi] - m11 * bb[(hi - 1) * n + hi]
            ) / b_hi
            var m21 = aa[hi * n + (hi - 1)] / b_p
            var m22 = (aa[hi * n + hi] - m21 * bb[(hi - 1) * n + hi]) / b_hi
            var tr = 0.5 * (m11 + m22)
            var d = 0.5 * (m11 - m22)
            var disc = d * d + m12 * m21
            if disc >= 0.0:
                var sd = _sqrt(disc)
                var l1 = tr + sd
                var l2 = tr - sd
                mu = l1 if _abs(l1 - m22) < _abs(l2 - m22) else l2
            else:
                mu = tr + 0.1 * Float64((it % 5) - 2)
        else:
            mu = 0.0

        # Implicit single-shift QZ bulge chase from lo to hi
        var x = aa[lo * n + lo] - mu * bb[lo * n + lo]
        var y = aa[(lo + 1) * n + lo]
        var g0 = _givens(x, y)
        _rot_rows(aa, n, lo, lo + 1, g0[0], g0[1], lo)
        _rot_rows(bb, n, lo, lo + 1, g0[0], g0[1], lo)
        _rot_cols(q, n, lo, lo + 1, g0[0], g0[1], n)

        for k in range(lo, hi):
            # Restore BB upper triangularity at (k+1, k) from right
            if bb[(k + 1) * n + k] != 0.0:
                var gr = _givens(
                    bb[(k + 1) * n + (k + 1)], -bb[(k + 1) * n + k]
                )
                _rot_cols(bb, n, k, k + 1, gr[0], gr[1], min(k + 3, n))
                bb[(k + 1) * n + k] = 0.0
                _rot_cols(aa, n, k, k + 1, gr[0], gr[1], min(k + 3, n))
                _rot_cols(z, n, k, k + 1, gr[0], gr[1], n)
            # Restore AA Hessenberg form at (k+2, k) from left
            if k + 2 <= hi and aa[(k + 2) * n + k] != 0.0:
                var gl = _givens(aa[(k + 1) * n + k], aa[(k + 2) * n + k])
                _rot_rows(aa, n, k + 1, k + 2, gl[0], gl[1], k)
                aa[(k + 2) * n + k] = 0.0
                _rot_rows(bb, n, k + 1, k + 2, gl[0], gl[1], k + 1)
                _rot_cols(q, n, k + 1, k + 2, gl[0], gl[1], n)

    return QZResult[A.dtype](
        _from_f64_2d[A.dtype](aa, n, n, ctx),
        _from_f64_2d[A.dtype](bb, n, n, ctx),
        _from_f64_2d[A.dtype](q, n, n, ctx),
        _from_f64_2d[A.dtype](z, n, n, ctx),
    )


# ===========================================================================
# 3. Discrete-Time Algebraic Riccati Equation (`solve_discrete_are`)
# ===========================================================================


def solve_discrete_are[
    A: TensorLike, B: TensorLike, Q: TensorLike, R: TensorLike
](a: A, b: B, q: Q, r: R) raises -> Dynamic[A.dtype, 2] where (
    A.dtype.is_floating_point()
    and A.rank == 2
    and B.dtype == A.dtype
    and B.rank == 2
    and Q.dtype == A.dtype
    and Q.rank == 2
    and R.dtype == A.dtype
    and R.rank == 2
):
    """**Tier 2.** Solve the discrete-time algebraic Riccati equation (`scipy.linalg.solve_discrete_are`).

        A^T X A - X - A^T X B (R + B^T X B)^{-1} B^T X A + Q = 0

    Uses the quadratically convergent Structure-Preserving Doubling Algorithm
    (SDA), returning the unique stabilizing symmetric positive-semidefinite
    solution `X` (`n x n`).
    """
    var n = a.dim_at(0)
    var m = b.dim_at(1)
    if (
        a.dim_at(1) != n
        or b.dim_at(0) != n
        or q.dim_at(0) != n
        or q.dim_at(1) != n
        or r.dim_at(0) != m
        or r.dim_at(1) != m
    ):
        raise Error("solve_discrete_are: incompatible matrix dimensions")

    var ctx = a.context()
    var ak = _to_f64_list(a)
    var bf = _to_f64_list(b)
    var hk = _to_f64_list(q)
    var rf = _to_f64_list(r)

    # G_0 = B R^{-1} B^T
    var bt = _f64_transpose(bf, n, m)
    var rinv_bt = _f64_solve(rf, bt, m, n)
    var gk = _f64_matmul(bf, rinv_bt, n, m, n)

    var eye_n = List[Float64](length=n * n, fill=0.0)
    for i in range(n):
        eye_n[i * n + i] = 1.0

    for _ in range(60):
        # W = I + G_k H_k
        var gh = _f64_matmul(gk, hk, n, n, n)
        var w = List[Float64](length=n * n, fill=0.0)
        for i in range(n * n):
            w[i] = eye_n[i] + gh[i]

        # W^{-1} A_k and W^{-1} G_k
        var winv_a = _f64_solve(w, ak, n, n)
        var winv_g = _f64_solve(w, gk, n, n)
        var at = _f64_transpose(ak, n, n)

        # A_{k+1} = A_k (W^{-1} A_k)
        var a_next = _f64_matmul(ak, winv_a, n, n, n)
        # G_{k+1} = G_k + A_k (W^{-1} G_k) A_k^T
        var ag = _f64_matmul(ak, winv_g, n, n, n)
        var agat = _f64_matmul(ag, at, n, n, n)
        var g_next = List[Float64](length=n * n, fill=0.0)
        for i in range(n * n):
            g_next[i] = gk[i] + agat[i]

        # H_{k+1} = H_k + A_k^T H_k (W^{-1} A_k)
        var hwa = _f64_matmul(hk, winv_a, n, n, n)
        var athwa = _f64_matmul(at, hwa, n, n, n)
        var h_next = List[Float64](length=n * n, fill=0.0)
        var diff_norm = 0.0
        var h_norm = 0.0
        for i in range(n * n):
            h_next[i] = hk[i] + athwa[i]
            var d = _abs(h_next[i] - hk[i])
            if d > diff_norm:
                diff_norm = d
            if _abs(h_next[i]) > h_norm:
                h_norm = _abs(h_next[i])

        # Symmetrize H_{k+1} and G_{k+1}
        for i in range(n):
            for j in range(i + 1, n):
                var hm = 0.5 * (h_next[i * n + j] + h_next[j * n + i])
                h_next[i * n + j] = hm
                h_next[j * n + i] = hm
                var gm = 0.5 * (g_next[i * n + j] + g_next[j * n + i])
                g_next[i * n + j] = gm
                g_next[j * n + i] = gm

        ak = a_next^
        gk = g_next^
        hk = h_next^
        if diff_norm <= 1e-13 * max(h_norm, 1.0):
            break

    return _from_f64_2d[A.dtype](hk, n, n, ctx)


# ===========================================================================
# 4. Banded Symmetric Eigensolver (`eig_banded`)
# ===========================================================================


def eig_banded[
    T: TensorLike
](a_band: T, lower: Bool = False) raises -> DynamicEigh[T.dtype] where (
    T.dtype.is_floating_point() and T.rank == 2
):
    """**Tier 2.** Eigenvalues and eigenvectors of a real symmetric banded matrix
    (`scipy.linalg.eig_banded`).

    `a_band` has shape `(kd + 1, n)`:
    - `lower=False` (upper storage): `a_band[kd + i - j, j] = A[i, j]` for `i <= j`.
    - `lower=True` (lower storage): `a_band[i - j, j] = A[i, j]` for `i >= j`.

    Reduces the banded matrix to symmetric tridiagonal form via Rutishauser-
    Schwarz Givens bulge chasing, then computes eigenvalues and eigenvectors
    via symmetric QR iteration.
    """
    var rows = a_band.dim_at(0)
    var n = a_band.dim_at(1)
    var kd = rows - 1
    var ctx = a_band.context()
    var ab = _to_f64_list(a_band)

    # Unpack banded representation into symmetric matrix and run Rutishauser
    # bulge-chasing Givens tridiagonalization (preserving band structure) + QR.
    var mat = List[Float64](length=n * n, fill=0.0)
    if not lower:
        for j in range(n):
            var i_min = max(0, j - kd)
            for i in range(i_min, j + 1):
                var v = ab[(kd + i - j) * n + j]
                mat[i * n + j] = v
                mat[j * n + i] = v
    else:
        for j in range(n):
            var i_max = min(n - 1, j + kd)
            for i in range(j, i_max + 1):
                var v = ab[(i - j) * n + j]
                mat[i * n + j] = v
                mat[j * n + i] = v

    var q = List[Float64](length=n * n, fill=0.0)
    for i in range(n):
        q[i * n + i] = 1.0

    # Rutishauser-Schwarz bulge chasing: sweep out diagonals d = kd down to 2
    if kd >= 2:
        for col in range(n - 2):
            for row in range(min(n - 1, col + kd), col + 1, -1):
                var target = mat[row * n + col]
                if _abs(target) > 1e-30:
                    # Chase bulge starting at (row, col)
                    var r = row
                    var c_idx = col
                    while r < n:
                        var g = _givens(
                            mat[(r - 1) * n + c_idx], mat[r * n + c_idx]
                        )
                        _rot_rows(mat, n, r - 1, r, g[0], g[1], 0)
                        _rot_cols(mat, n, r - 1, r, g[0], g[1], n)
                        mat[r * n + c_idx] = 0.0
                        mat[c_idx * n + r] = 0.0
                        _rot_cols(q, n, r - 1, r, g[0], g[1], n)
                        c_idx = r - 1
                        r = r + kd
                        if r >= n:
                            break

    # Extract tridiagonal (diag d, offdiag e) and solve via implicit QL + shifts
    var d = List[Float64](length=n, fill=0.0)
    var e = List[Float64](length=n, fill=0.0)
    for i in range(n):
        d[i] = mat[i * n + i]
        if i + 1 < n:
            e[i] = mat[(i + 1) * n + i]

    # Implicit QL algorithm with Wilkinson shift on symmetric tridiagonal (d, e)
    for l in range(n):
        var iter_count = 0
        while True:
            var m = l
            while m < n - 1:
                var dd = _abs(d[m]) + _abs(d[m + 1])
                if _abs(e[m]) <= 1e-15 * dd:
                    break
                m += 1
            if m == l:
                break
            iter_count += 1
            if iter_count > 60:
                break
            var g = (d[l + 1] - d[l]) / (2.0 * e[l])
            var r_val = _hypot(g, 1.0)
            g = d[m] - d[l] + e[l] / (g + (r_val if g >= 0.0 else -r_val))
            var s = 1.0
            var c = 1.0
            var p = 0.0
            for i in range(m - 1, l - 1, -1):
                var f = s * e[i]
                var b_v = c * e[i]
                r_val = _hypot(f, g)
                e[i + 1] = r_val
                if r_val == 0.0:
                    d[i + 1] -= p
                    e[m] = 0.0
                    break
                s = f / r_val
                c = g / r_val
                g = d[i + 1] - p
                r_val = (d[i] - g) * s + 2.0 * c * b_v
                p = s * r_val
                d[i + 1] = g + p
                g = c * r_val - b_v
                # Accumulate eigenvectors into Q
                for k in range(n):
                    var q1 = q[k * n + (i + 1)]
                    var q0 = q[k * n + i]
                    q[k * n + (i + 1)] = s * q0 + c * q1
                    q[k * n + i] = c * q0 - s * q1
            if r_val != 0.0:
                d[l] -= p
                e[l] = g
                e[m] = 0.0

    # Sort eigenvalues ascending (matching scipy.linalg.eig_banded)
    for i in range(n):
        var min_idx = i
        for j in range(i + 1, n):
            if d[j] < d[min_idx]:
                min_idx = j
        if min_idx != i:
            var td = d[i]
            d[i] = d[min_idx]
            d[min_idx] = td
            for k in range(n):
                var tq = q[k * n + i]
                q[k * n + i] = q[k * n + min_idx]
                q[k * n + min_idx] = tq

    return DynamicEigh[T.dtype](
        _from_f64_1d[T.dtype](d, n, ctx),
        _from_f64_2d[T.dtype](q, n, n, ctx),
    )


# ===========================================================================
# 5. Fréchet Derivative of Matrix Exponential (`expm_frechet`)
# ===========================================================================


def expm_frechet[
    A: TensorLike, E: TensorLike
](a: A, e: E) raises -> Tuple[Dynamic[A.dtype, 2], Dynamic[A.dtype, 2]] where (
    A.dtype.is_floating_point()
    and A.rank == 2
    and E.dtype == A.dtype
    and E.rank == 2
):
    """**Tier 2.** Matrix exponential `expm(A)` and its Fréchet derivative
    `L_exp(A, E)` in direction `E` (`scipy.linalg.expm_frechet`).

    Evaluates the exact `2n x 2n` block upper-triangular identity
    `expm([[A, E], [0, A]]) = [[expm(A), L_exp(A, E)], [0, expm(A)]]` via
    [13/13] Padé scaling-and-squaring.
    """
    var n = a.dim_at(0)
    if a.dim_at(1) != n or e.dim_at(0) != n or e.dim_at(1) != n:
        raise Error("expm_frechet: A and E must be square of equal order")
    var ctx = a.context()
    var af = _to_f64_list(a)
    var ef = _to_f64_list(e)
    var n2 = 2 * n
    var block = List[Float64](length=n2 * n2, fill=0.0)
    for i in range(n):
        for j in range(n):
            block[i * n2 + j] = af[i * n + j]
            block[i * n2 + (n + j)] = ef[i * n + j]
            block[(n + i) * n2 + (n + j)] = af[i * n + j]

    var exp_block = _f64_expm_pade13(block, n2)
    var exp_a = List[Float64](length=n * n, fill=0.0)
    var frechet = List[Float64](length=n * n, fill=0.0)
    for i in range(n):
        for j in range(n):
            exp_a[i * n + j] = exp_block[i * n2 + j]
            frechet[i * n + j] = exp_block[i * n2 + (n + j)]

    return (
        _from_f64_2d[A.dtype](exp_a, n, n, ctx),
        _from_f64_2d[A.dtype](frechet, n, n, ctx),
    )
