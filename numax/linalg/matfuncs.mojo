"""Functions *of* a matrix: `scipy.linalg`'s `_matfuncs`.

Not elementwise. `expm(A)` is the matrix whose power series is
`I + A + A^2/2 + ...`, which is a different object from `exp` applied entry
by entry -- that one is `numax.core.elementwise.exp` and agrees with this
only when `A` is diagonal.

## What is here

`expm` at both tiers, by scaling and squaring with a degree-13 Pade
approximant. This is the algorithm every serious implementation uses, and
it is a good fit for numax: the whole of it is matrix products plus one
solve, so at the `Tensor` tier the cubic term goes straight to
`linalg.matmul` and this is an **extend** in MAX's own idiom.

The two tiers differ in one decision and it is the interesting one. The
`Tensor` overload chooses its squaring count from `norm(A)`, which is a
branch on data and makes it **tier 2**. The `Array` overload takes the
count as a compile-time parameter instead, so its work is fixed and it is
**tier 1** -- it differentiates at `Dual` and runs inside a GPU kernel body.
That is a property SciPy has no way to offer, and it costs the caller a
parameter they have to choose.

## What is here beyond `expm`, and how

Everything else is built on the real Schur form `numax.linalg.schur`
returns, `A = Z T Z^T` with `T` quasi-triangular -- upper triangular
except for `2 x 2` diagonal blocks, each holding one complex conjugate
pair -- and every function below is "apply the scalar function to `T`,
then `Z f(T) Z^T`": two `matmul`s on the device around a host recurrence
over `T`, which is `O(n^3)` scalar work at a small constant and the same
kind of ceiling `schur` itself names.

- `funm(a, f)` is the block Parlett recurrence: `f` on each diagonal block
  -- a `1 x 1` block directly, a `2 x 2` block `B = mu I + nu J` with `J^2 =
  -I` as `Re f(mu + i nu) I + Im f(mu + i nu) J`, evaluating `f` over
  `Complex[Float64]` so the same `FloatLike` function serves both -- and then
  `T_ii F_ij - F_ij T_jj = F_ii T_ij - T_ij F_jj + sum_k (F_ik T_kj - T_ik
  F_kj)` for the blocks above the diagonal, each a Sylvester equation of
  order at most four. That recurrence divides by eigenvalue differences,
  so two Schur blocks with the *same* eigenvalue and a nonzero coupling
  between them (a Jordan block) leave it singular, and `funm` raises
  rather than return the `inf`s SciPy's does; a repeated eigenvalue with
  zero coupling (a diagonal matrix, `2 I`) is fine. The upgrade is the
  Schur-Parlett algorithm with eigenvalue clustering and Taylor blocks
  (Davies and Higham), which is what SciPy does not do either.
- `sqrtm` is not `funm(sqrt)`: it is the Bjorck-Hammarling block
  recurrence `U_ii U_ij + U_ij U_jj = T_ij - sum_k U_ik U_kj` with `U_ii =
  sqrt(T_ii)`, whose denominators are sums of principal square roots and
  never vanish, so it handles repeated and defective eigenvalues where the
  Parlett recurrence cannot -- `sqrtm([[4, 1], [0, 4]])` is `[[2, 1/4],
  [0, 2]]`. Higham's algorithm, and SciPy's.
- `logm` is inverse scaling and squaring on `T`: square roots by that
  same recurrence until `||T^{1/2^k} - I||_1 <= 1/4`, the degree-8 Pade
  approximant of `log(I + X)` in its partial-fraction form (eight solves
  against `I + x_j X` at the Gauss-Legendre nodes), and `2^k` times the
  result. Higham's inverse scaling and squaring without the sharper
  degree selection; the ceiling is the `1/4` threshold, which costs one
  or two more square roots than the optimal choice would.
- `cosm` and `sinm` are `funm` at `cos` and `sin`;
  `fractional_matrix_power(a, t)` is `expm(t logm(a))`.

The real forms are what these return, so a matrix with an eigenvalue on
the closed negative real axis -- where `sqrt` and `log` are complex --
comes back with NaN in it from the scalar `sqrt`/`ln` at `SIMD`, where
SciPy switches to a complex result. `expm_frechet` and `expm_cond` are
still not here.

`sqrtm` for a **symmetric positive definite** matrix needs no Schur form
at all, since `eigh` already diagonalizes one, and it lives in
`numax.linalg.matfuncs` beside its tier.
"""

from std.collections import Array
from std.math import ceil as _ceil, log2 as _log2, sqrt as _sqrt

from layout import row_major
from max.gpu.host import DeviceContext

from ..core.tensorlike import TensorLike, dim
from ..core.tensor import (
    _canonical,
    _dyn_shape,
    Dynamic,
    Static,
    copy,
    eye,
    transpose,
)
from .advanced import _f64_expm_pade13
from ..core.complex import Complex
from ..core.numeric import FloatLike
from ..core.ops import add, multiply, subtract

from .blas import _precise_product
from .eigen import schur
from .lu import lu_factor
from .misc import _matrix_norm
from ._array.matfuncs import expm as _array_expm
from ._array.matfuncs import sqrtm as _array_sqrtm


comptime _B0 = 64764752532480000.0
comptime _B1 = 32382376266240000.0
comptime _B2 = 7771770303897600.0
comptime _B3 = 1187353796428800.0
comptime _B4 = 129060195264000.0
comptime _B5 = 10559470521600.0
comptime _B6 = 670442572800.0
comptime _B7 = 33522128640.0
comptime _B8 = 1323241920.0
comptime _B9 = 40840800.0
comptime _B10 = 960960.0
comptime _B11 = 16380.0
comptime _B12 = 182.0
comptime _B13 = 1.0
"""The degree-13 Pade coefficients, Higham's.

Named one by one rather than held in a `comptime Array`, because indexing
one of those from runtime code fails with "cannot materialize comptime
value ... it is not `ImplicitlyCopyable`" -- the same limitation
`findings.mdc` records for a runtime loop over a comptime table. Fourteen
names is the cheaper workaround here, since every coefficient is used
exactly once at a known position.

Only their *ratios* matter: the approximant is `(V - U)^-1 (V + U)` and
scaling `U` and `V` by the same constant leaves that unchanged, which is
why coefficients past `2^53` are not a problem despite not being exactly
representable."""


comptime _THETA13 = 5.371920351148152
"""The largest `||A||_1` for which the degree-13 Pade approximant has a
backward error below `float64`'s unit roundoff. Higham (2005). Scaling `A`
until its norm is under this is what "scaling and squaring" means, and it
is why the result is accurate to working precision rather than to the
approximant's own truncation error."""


def expm[
    T: TensorLike,
    gpu: Bool = False,
    block: Int = 16 if gpu else 32,
](a: T) raises -> Static[T.dtype, dim[T, 0], dim[T, 0]] where (
    (T.dtype.is_floating_point() and dim[T, 0] >= 1)
    and T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
    and dim[T, 1] == dim[T, 0]
):
    """The matrix exponential of `a`. `scipy.linalg.expm`.

    **Tier 2**: the squaring count comes from `norm(a)`, which is a branch
    on data. `numax.linalg.expm` is the tier-1 sibling that takes the
    count as a parameter instead and therefore differentiates.

    Scaling and squaring with a degree-13 Pade approximant, which is
    Higham's algorithm and what SciPy runs:

    1. Pick `s` so that `||a / 2^s||_1 <= 5.372`, the threshold at which the
       approximant's backward error drops below unit roundoff.
    2. Evaluate the approximant on the scaled matrix. Six matrix products
       and one solve, arranged so the even and odd halves share the powers
       `A^2`, `A^4` and `A^6` -- that arrangement is the reason degree 13 is
       affordable at all.
    3. Square the result `s` times, undoing the scaling.

    **The accuracy claim, and its limit.** The backward error is below
    `2^-53` -- that is what `_THETA13` is chosen for -- so the computed
    result is the exact exponential of a matrix within rounding of `a`. That
    is a *backward* statement, and it is the honest one: for a matrix whose
    exponential is ill-conditioned, a tiny backward error still permits a
    large forward one, and no algorithm avoids that. The condition number is
    what `scipy.linalg.expm_cond` reports, which numax does not have.

    Every product goes to `linalg.matmul` and the solve to `lu_factor`, so
    the cubic work is MAX's and the matrix stays on its device throughout.

    `expm(a) @ expm(-a)` is the identity to rounding, which the tests check;
    `expm(a + b) == expm(a) @ expm(b)` is **not** generally true and holds
    only when `a` and `b` commute.

    Parameters:
        T: The `TensorLike` type of `a`, a square floating-point matrix.
        gpu: Whether the products and the Pade solve run as kernels on `a`'s
            accelerator rather than on the host.
        block: Panel width of the blocked `lu_factor` that solves the Pade
            system.

    Args:
        a: The `n x n` matrix to exponentiate.

    Returns:
        The `n x n` matrix `exp(a)`, on `a`'s device.

    Raises:
        If a device allocation, copy or kernel launch fails.
    """
    comptime n = dim[T, 0]
    var ctx = a.context()

    # 1. Scale.
    var magnitude = Float64(_matrix_norm[ord=1, gpu=gpu](_canonical[n, n](a)))
    var squarings = 0
    if magnitude > _THETA13:
        squarings = Int(_ceil(_log2(magnitude / _THETA13)))
    var scale = Scalar[T.dtype](1.0 / Float64(1 << squarings))
    var scaled = multiply(_canonical[n, n](a), scale)

    # 2. The approximant. `a2`, `a4` and `a6` are shared by both halves,
    # which is what makes degree 13 six products rather than thirteen. A
    # squaring needs a second named copy: `matmul` takes both operands
    # `mut` and Mojo will not pass one binding twice.
    var scaled_again = copy(scaled)
    var a2 = _precise_product[gpu=gpu](scaled, scaled_again)
    var a2_again = copy(a2)
    var a4 = _precise_product[gpu=gpu](a2, a2_again)
    var a2_third = copy(a2)
    var a6 = _precise_product[gpu=gpu](a4, a2_third)
    var identity = eye[n, T.dtype](ctx)

    var odd_inner = add(
        add(
            multiply(a6, Scalar[T.dtype](_B13)),
            multiply(a4, Scalar[T.dtype](_B11)),
        ),
        multiply(a2, Scalar[T.dtype](_B9)),
    )
    var odd_outer = add(
        add(
            add(
                multiply(a6, Scalar[T.dtype](_B7)),
                multiply(a4, Scalar[T.dtype](_B5)),
            ),
            multiply(a2, Scalar[T.dtype](_B3)),
        ),
        multiply(identity, Scalar[T.dtype](_B1)),
    )
    var odd_part = add(_precise_product[gpu=gpu](a6, odd_inner), odd_outer)
    var u = _precise_product[gpu=gpu](scaled, odd_part)

    var even_inner = add(
        add(
            multiply(a6, Scalar[T.dtype](_B12)),
            multiply(a4, Scalar[T.dtype](_B10)),
        ),
        multiply(a2, Scalar[T.dtype](_B8)),
    )
    var even_outer = add(
        add(
            add(
                multiply(a6, Scalar[T.dtype](_B6)),
                multiply(a4, Scalar[T.dtype](_B4)),
            ),
            multiply(a2, Scalar[T.dtype](_B2)),
        ),
        multiply(identity, Scalar[T.dtype](_B0)),
    )
    var v = add(_precise_product[gpu=gpu](a6, even_inner), even_outer)

    # `(V - U) r = V + U`, solved against the whole right-hand side at once
    # so the update between diagonal blocks is a GEMM rather than `n`
    # separate `gemv`s.
    var denominator = subtract(v, u)
    var numerator = add(v, u)
    var factored = lu_factor[gpu=gpu, block=block](denominator)
    var result = factored._solve_matrix[block=block](numerator)

    # 3. Undo the scaling.
    for _ in range(squarings):
        var mirror = copy(result)
        result = _precise_product[gpu=gpu](result, mirror)
    return result^


# ------------------------------------------------- Schur-based functions

comptime _GL8_X: Array[Float64, 8] = [
    0.0198550717512318842,
    0.10166676129318663,
    0.237233795041835507,
    0.408282678752175098,
    0.591717321247824902,
    0.762766204958164493,
    0.89833323870681337,
    0.980144928248768116,
]
comptime _GL8_W: Array[Float64, 8] = [
    0.0506142681451881296,
    0.111190517226687235,
    0.156853322938943644,
    0.181341891689180991,
    0.181341891689180991,
    0.156853322938943644,
    0.111190517226687235,
    0.0506142681451881296,
]
"""Eight-point Gauss-Legendre nodes and weights on `[0, 1]`: the
partial-fraction form of the degree-8 Pade approximant of `log(1 + x)` is
`sum_j w_j x / (1 + x_j x)`."""

comptime _LOGM_THRESHOLD = 0.25
"""`||T^{1/2^k} - I||_1` at which the square-rooting stops; the degree-8
approximant is at unit roundoff below about `0.34`."""

comptime _MAX_SQUARE_ROOTS = 60


def _block_starts[dtype: DType](t: List[Scalar[dtype]], n: Int) -> List[Int]:
    """The first row of every diagonal block of a real Schur form: a `2 x
    2` block wherever the subdiagonal entry is nonzero, `1 x 1` elsewhere.
    """
    var starts = List[Int]()
    var i = 0
    while i < n:
        starts.append(i)
        if i + 1 < n and t[(i + 1) * n + i] != 0:
            i += 2
        else:
            i += 1
    return starts^


def _take[
    dtype: DType
](
    t: List[Scalar[dtype]], n: Int, i0: Int, j0: Int, rows: Int, cols: Int
) -> List[Scalar[dtype]]:
    var out = List[Scalar[dtype]](capacity=rows * cols)
    for i in range(rows):
        for j in range(cols):
            out.append(t[(i0 + i) * n + (j0 + j)])
    return out^


def _put[
    dtype: DType
](
    mut t: List[Scalar[dtype]],
    n: Int,
    i0: Int,
    j0: Int,
    rows: Int,
    cols: Int,
    block: List[Scalar[dtype]],
):
    for i in range(rows):
        for j in range(cols):
            t[(i0 + i) * n + (j0 + j)] = block[i * cols + j]


def _mul_small[
    dtype: DType
](
    a: List[Scalar[dtype]],
    ra: Int,
    ca: Int,
    b: List[Scalar[dtype]],
    cb: Int,
) -> List[Scalar[dtype]]:
    var out = List[Scalar[dtype]](length=ra * cb, fill=0)
    for i in range(ra):
        for j in range(cb):
            var acc = Scalar[dtype](0)
            for k in range(ca):
                acc += a[i * ca + k] * b[k * cb + j]
            out[i * cb + j] = acc
    return out^


def _sylvester_small[
    dtype: DType
](
    a: List[Scalar[dtype]],
    r: Int,
    b: List[Scalar[dtype]],
    c: Int,
    rhs: List[Scalar[dtype]],
    sign: Scalar[dtype],
    coupled: Bool,
) raises -> List[Scalar[dtype]]:
    """Solve `A X + sign X B = C` for the `r x c` block `X`, `r, c <= 2`, as
    the `rc x rc` linear system on `vec(X)` by Gaussian elimination with
    partial pivoting. A singular system means the two blocks share an
    eigenvalue: where nothing couples them (`coupled` is false -- `T_ij`
    and every `T_ik`, `T_kj` between are zero) the solution is `X = 0`;
    where something does, this is the Jordan-block case the Parlett
    recurrence cannot serve, since `f'` would be needed, and it raises.
    """
    var m = r * c
    var system = List[Scalar[dtype]](length=m * m, fill=0)
    var vec = List[Scalar[dtype]](capacity=m)
    var scale = Scalar[dtype](0)
    for p in range(r):
        for q in range(c):
            var row = p * c + q
            for k in range(r):
                system[row * m + (k * c + q)] += a[p * r + k]
            for k in range(c):
                system[row * m + (p * c + k)] += sign * b[k * c + q]
            vec.append(rhs[p * c + q])
    for i in range(m * m):
        scale = max(scale, abs(system[i]))
    var tiny = Scalar[dtype](1e-13) * (scale if scale > 0 else Scalar[dtype](1))

    for col in range(m):
        var pivot = col
        for row in range(col + 1, m):
            if abs(system[row * m + col]) > abs(system[pivot * m + col]):
                pivot = row
        if abs(system[pivot * m + col]) <= tiny:
            if not coupled:
                return List[Scalar[dtype]](length=m, fill=0)
            raise Error(
                "funm: two Schur blocks share an eigenvalue and are coupled"
                " (a Jordan block); the Parlett recurrence is singular there"
            )
        if pivot != col:
            for k in range(m):
                var tmp = system[col * m + k]
                system[col * m + k] = system[pivot * m + k]
                system[pivot * m + k] = tmp
            var t = vec[col]
            vec[col] = vec[pivot]
            vec[pivot] = t
        for row in range(col + 1, m):
            var factor = system[row * m + col] / system[col * m + col]
            if factor != 0:
                for k in range(col, m):
                    system[row * m + k] -= factor * system[col * m + k]
                vec[row] -= factor * vec[col]
    var x = List[Scalar[dtype]](length=m, fill=0)
    var i = m - 1
    while i >= 0:
        var acc = vec[i]
        for k in range(i + 1, m):
            acc -= system[i * m + k] * x[k]
        x[i] = acc / system[i * m + i]
        i -= 1
    return x^


def _complex_block[
    dtype: DType, f: def[T: FloatLike](T) thin -> T
](block: List[Scalar[dtype]]) -> List[
    Scalar[dtype]
] where dtype.is_floating_point():
    """`f` of a `2 x 2` Schur block with a complex pair `mu +- i nu`: `B =
    mu I + nu J` with `J^2 = -I`, so `f(B) = Re f(lambda) I + Im f(lambda) J`
    with `f` evaluated once over `Complex[Float64]`."""
    comptime P = Scalar[dtype]
    var a = block[0]
    var b = block[1]
    var c = block[2]
    var d = block[3]
    var mu = (a + d) / Scalar[dtype](2)
    var disc = (a - d) * (a - d) + Scalar[dtype](4) * b * c
    var nu = _sqrt(-disc) / Scalar[dtype](2)
    var value = f[Complex[P]](Complex[P](mu, nu))
    var re = value.re
    var im = value.im
    var ratio = im / nu
    var out = List[Scalar[dtype]](capacity=4)
    out.append(re + ratio * (a - mu))
    out.append(ratio * b)
    out.append(ratio * c)
    out.append(re + ratio * (d - mu))
    return out^


def _funm_host[
    dtype: DType, f: def[T: FloatLike](T) thin -> T
](t: List[Scalar[dtype]], n: Int) raises -> List[
    Scalar[dtype]
] where dtype.is_floating_point():
    """The block Parlett recurrence over the real Schur form `t`."""
    comptime P = Scalar[dtype]
    var starts = _block_starts(t, n)
    var m = len(starts)
    var sizes = List[Int](capacity=m)
    for k in range(m):
        var next = starts[k + 1] if k + 1 < m else n
        sizes.append(next - starts[k])
    var out = List[Scalar[dtype]](length=n * n, fill=0)
    for k in range(m):
        var i0 = starts[k]
        if sizes[k] == 1:
            out[i0 * n + i0] = f[P](t[i0 * n + i0])
        else:
            _put(
                out,
                n,
                i0,
                i0,
                2,
                2,
                _complex_block[f=f](_take(t, n, i0, i0, 2, 2)),
            )
    for sep in range(1, m):
        for bi in range(m - sep):
            var bj = bi + sep
            var i0 = starts[bi]
            var j0 = starts[bj]
            var r = sizes[bi]
            var c = sizes[bj]
            var t_ij = _take(t, n, i0, j0, r, c)
            var coupled = False
            for e in range(r * c):
                if t_ij[e] != 0:
                    coupled = True
            for bk in range(bi + 1, bj):
                var k0 = starts[bk]
                var kk = sizes[bk]
                var t_ik = _take(t, n, i0, k0, r, kk)
                var t_kj = _take(t, n, k0, j0, kk, c)
                for e in range(r * kk):
                    if t_ik[e] != 0:
                        coupled = True
                for e in range(kk * c):
                    if t_kj[e] != 0:
                        coupled = True
            var f_ii = _take(out, n, i0, i0, r, r)
            var f_jj = _take(out, n, j0, j0, c, c)
            var rhs = _mul_small(f_ii, r, r, t_ij, c)
            var second = _mul_small(t_ij, r, c, f_jj, c)
            for e in range(r * c):
                rhs[e] -= second[e]
            for bk in range(bi + 1, bj):
                var k0 = starts[bk]
                var kk = sizes[bk]
                var left = _mul_small(
                    _take(out, n, i0, k0, r, kk),
                    r,
                    kk,
                    _take(t, n, k0, j0, kk, c),
                    c,
                )
                var right = _mul_small(
                    _take(t, n, i0, k0, r, kk),
                    r,
                    kk,
                    _take(out, n, k0, j0, kk, c),
                    c,
                )
                for e in range(r * c):
                    rhs[e] += left[e] - right[e]
            var x = _sylvester_small(
                _take(t, n, i0, i0, r, r),
                r,
                _take(t, n, j0, j0, c, c),
                c,
                rhs,
                Scalar[dtype](-1),
                coupled,
            )
            _put(out, n, i0, j0, r, c, x)
    return out^


def _sqrt_f[T: FloatLike](x: T) -> T:
    return x.sqrt()


def _sqrtm_host[
    dtype: DType
](t: List[Scalar[dtype]], n: Int) raises -> List[
    Scalar[dtype]
] where dtype.is_floating_point():
    """The Bjorck-Hammarling recurrence for the principal square root of a
    real Schur form: `U_ii = sqrt(T_ii)`, then `U_ii U_ij + U_ij U_jj = T_ij
    - sum_{i<k<j} U_ik U_kj` block by block. The result is again quasi-
    triangular, which is what lets `logm` iterate it."""
    var starts = _block_starts(t, n)
    var m = len(starts)
    var sizes = List[Int](capacity=m)
    for k in range(m):
        var next = starts[k + 1] if k + 1 < m else n
        sizes.append(next - starts[k])
    var out = List[Scalar[dtype]](length=n * n, fill=0)
    for k in range(m):
        var i0 = starts[k]
        if sizes[k] == 1:
            out[i0 * n + i0] = _sqrt(t[i0 * n + i0])
        else:
            _put(
                out,
                n,
                i0,
                i0,
                2,
                2,
                _complex_block[f=_sqrt_f](_take(t, n, i0, i0, 2, 2)),
            )
    for sep in range(1, m):
        for bi in range(m - sep):
            var bj = bi + sep
            var i0 = starts[bi]
            var j0 = starts[bj]
            var r = sizes[bi]
            var c = sizes[bj]
            var rhs = _take(t, n, i0, j0, r, c)
            for bk in range(bi + 1, bj):
                var k0 = starts[bk]
                var kk = sizes[bk]
                var prod = _mul_small(
                    _take(out, n, i0, k0, r, kk),
                    r,
                    kk,
                    _take(out, n, k0, j0, kk, c),
                    c,
                )
                for e in range(r * c):
                    rhs[e] -= prod[e]
            var x = _sylvester_small(
                _take(out, n, i0, i0, r, r),
                r,
                _take(out, n, j0, j0, c, c),
                c,
                rhs,
                Scalar[dtype](1),
                True,
            )
            _put(out, n, i0, j0, r, c, x)
    return out^


def _solve_dense_host[
    dtype: DType
](a: List[Scalar[dtype]], b: List[Scalar[dtype]], n: Int) raises -> List[
    Scalar[dtype]
]:
    """`X` with `A X = B`, both `n x n`, by Gaussian elimination with
    partial pivoting on the host."""
    var lu = a.copy()
    var x = b.copy()
    for col in range(n):
        var pivot = col
        for row in range(col + 1, n):
            if abs(lu[row * n + col]) > abs(lu[pivot * n + col]):
                pivot = row
        if lu[pivot * n + col] == 0:
            raise Error("logm: singular system in the Pade approximant")
        if pivot != col:
            for k in range(n):
                var t1 = lu[col * n + k]
                lu[col * n + k] = lu[pivot * n + k]
                lu[pivot * n + k] = t1
                var t2 = x[col * n + k]
                x[col * n + k] = x[pivot * n + k]
                x[pivot * n + k] = t2
        for row in range(col + 1, n):
            var factor = lu[row * n + col] / lu[col * n + col]
            if factor != 0:
                for k in range(col, n):
                    lu[row * n + k] -= factor * lu[col * n + k]
                for k in range(n):
                    x[row * n + k] -= factor * x[col * n + k]
    var i = n - 1
    while i >= 0:
        for k in range(n):
            var acc = x[i * n + k]
            for j in range(i + 1, n):
                acc -= lu[i * n + j] * x[j * n + k]
            x[i * n + k] = acc / lu[i * n + i]
        i -= 1
    return x^


def _logm_host[
    dtype: DType
](t: List[Scalar[dtype]], n: Int) raises -> List[
    Scalar[dtype]
] where dtype.is_floating_point():
    """Inverse scaling and squaring on the real Schur form `t`: square
    roots until `||T - I||_1 <= 1/4`, the degree-8 Pade approximant of
    `log(I + X)` as `sum_j w_j X (I + x_j X)^{-1}`, then times `2^k`."""
    var s = t.copy()
    var k = 0
    while k < _MAX_SQUARE_ROOTS:
        var distance = Scalar[dtype](0)
        for j in range(n):
            var column = Scalar[dtype](0)
            for i in range(n):
                var value = s[i * n + j]
                if i == j:
                    value -= Scalar[dtype](1)
                column += abs(value)
            distance = max(distance, column)
        if distance <= Scalar[dtype](_LOGM_THRESHOLD):
            break
        s = _sqrtm_host(s, n)
        k += 1
    var x = s.copy()
    for i in range(n):
        x[i * n + i] -= Scalar[dtype](1)
    var out = List[Scalar[dtype]](length=n * n, fill=0)
    comptime for j in range(8):
        comptime node = _GL8_X[j]
        comptime weight = _GL8_W[j]
        var system = x.copy()
        for e in range(n * n):
            system[e] = system[e] * Scalar[dtype](node)
        for i in range(n):
            system[i * n + i] += Scalar[dtype](1)
        var term = _solve_dense_host(system, x, n)
        for e in range(n * n):
            out[e] += Scalar[dtype](weight) * term[e]
    var factor = Scalar[dtype](Float64(1 << k))
    for e in range(n * n):
        out[e] *= factor
    return out^


def _similar[
    T: TensorLike,
    gpu: Bool,
](z: T, f_host: List[Scalar[T.dtype]], ctx: DeviceContext) raises -> Static[
    T.dtype, dim[T, 0], dim[T, 0]
] where (
    T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
    and dim[T, 1] == dim[T, 0]
):
    """`Z F Z^T` on the device, the step every Schur-based function ends
    with."""
    comptime n = dim[T, 0]
    var f = Static[T.dtype, n, n](f_host.copy(), ctx)
    var zt = rebind_var[Static[T.dtype, n, n]](transpose[gpu=gpu](z))
    var half = _precise_product[gpu=gpu](z, f)
    return _precise_product[gpu=gpu](half, zt)


def funm[
    T: TensorLike,
    f: def[T: FloatLike](T) thin -> T,
    gpu: Bool = False,
](a: T) raises -> Static[T.dtype, dim[T, 0], dim[T, 0]] where (
    (T.dtype.is_floating_point() and dim[T, 0] >= 1)
    and T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
    and dim[T, 1] == dim[T, 0]
):
    """`f(a)` for a scalar `FloatLike` function `f`, as a function of the
    matrix. `scipy.linalg.funm(a, f)`.

    **Tier 2.** `schur` reduces `a` to real Schur form with the cubic term
    in `linalg.matmul`, the block Parlett recurrence evaluates `f` on the
    quasi-triangular factor on the host -- `f` itself at `SIMD` on a `1 x
    1` block and over `Complex[Float64]` on a `2 x 2` one -- and `Z f(T) Z^T`
    returns through two `matmul`s. The module docstring has the recurrence
    and its one singularity: two coupled Schur blocks with the same
    eigenvalue raise.

    `f` is any `def[T: FloatLike](T) -> T`, so a kernel written for
    `numax.special` serves here unchanged:

    ```mojo
    def my_f[T: FloatLike](x: T) -> T:
        return x.exp() * x
    var b = funm[f=my_f](a)
    ```

    Parameters:
        T: The `TensorLike` type of `a`, a square floating-point matrix.
        f: The scalar function to lift, generic over `FloatLike` so it can be
            evaluated at `SIMD` and at `Complex[Float64]`.
        gpu: Whether the Schur reduction and the closing `Z F Z^T` products
            run as kernels on `a`'s accelerator; the recurrence on the
            quasi-triangular factor always runs on the host.

    Args:
        a: The `n x n` matrix to apply `f` to.

    Returns:
        The `n x n` matrix `f(a)`, on `a`'s device.

    Raises:
        If two coupled Schur blocks share an eigenvalue (a Jordan block, where
        the Parlett recurrence is singular), if the Schur QR iteration does
        not converge, or if a device operation fails.
    """
    comptime n = dim[T, 0]
    var ctx = a.context()
    var decomposed = schur[gpu=gpu](a)
    var t = decomposed.t.to_host()
    var f_t = _funm_host[f=f](t, n)
    return _similar[gpu=gpu](decomposed.z, f_t, ctx)


def sqrtm[
    T: TensorLike,
    gpu: Bool = False,
](a: T) raises -> Static[T.dtype, dim[T, 0], dim[T, 0]] where (
    (T.dtype.is_floating_point() and dim[T, 0] >= 1)
    and T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
    and dim[T, 1] == dim[T, 0]
):
    """The principal matrix square root, `X @ X == a`. `scipy.linalg.sqrtm`.

    **Tier 2.** `schur`, then the Bjorck-Hammarling recurrence on the real
    Schur form -- Higham's algorithm, whose denominators are sums of
    principal square roots and never vanish, so repeated and defective
    eigenvalues are fine -- then `Z U Z^T`. Real for a matrix with no
    eigenvalue on the closed negative real axis; where there is one the
    scalar `sqrt` at `SIMD` is NaN and so is the result, which is at least
    loud. `numax.linalg.sqrtm` is the symmetric positive definite
    route through `eigh` for matrices small enough to live in registers.

    Parameters:
        T: The `TensorLike` type of `a`, a square floating-point matrix.
        gpu: Whether the Schur reduction and the closing `Z F Z^T` products
            run as kernels on `a`'s accelerator; the recurrence on the
            quasi-triangular factor always runs on the host.

    Args:
        a: The `n x n` matrix whose principal square root is taken.

    Returns:
        The `n x n` principal square root of `a`, on `a`'s device; NaN where
        `a` has an eigenvalue on the closed negative real axis.

    Raises:
        If a `2 x 2` block system in the recurrence is singular, if the Schur
        QR iteration does not converge, or if a device operation fails.
    """
    comptime n = dim[T, 0]
    var ctx = a.context()
    var decomposed = schur[gpu=gpu](a)
    var t = decomposed.t.to_host()
    var u = _sqrtm_host(t, n)
    return _similar[gpu=gpu](decomposed.z, u, ctx)


def logm[
    T: TensorLike,
    gpu: Bool = False,
](a: T) raises -> Static[T.dtype, dim[T, 0], dim[T, 0]] where (
    (T.dtype.is_floating_point() and dim[T, 0] >= 1)
    and T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
    and dim[T, 1] == dim[T, 0]
):
    """The principal matrix logarithm, `expm(logm(a)) == a`.
    `scipy.linalg.logm`.

    **Tier 2.** `schur`, then inverse scaling and squaring on the real
    Schur form -- square roots by the `sqrtm` recurrence until the factor
    is within `1/4` of the identity, the degree-8 Pade approximant of
    `log(I + X)`, and `2^k` times that -- then `Z L Z^T`. The module
    docstring has the ceiling. Real for a matrix with no eigenvalue on the
    closed negative real axis, NaN otherwise.

    Parameters:
        T: The `TensorLike` type of `a`, a square floating-point matrix.
        gpu: Whether the Schur reduction and the closing `Z F Z^T` products
            run as kernels on `a`'s accelerator; the recurrence on the
            quasi-triangular factor always runs on the host.

    Args:
        a: The `n x n` matrix whose principal logarithm is taken.

    Returns:
        The `n x n` principal logarithm of `a`, on `a`'s device; NaN where `a`
        has an eigenvalue on the closed negative real axis.

    Raises:
        If a square-root step or the Pade approximant meets a singular system,
        if the Schur QR iteration does not converge, or if a device operation
        fails.
    """
    comptime n = dim[T, 0]
    var ctx = a.context()
    var decomposed = schur[gpu=gpu](a)
    var t = decomposed.t.to_host()
    var l = _logm_host(t, n)
    return _similar[gpu=gpu](decomposed.z, l, ctx)


def _similar_dyn[
    dtype: DType
](
    z: Dynamic[dtype, 2],
    f_host: List[Scalar[dtype]],
    n: Int,
    ctx: DeviceContext.Unknown,
) raises -> Dynamic[dtype, 2]:
    var zh = z.to_host()
    var zf = List[Scalar[dtype]](length=n * n, fill=Scalar[dtype](0))
    for i in range(n):
        for p in range(n):
            var zip_v = Float64(zh[i * n + p])
            for j in range(n):
                zf[i * n + j] += Scalar[dtype](
                    zip_v * Float64(f_host[p * n + j])
                )
    var out = List[Scalar[dtype]](length=n * n, fill=Scalar[dtype](0))
    for i in range(n):
        for j in range(n):
            var acc = 0.0
            for p in range(n):
                acc += Float64(zf[i * n + p]) * Float64(zh[j * n + p])
            out[i * n + j] = Scalar[dtype](acc)
    return Dynamic[dtype, 2](row_major(_dyn_shape[2](n, n)), out^, ctx)


def expm[
    T: TensorLike, gpu: Bool = False
](a: T) raises -> Dynamic[T.dtype, 2] where (
    T.dtype.is_floating_point()
    and T.LayoutType.rank == 2
    and not T.LayoutType.all_dims_known
):
    """**Tier 2.** Matrix exponential `expm(a)` for `Dynamic` square matrices.
    """
    var n = a.dim_at(0)
    if a.dim_at(1) != n:
        raise Error("expm: input matrix must be square")
    var ctx = a.context()
    var raw = a.to_host()
    var af = List[Float64](capacity=n * n)
    for i in range(n * n):
        af.append(Float64(raw[i]))
    var res = _f64_expm_pade13(af, n)
    var out = List[Scalar[T.dtype]](capacity=n * n)
    for i in range(n * n):
        out.append(Scalar[T.dtype](res[i]))
    return Dynamic[T.dtype, 2](row_major(_dyn_shape[2](n, n)), out^, ctx)


def sqrtm[
    T: TensorLike, gpu: Bool = False
](a: T) raises -> Dynamic[T.dtype, 2] where (
    T.dtype.is_floating_point()
    and T.LayoutType.rank == 2
    and not T.LayoutType.all_dims_known
):
    """**Tier 2.** Principal matrix square root `sqrtm(a)` for `Dynamic` matrices.
    """
    var n = a.dim_at(0)
    if a.dim_at(1) != n:
        raise Error("sqrtm: input matrix must be square")
    var ctx = a.context()
    var decomposed = schur[gpu=gpu](a)
    var t = decomposed.t.to_host()
    var u = _sqrtm_host(t, n)
    return _similar_dyn[T.dtype](decomposed.z, u, n, ctx)


def logm[
    T: TensorLike, gpu: Bool = False
](a: T) raises -> Dynamic[T.dtype, 2] where (
    T.dtype.is_floating_point()
    and T.LayoutType.rank == 2
    and not T.LayoutType.all_dims_known
):
    """**Tier 2.** Principal matrix logarithm `logm(a)` for `Dynamic` matrices.
    """
    var n = a.dim_at(0)
    if a.dim_at(1) != n:
        raise Error("logm: input matrix must be square")
    var ctx = a.context()
    var decomposed = schur[gpu=gpu](a)
    var t = decomposed.t.to_host()
    var l = _logm_host(t, n)
    return _similar_dyn[T.dtype](decomposed.z, l, n, ctx)


def _cos_f[T: FloatLike](x: T) -> T:
    return x.cos()


def _sin_f[T: FloatLike](x: T) -> T:
    return x.sin()


def cosm[
    T: TensorLike,
    gpu: Bool = False,
](a: T) raises -> Static[T.dtype, dim[T, 0], dim[T, 0]] where (
    (T.dtype.is_floating_point() and dim[T, 0] >= 1)
    and T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
    and dim[T, 1] == dim[T, 0]
):
    """The matrix cosine, `funm` at `cos`. `scipy.linalg.cosm`. `cosm(a) @
    cosm(a) + sinm(a) @ sinm(a)` is the identity.

    Parameters:
        T: The `TensorLike` type of `a`, a square floating-point matrix.
        gpu: Whether the Schur reduction and the closing `Z F Z^T` products
            run as kernels on `a`'s accelerator; the recurrence on the
            quasi-triangular factor always runs on the host.

    Args:
        a: The `n x n` matrix whose matrix cosine is taken.

    Returns:
        The `n x n` matrix cosine of `a`, on `a`'s device.

    Raises:
        If two coupled Schur blocks share an eigenvalue, if the Schur QR
        iteration does not converge, or if a device operation fails.
    """
    comptime n = dim[T, 0]
    return funm[f=_cos_f, gpu=gpu](a)


def sinm[
    T: TensorLike,
    gpu: Bool = False,
](a: T) raises -> Static[T.dtype, dim[T, 0], dim[T, 0]] where (
    (T.dtype.is_floating_point() and dim[T, 0] >= 1)
    and T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
    and dim[T, 1] == dim[T, 0]
):
    """The matrix sine, `funm` at `sin`. `scipy.linalg.sinm`.

    Parameters:
        T: The `TensorLike` type of `a`, a square floating-point matrix.
        gpu: Whether the Schur reduction and the closing `Z F Z^T` products
            run as kernels on `a`'s accelerator; the recurrence on the
            quasi-triangular factor always runs on the host.

    Args:
        a: The `n x n` matrix whose matrix sine is taken.

    Returns:
        The `n x n` matrix sine of `a`, on `a`'s device.

    Raises:
        If two coupled Schur blocks share an eigenvalue, if the Schur QR
        iteration does not converge, or if a device operation fails.
    """
    comptime n = dim[T, 0]
    return funm[f=_sin_f, gpu=gpu](a)


def tanm[
    T: TensorLike,
    gpu: Bool = False,
](a: T) raises -> Static[T.dtype, dim[T, 0], dim[T, 0]] where (
    (T.dtype.is_floating_point() and dim[T, 0] >= 1)
    and T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
    and dim[T, 1] == dim[T, 0]
):
    """The matrix tangent, `sinm(a) @ inverse(cosm(a))`.
    `scipy.linalg.tanm`.

    A *matrix* quotient, not an elementwise one, and the order matters:
    this is the right quotient SciPy computes, so it solves
    `X @ cosm(a) == sinm(a)` rather than forming an inverse. A matrix whose
    cosine is singular -- an eigenvalue at an odd multiple of `pi / 2` --
    has no tangent, and `solve`'s pivoting reports that rather than
    returning a large finite answer.

    Parameters:
        T: The `TensorLike` type of `a`, a square floating-point matrix.
        gpu: Whether the two `funm` evaluations, the transposes and the LU
            solve run as kernels on `a`'s accelerator rather than on the host.

    Args:
        a: The `n x n` matrix whose matrix tangent is taken.

    Returns:
        The `n x n` matrix `X` with `X @ cosm(a) == sinm(a)`, on `a`'s device;
        not finite where `cosm(a)` is singular.

    Raises:
        If `sinm` or `cosm` raises, or if a device operation fails.
    """
    comptime n = dim[T, 0]
    var s = sinm[gpu=gpu](a)
    var c = cosm[gpu=gpu](a)
    # `X C = S` is not a form `lu_factor` solves, so transpose it into
    # `C^T X^T = S^T`, which is the many-right-hand-sides shape, and
    # transpose the answer back. Three permutations, one factorization.
    var ct = transpose[gpu=gpu](c)
    var st = transpose[gpu=gpu](s)
    var factorization = lu_factor[gpu=gpu](ct)
    var xt = factorization._solve_matrix(st)
    return transpose[gpu=gpu](xt)


def fractional_matrix_power[
    T: TensorLike,
    gpu: Bool = False,
](a: T, t: Float64) raises -> Static[T.dtype, dim[T, 0], dim[T, 0]] where (
    (T.dtype.is_floating_point() and dim[T, 0] >= 1)
    and T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
    and dim[T, 1] == dim[T, 0]
):
    """`a^t` for real `t`, as `expm(t logm(a))`.
    `scipy.linalg.fractional_matrix_power`. Real for a matrix with no
    eigenvalue on the closed negative real axis, and `t = 1/2` agrees with
    `sqrtm` to rounding; SciPy's Schur-Pade route is sharper for `t` near
    an integer and is the upgrade.

    Parameters:
        T: The `TensorLike` type of `a`, a square floating-point matrix.
        gpu: Whether `logm` and `expm` run their device parts as kernels on
            `a`'s accelerator rather than on the host.

    Args:
        a: The `n x n` matrix to raise to a power.
        t: The real exponent.

    Returns:
        The `n x n` matrix `expm(t * logm(a))`, on `a`'s device.

    Raises:
        If `logm` or `expm` raises: a singular system in the logarithm, a
        Schur iteration that does not converge, or a failed device operation.
    """
    comptime n = dim[T, 0]
    var l = logm[gpu=gpu](a)
    var scaled = multiply(l, Scalar[T.dtype](t))
    return expm[gpu=gpu](scaled)


def expm[
    T: FloatLike, n: Int, squarings: Int = 8
](a: Array[T, n * n]) -> Array[T, n * n] where squarings >= 0:
    """The `Array`-tier overload: one problem in registers, generic over
    the `FloatLike` conformer. The algorithm and its bound are documented
    at `numax.linalg._array.matfuncs.expm`.

    Parameters:
        T: The `FloatLike` conformer of the entries.
        n: The matrix order.
        squarings: How many times the Pade approximant of `a / 2^squarings` is
            squared; enough that `||a / 2^squarings||_1` is at most about 5.4.

    Args:
        a: The `n x n` matrix, row-major.

    Returns:
        The `n x n` matrix exponential of `a`, row-major.
    """
    return _array_expm[T=T, n=n, squarings=squarings](a)


def sqrtm[
    T: FloatLike, n: Int, sweeps: Int = 12
](a: Array[T, n * n]) -> Array[T, n * n]:
    """The `Array`-tier overload: one problem in registers, generic over
    the `FloatLike` conformer. The algorithm and its bound are documented
    at `numax.linalg._array.matfuncs.sqrtm`.

    Parameters:
        T: The `FloatLike` conformer of the entries.
        n: The matrix order.
        sweeps: The fixed number of Jacobi sweeps the underlying `eigh` runs.

    Args:
        a: The `n x n` symmetric positive definite matrix, row-major; only one
            triangle is read.

    Returns:
        The `n x n` symmetric positive definite square root, row-major; NaN
        where `a` has a negative eigenvalue.
    """
    return _array_sqrtm[T=T, n=n, sweeps=sweeps](a)
