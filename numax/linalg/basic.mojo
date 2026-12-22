"""General solves and inverses: `scipy.linalg._basic`.

**The `Tensor` tier**, with `numax.linalg.basic` holding the
`FloatLike`-generic one -- unpivoted LU plus two substitutions for
`solve`, and a `pinv` over one-sided Jacobi where this one goes through
`numax.linalg.svd`.

`solve` factors with the blocked pivoted `lu_factor` -- whose trailing
update is MAX's GEMM -- and substitutes. It pivots, so it solves systems
the `Array` overload cannot start on. Tier 2. Reach for `lu_factor`
directly and reuse the `LU` when there is more than one right-hand
side; this spelling throws the factorization away.

`inverse` factors once rather than calling `solve` `n` times, and sends
the `n` right-hand sides through the factorization together, so the
substitutions are `trsm` and the work between diagonal blocks is a GEMM.
Note that inverting explicitly is rarely the right move at any size:
solving against a specific right-hand side is both cheaper and better
conditioned.

`pinv` is `svd` followed by one `inner` product: `V diag(1/s) U^T` with
the small singular values dropped, which is what to reach for instead of
`inverse` when the matrix may be singular, rectangular, or both.

MAX ships no `solve`, no `inv` and no pseudo-inverse at any size, so
nothing here delegates.
"""

from numax.core._repr import write_struct
from layout import Coord
from layout.layout import TensorLayout, row_major

from ..core.tensorlike import TensorLike, TensorView, dim, is_row_major
from ..core.tensor import (
    _canonical,
    Dynamic,
    Static,
    Tensor,
    _LayoutOf,
    _dyn_shape,
    _dyn_shape_from,
    _same_order,
    eye,
)

from .blas import inner
from .eigen import svd
from .lu import lu_factor
from std.collections import Array
from ..core.numeric import FloatLike
from ._array.basic import inverse as _array_inverse
from ._array.basic import pinv as _array_pinv
from ._array.basic import solve as _array_solve


def solve[
    A: TensorLike,
    B: TensorLike,
    gpu: Bool = False,
    block: Int = 16 if gpu else 32,
](a: A, b: B) raises -> Static[A.dtype, dim[A, 0]] where (
    A.dtype.is_floating_point()
    and A.LayoutType.rank == 2
    and A.LayoutType.all_dims_known
    and dim[A, 1] == dim[A, 0]
    and B.dtype == A.dtype
    and B.LayoutType.rank == 1
    and B.LayoutType.all_dims_known
    and dim[B, 0] == dim[A, 0]
):
    """**Tier 2.** `x` with `a @ x == b`. `scipy.linalg.solve`.

    Factors with `lu_factor` -- blocked, partially pivoted, trailing update
    in MAX -- and substitutes. Call `lu_factor` directly and reuse the
    `LU` when there is more than one right-hand side; this spelling
    throws the factorization away.

    Unlike the `Array[T, n*n]` sibling, this pivots, so it solves systems
    that one cannot start on. The trade is the generic `T`: picking a row
    by magnitude is a branch on data, so there is no conformer axis here.
    Both halves do run on the accelerator at `gpu=True` -- the
    factorization and the two substitutions alike, since `LU` carries
    `gpu` in its type and cannot be solved against on the wrong device.

    Parameters:
        A: The `TensorLike` type of `a`, a square `n x n` floating-point
            matrix with static extents.
        B: The `TensorLike` type of `b`, a length-`n` vector of `A.dtype`.
        gpu: Run the factorization and both substitutions on the tensors'
            device rather than the host.
        block: The panel width of the blocked LU and the substitutions.

    Args:
        a: The `n x n` coefficient matrix.
        b: The length-`n` right-hand side.

    Returns:
        The length-`n` solution `x`, on `a`'s device.

    Raises:
        If a device allocation, copy or kernel launch fails; a singular `a`
        does not raise and yields non-finite entries instead.
    """
    comptime n = dim[A, 0]
    var factorization = lu_factor[gpu=gpu, block=block](a)
    # `b` retyped to the factorization's own `Static[dtype, n]` so the
    # solve's `T.dtype == Self.dtype` and `dim[T, 0] == Self.n` are the same
    # expression on both sides; Mojo 1.2 does not discharge them from the
    # `where` above.
    var rhs = rebind_var[Static[A.dtype, n]](
        _same_order(b, Static[B.dtype, n]._static_layout())
    )
    return factorization._solve_vector[block=block](rhs)


def solve[
    A: TensorLike,
    B: TensorLike,
    gpu: Bool = False,
    block: Int = 16 if gpu else 32,
](a: A, b: B) raises -> Dynamic[A.dtype, 1] where (
    A.dtype.is_floating_point()
    and A.LayoutType.rank == 2
    and B.dtype == A.dtype
    and B.LayoutType.rank == 1
    and not (A.LayoutType.all_dims_known and B.LayoutType.all_dims_known)
):
    """**Tier 2.** The run-time-shape overload: `x` with `a @ x == b` when
    either extent is data. `scipy.linalg.solve`.

    `lu_factor`'s run-time-shape overload and `DynamicLU.solve`, the same
    blocked kernels as the static spelling.

    Parameters:
        A: The `TensorLike` type of `a`, a square rank-2 matrix.
        B: The `TensorLike` type of `b`, a rank-1 vector of `A.dtype`.
        gpu: Run the factorization and both substitutions on the device.
        block: The panel width.

    Args:
        a: The `n x n` coefficient matrix.
        b: The length-`n` right-hand side.

    Returns:
        The length-`n` solution, on `a`'s device.

    Raises:
        If `a` is not square or `b` is not `n` long, or a device operation
        fails.
    """
    var n = a.dim_at(0)
    var square = _same_order(a, row_major(_dyn_shape[2](n, a.dim_at(1))))
    var factored = lu_factor[gpu=gpu, block=block](square)
    return factored.solve(b, block)


def inverse[
    T: TensorLike,
    gpu: Bool = False,
    block: Int = 16 if gpu else 32,
](a: T) raises -> Static[T.dtype, dim[T, 0], dim[T, 0]] where (
    T.dtype.is_floating_point()
    and T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
    and dim[T, 1] == dim[T, 0]
):
    """**Tier 2.** `A^-1`, by factoring once and solving against the whole
    identity at once. `scipy.linalg.inv`.

    One `lu_factor` and one `LU.solve` with `n` right-hand sides, so
    the substitutions are `trsm` rather than `n` separate `trsv`s: the
    update between diagonal blocks is a matrix product and goes to MAX's
    `matmul`. That is the difference from the `Array[T, n*n]` sibling,
    which substitutes column by column because at register residency
    there is nothing else to do.

    Inverting explicitly is still rarely the right move. `solve` against
    the right-hand side actually wanted is cheaper and better conditioned,
    and `cholesky_solve` cheaper again when the matrix is positive
    definite. This exists for the cases that genuinely need the entries of
    `A^-1` -- a covariance matrix's precision, for instance.

    Parameters:
        T: The `TensorLike` type of `a`, a square `n x n` floating-point
            matrix with static extents.
        gpu: Run the factorization and the substitutions on `a`'s device
            rather than the host.
        block: The panel width of the blocked LU and the substitutions.

    Args:
        a: The `n x n` matrix to invert.

    Returns:
        The `n x n` inverse `A^-1`, on `a`'s device.

    Raises:
        If a device allocation, copy or kernel launch fails; a singular `a`
        does not raise and yields non-finite entries instead.
    """
    comptime n = dim[T, 0]
    var factorization = lu_factor[gpu=gpu, block=block](a)
    var identity = eye[n, T.dtype](a.context())
    return factorization._solve_matrix[block=block](identity)


def pinv[
    T: TensorLike,
    gpu: Bool = False,
](a: T, rcond: Float64 = 1e-15) raises -> Static[
    T.dtype, dim[T, 1], dim[T, 0]
] where (
    (T.dtype.is_floating_point() and dim[T, 0] >= dim[T, 1] and dim[T, 1] >= 1)
    and T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
):
    """**Tier 2.** The Moore-Penrose pseudoinverse, `V diag(1/s) U^T`, with
    singular values below `rcond` times the largest dropped.
    `numpy.linalg.pinv`, and `scipy.linalg.pinv`'s shape.

    Reach for this instead of `inverse` when the matrix might be singular,
    nearly so, or not square at all: `inverse` solves against the identity
    through a pivoted LU and returns enormous garbage for a near-singular
    input, whereas here a singular direction contributes nothing rather
    than dominating. `n x m` for an `m x n` input, so `pinv(a) @ a` is the
    `n x n` identity when `a` has full column rank.

    `svd` device-resident, then `V` scaled column by column on the host --
    `n x n`, the small factor -- and one `inner` product against `U`,
    which is `linalg.matmul` reading `U` transposed in place. `rcond`
    defaults to NumPy's `1e-15`; the `Array` tier uses `1e-12`, because at
    a fixed Jacobi sweep count its small singular values carry more noise.

    Parameters:
        T: The `TensorLike` type of `a`, an `m x n` floating-point matrix
            with static extents and `m >= n >= 1`.
        gpu: Run the `svd` and the final product on `a`'s device; the
            `n x n` column scaling always runs on the host.

    Args:
        a: The `m x n` matrix to pseudo-invert.
        rcond: Singular values at or below `rcond` times the largest are
            treated as zero.

    Returns:
        The `n x m` pseudoinverse, on `a`'s device.

    Raises:
        If a device operation fails, or the `svd` iteration does not
        converge (in practice, a NaN or infinity in `a`).
    """
    comptime m = dim[T, 0]
    comptime n = dim[T, 1]
    var factored = svd[gpu=gpu](a)
    var s = factored.s.to_host()
    var threshold = Float64(s[0]) * rcond

    var v_scaled = factored.v.to_host()
    for j in range(n):
        var inv = Scalar[T.dtype](0)
        if Float64(s[j]) > threshold:
            inv = Scalar[T.dtype](1) / s[j]
        for i in range(n):
            v_scaled[i * n + j] = v_scaled[i * n + j] * inv
    # Typed at `dim[T, 1]`, the extent `factored.v` carries, so `inner`'s
    # `dim[B, 1] == dim[A, 1]` is the same expression on both sides: Mojo
    # 1.2 does not discharge it from `where dim[T, 1] == dim[T, 0]`.
    comptime n1 = dim[T, 1]
    var scaled = Static[T.dtype, n1, n1](v_scaled^, a.context())
    return inner[gpu=gpu](scaled, factored.u)


def pinv[
    T: TensorLike,
    gpu: Bool = False,
](a: T, rcond: Float64 = 1e-15) raises -> Dynamic[T.dtype, 2] where (
    T.dtype.is_floating_point()
    and T.LayoutType.rank == 2
    and not T.LayoutType.all_dims_known
):
    """**Tier 2.** Moore-Penrose pseudoinverse for `Dynamic` `m x n` matrices.
    """
    var m = a.dim_at(0)
    var n = a.dim_at(1)
    var ctx = a.context()
    if m >= n:
        var factored = svd[gpu=gpu](a)
        var s = factored.s.to_host()
        var threshold = Float64(s[0]) * rcond
        var v_scaled = factored.v.to_host()
        for j in range(n):
            var inv = Scalar[T.dtype](0)
            if Float64(s[j]) > threshold:
                inv = Scalar[T.dtype](1) / s[j]
            for i in range(n):
                v_scaled[i * n + j] *= inv
        var u_h = factored.u.to_host()
        var out = List[Scalar[T.dtype]](length=n * m, fill=Scalar[T.dtype](0))
        for i in range(n):
            for j in range(m):
                var acc = Float64(0)
                for p in range(n):
                    acc += Float64(v_scaled[i * n + p]) * Float64(
                        u_h[j * n + p]
                    )
                out[i * m + j] = Scalar[T.dtype](acc)
        return Dynamic[T.dtype, 2](row_major(_dyn_shape[2](n, m)), out^, ctx)
    else:
        # Wide matrix (m < n): pinv(A) = pinv(A^T)^T
        var ah = a.to_host()
        var at_h = List[Scalar[T.dtype]](length=n * m, fill=Scalar[T.dtype](0))
        for i in range(m):
            for j in range(n):
                at_h[j * m + i] = ah[i * n + j]
        var at = Dynamic[T.dtype, 2](row_major(_dyn_shape[2](n, m)), at_h^, ctx)
        var p_at = pinv[gpu=gpu](at, rcond=rcond).to_host()
        var out = List[Scalar[T.dtype]](length=n * m, fill=Scalar[T.dtype](0))
        for i in range(m):
            for j in range(n):
                out[j * m + i] = p_at[i * n + j]
        return Dynamic[T.dtype, 2](row_major(_dyn_shape[2](n, m)), out^, ctx)


def _svd_tolerance[
    dtype: DType
](s: List[Scalar[dtype]], m: Int, n: Int, rcond: Optional[Float64]) -> Float64:
    """The singular-value cutoff `orth` and `null_space` share.

    SciPy's default: the largest singular value times `max(m, n)` times the
    machine epsilon of `dtype`. An explicit `rcond` is used as a multiplier
    of the largest singular value instead, which is `pinv`'s convention in
    this module.
    """
    var largest = Float64(s[0])
    if rcond:
        return largest * rcond.value()
    # The same two constants `matrix_rank` uses, for the same reason: this
    # has to be the cutoff that routine reports a rank against.
    var eps: Float64
    comptime if dtype == DType.float32:
        eps = 1.1920929e-07
    else:
        eps = 2.220446049250313e-16
    return largest * Float64(max(m, n)) * eps


def orth[
    T: TensorLike,
    gpu: Bool = False,
](a: T, rcond: Optional[Float64] = None) raises -> Dynamic[T.dtype, 2] where (
    (T.dtype.is_floating_point() and dim[T, 0] >= dim[T, 1] and dim[T, 1] >= 1)
    and T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
):
    """An orthonormal basis for the range of `a`, as columns.
    `scipy.linalg.orth`.

    The columns of `U` whose singular value clears the tolerance, so the
    result is `m x rank`. **`rank` is a run-time fact**, which is why this
    returns a `Dynamic` where `svd` returns a statically shaped
    `SVD`: the number of columns depends on the matrix's *values*,
    and nothing in the type system can see it. `matrix_rank` is the same
    count on its own.

    `rcond` defaults to SciPy's cutoff -- the largest singular value times
    `max(m, n)` times the machine epsilon -- and an explicit one is read as
    a multiplier of the largest singular value, matching `pinv` above.

    **Tier 2**, through `svd`, whose device path `gpu=True` takes.

    Parameters:
        T: The `TensorLike` type of `a`, an `m x n` floating-point matrix
            with static extents and `m >= n >= 1`.
        gpu: Run the underlying `svd` on `a`'s device; the column selection
            runs on the host.

    Args:
        a: The `m x n` matrix whose range is wanted.
        rcond: A multiplier of the largest singular value to use as the
            cutoff; `None` selects SciPy's `max(m, n) * eps` default.

    Returns:
        An `m x rank` `Dynamic` tensor whose orthonormal columns span the
        range of `a`.

    Raises:
        If a device operation fails, or the `svd` iteration does not
        converge (in practice, a NaN or infinity in `a`).
    """
    comptime m = dim[T, 0]
    comptime n = dim[T, 1]
    var factored = svd[gpu=gpu](a)
    var s = factored.s.to_host()
    var cutoff = _svd_tolerance(s, m, n, rcond)

    var keep = List[Int](capacity=n)
    for j in range(n):
        if Float64(s[j]) > cutoff:
            keep.append(j)

    var u = factored.u.to_host()
    var rank = len(keep)
    var values = List[Scalar[T.dtype]](length=m * rank, fill=0)
    for i in range(m):
        for c in range(rank):
            values[i * rank + c] = u[i * n + keep[c]]

    var extents = List[Int](capacity=2)
    extents.append(m)
    extents.append(rank)
    return Dynamic[T.dtype, 2](
        row_major(_dyn_shape_from[2](extents)), values^, a.context()
    )


def null_space[
    T: TensorLike,
    gpu: Bool = False,
](a: T, rcond: Optional[Float64] = None) raises -> Dynamic[T.dtype, 2] where (
    (T.dtype.is_floating_point() and dim[T, 0] >= dim[T, 1] and dim[T, 1] >= 1)
    and T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
):
    """An orthonormal basis for the null space of `a`, as columns.
    `scipy.linalg.null_space`.

    `orth`'s complement: the columns of `V` whose singular value falls
    *below* the tolerance, so the result is `n x (n - rank)` and is
    `Dynamic` for the same reason. `a @ null_space(a)` is zero to rounding.

    A full-rank `a` gives a basis with zero columns rather than an error,
    which is SciPy's behavior and the useful one -- the emptiness is the
    answer.

    Parameters:
        T: The `TensorLike` type of `a`, an `m x n` floating-point matrix
            with static extents and `m >= n >= 1`.
        gpu: Run the underlying `svd` on `a`'s device; the column selection
            runs on the host.

    Args:
        a: The `m x n` matrix whose null space is wanted.
        rcond: A multiplier of the largest singular value to use as the
            cutoff; `None` selects SciPy's `max(m, n) * eps` default.

    Returns:
        An `n x (n - rank)` `Dynamic` tensor whose orthonormal columns span
        the null space of `a`, with zero columns when `a` has full rank.

    Raises:
        If a device operation fails, or the `svd` iteration does not
        converge (in practice, a NaN or infinity in `a`).
    """
    comptime m = dim[T, 0]
    comptime n = dim[T, 1]
    var factored = svd[gpu=gpu](a)
    var s = factored.s.to_host()
    var cutoff = _svd_tolerance(s, m, n, rcond)

    var drop = List[Int](capacity=n)
    for j in range(n):
        if Float64(s[j]) <= cutoff:
            drop.append(j)

    # `v` holds the right singular vectors as columns, so a null-space
    # basis vector is a column of `v` -- no transpose, unlike SciPy, whose
    # `Vh` makes it a row.
    var v = factored.v.to_host()
    var nullity = len(drop)
    var values = List[Scalar[T.dtype]](length=n * nullity, fill=0)
    for i in range(n):
        for c in range(nullity):
            values[i * nullity + c] = v[i * n + drop[c]]

    var extents = List[Int](capacity=2)
    extents.append(n)
    extents.append(nullity)
    return Dynamic[T.dtype, 2](
        row_major(_dyn_shape_from[2](extents)), values^, a.context()
    )


struct Polar[dtype: DType, n: Int](
    Movable, Writable where dtype.is_floating_point() and n >= 1
):
    """`polar`'s result: `A = U P` with `U` orthogonal and `P` symmetric
    positive semidefinite.

    A struct rather than SciPy's `(u, p)` tuple, for the reason `QR`
    and `SVD` are structs: Mojo 1.0 cannot destructure a `Tuple` of
    two `Tensor`s.
    """

    var u: Static[Self.dtype, Self.n, Self.n]
    """The orthogonal factor -- the closest orthogonal matrix to `A` in
    the Frobenius norm, which is what makes `polar` an orthogonalizer."""

    var p: Static[Self.dtype, Self.n, Self.n]
    """The symmetric positive semidefinite factor, `sqrtm(A^T A)`."""

    def __init__(
        out self,
        var u: Static[Self.dtype, Self.n, Self.n],
        var p: Static[Self.dtype, Self.n, Self.n],
    ):
        """Pair the two factors of a polar decomposition.

        Args:
            u: The `n x n` orthogonal factor, taken by move.
            p: The `n x n` symmetric positive semidefinite factor, taken by
                move.
        """
        self.u = u^
        self.p = p^

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


def polar[
    T: TensorLike,
    gpu: Bool = False,
](a: T) raises -> Polar[T.dtype, dim[T, 0]] where (
    (T.dtype.is_floating_point() and dim[T, 0] >= dim[T, 0] and dim[T, 0] >= 1)
    and T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
    and dim[T, 1] == dim[T, 0]
    and dim[T, 0] >= dim[T, 1]
    and dim[T, 1] >= 1
):
    """The right polar decomposition `a = U P`: `U` orthogonal, `P`
    symmetric positive semidefinite. `scipy.linalg.polar`, `side="right"`.

    The `n >= n` in the `where` clause is not a typo. `svd` requires
    `m >= n` and the prover does no arithmetic on evidence, so a square
    call has to restate that clause with both sides spelled `n` for it to
    be discharged (`findings.mdc`).

    From the SVD, which is how SciPy computes it too: with `a = W S V^T`,
    `U` is `W V^T` and `P` is `V S V^T`. Both are two products over the
    factors `svd` already returns, so this adds a name and no algorithm.

    Square only. SciPy takes a rectangular `a`, but the left and right
    factors then have different shapes and only one of them is square, so
    the general form wants a `side` parameter changing the return type --
    deferred until a caller needs it rather than guessed at.

    `sqrtm(a^T a)` is the same `P` by definition and is the slower route;
    `P` here never forms `a^T a`, so it does not square the condition
    number.

    **Tier 2**, through `svd`, whose device path `gpu=True` takes.

    Parameters:
        T: The `TensorLike` type of `a`, a square `n x n` floating-point
            matrix with static extents.
        gpu: Run the `svd` and both products on `a`'s device; scaling `V`
            by the singular values runs on the host.

    Args:
        a: The `n x n` matrix to decompose.

    Returns:
        A `Polar` holding the `n x n` orthogonal factor `u` and the `n x n`
        symmetric positive semidefinite factor `p`.

    Raises:
        If a device operation fails, or the `svd` iteration does not
        converge (in practice, a NaN or infinity in `a`).
    """
    comptime n = dim[T, 0]
    var factored = svd[gpu=gpu](a)

    # U = W V^T, with `inner` supplying the transpose of its second
    # operand rather than materializing one.
    var orthogonal = inner[gpu=gpu](factored.u, factored.v)

    # P = V S V^T: scale V's columns by the singular values first, then
    # the same transposed product.
    var s = factored.s.to_host()
    var v_scaled = factored.v.to_host()
    for j in range(n):
        for i in range(n):
            v_scaled[i * n + j] = v_scaled[i * n + j] * s[j]
    # Typed at `dim[T, 1]`, the extent `factored.v` carries, so `inner`'s
    # `dim[B, 1] == dim[A, 1]` is the same expression on both sides: Mojo
    # 1.2 does not discharge it from `where dim[T, 1] == dim[T, 0]`.
    comptime n1 = dim[T, 1]
    var scaled = Static[T.dtype, n1, n1](v_scaled^, a.context())
    var positive = inner[gpu=gpu](scaled, factored.v)

    # The products are typed through `dim[..]` of their operands, which the
    # checker does not fold to `n`; `as_static` re-types them, zero-copy.
    return Polar[T.dtype, n](
        orthogonal^.as_static[n, n](), positive^.as_static[n, n]()
    )


# ---------------------------------------------- tensorsolve and tensorinv


def _isqrt(n: Int) -> Int:
    """The integer square root, exact where `n` is a perfect square;
    evaluable at compile time."""
    if n <= 0:
        return 0
    var x = n
    var y = (x + 1) // 2
    while y < x:
        x = y
        y = (x + n // x) // 2
    return x


def _static_size[LayoutType: TensorLayout]() -> Int:
    """The element count of a compile-time shape, read off the layout
    *type* so it can fix a `where`-clause-sized matrix before any tensor
    exists."""
    return row_major(Coord[*LayoutType._shape_types]()).size()


def tensorsolve[
    A: TensorLike,
    B: TensorLike,
    gpu: Bool = False,
](a: A, b: B) raises -> Dynamic[
    A.dtype, A.LayoutType.rank - B.LayoutType.rank
] where (
    A.dtype == B.dtype
    and A.dtype.is_floating_point()
    and A.LayoutType.rank - B.LayoutType.rank >= 1
):
    """Solve `tensordot(a, x, axes=x.ndim) == b` for `x`.
    `numpy.linalg.tensorsolve(a, b)`.

    `a`'s shape is `b.shape + x.shape` with the two halves of equal
    element count `M`, so `a` read as `M x M` is a square system and `x`
    is its solution read at `a`'s trailing extents -- one `solve`, and
    therefore LAPACK-shaped LU on the device, with every reshape a
    retyping of the same buffer. `M` is the integer square root of `a`'s
    element count, fixed at compile time from its layout; `b`'s size and
    `a`'s leading extents are checked against it at run time.

    Parameters:
        A: The `TensorLike` type of `a`, a floating-point tensor whose
            element count is a perfect square `M * M`.
        B: The `TensorLike` type of `b`, of `A.dtype` and lower rank than
            `A`.
        gpu: Run the underlying `solve` on the tensors' device rather than
            the host.

    Args:
        a: The coefficient tensor, of shape `b.shape + x.shape`.
        b: The right-hand side tensor, with `M` elements.

    Returns:
        The solution `x` as a `Dynamic` tensor of rank `A.rank - B.rank`,
        shaped by `a`'s trailing extents.

    Raises:
        If `b` does not hold `M` elements, if `a`'s leading `b.rank` extents
        do not multiply to `M`, or if a device operation fails.
    """
    comptime ALayout = A.LayoutType
    comptime BLayout = B.LayoutType
    comptime total = _static_size[ALayout]()
    comptime m = _isqrt(total)
    comptime assert (
        m * m == total
    ), "tensorsolve: a's element count must be a perfect square"
    comptime rank_b = BLayout.rank
    comptime rank_x = ALayout.rank - rank_b
    if b.size() != m:
        raise Error("tensorsolve: b has ", b.size(), " elements; a implies ", m)
    var leading = 1
    for d in range(rank_b):
        leading *= a.dim_at(d)
    if leading != m:
        raise Error(
            "tensorsolve: a's first ",
            rank_b,
            " extents multiply to ",
            leading,
            ", not the ",
            m,
            " its element count implies",
        )
    var square = _canonical[m, m](a)
    var rhs = _canonical[m](b)
    var x = solve[gpu=gpu](square, rhs)
    var extents = List[Int](capacity=rank_x)
    for d in range(rank_b, rank_b + rank_x):
        extents.append(a.dim_at(d))
    return Dynamic[A.dtype, rank_x](
        x._buffer.copy(),
        row_major(_dyn_shape_from[rank_x](extents)),
        x._ctx,
        x.on_host(),
    )


def tensorinv[
    T: TensorLike,
    ind: Int = 2,
    gpu: Bool = False,
](a: T) raises -> Dynamic[T.dtype, T.LayoutType.rank] where (
    T.dtype.is_floating_point() and ind >= 1 and ind < T.LayoutType.rank
):
    """The inverse of `a` with respect to `tensordot` at `ind` axes:
    `tensordot(tensorinv(a), a, ind)` is the identity.
    `numpy.linalg.tensorinv(a, ind)`.

    `a`'s first `ind` extents and its remaining ones must each multiply to
    the same `M` -- `M` fixed at compile time as the square root of the
    element count, the split checked at run time; `a` read as `M x M` is
    inverted with `inverse` and the result read back with the two halves
    of the shape swapped, so it contracts against `a`'s leading axes.

    Parameters:
        T: The `TensorLike` type of `a`, a floating-point tensor whose
            element count is a perfect square `M * M`.
        ind: The number of leading axes contracted by `tensordot`; must lie
            in `[1, T.rank)`.
        gpu: Run the underlying `inverse` on `a`'s device rather than the
            host.

    Args:
        a: The tensor to invert, whose first `ind` extents multiply to `M`.

    Returns:
        The inverse as a `Dynamic` tensor of `a`'s rank, with `a`'s trailing
        extents first and its leading `ind` extents last.

    Raises:
        If `a`'s first `ind` extents do not multiply to `M`, or if a device
        operation fails.
    """
    comptime ALayout = T.LayoutType
    comptime total = _static_size[ALayout]()
    comptime m = _isqrt(total)
    comptime assert (
        m * m == total
    ), "tensorinv: a's element count must be a perfect square"
    comptime rank = ALayout.rank
    var leading = 1
    for d in range(ind):
        leading *= a.dim_at(d)
    if leading != m:
        raise Error(
            "tensorinv: the first ",
            ind,
            " extents multiply to ",
            leading,
            ", not the ",
            m,
            " the element count implies",
        )
    var square = _canonical[m, m](a)
    var inv = inverse[gpu=gpu](square)
    var extents = List[Int](capacity=rank)
    for d in range(ind, rank):
        extents.append(a.dim_at(d))
    for d in range(ind):
        extents.append(a.dim_at(d))
    return Dynamic[T.dtype, rank](
        inv._buffer.copy(),
        row_major(_dyn_shape_from[rank](extents)),
        inv._ctx,
        inv.on_host(),
    )


def inverse[T: FloatLike, n: Int](a: Array[T, n * n]) -> Array[T, n * n]:
    """The `Array`-tier overload: one problem in registers, generic over
    the `FloatLike` conformer. The algorithm and its bound are documented
    at `numax.linalg._array.basic.inverse`.

    Parameters:
        T: The `FloatLike` conformer of the entries.
        n: The matrix order.

    Args:
        a: The `n x n` matrix to invert, row-major.

    Returns:
        The `n x n` inverse, row-major.
    """
    return _array_inverse[T=T, n=n](a)


def pinv[
    T: FloatLike, n: Int, sweeps: Int = 12, rcond: Float64 = 1e-12
](a: Array[T, n * n]) -> Array[T, n * n]:
    """The `Array`-tier overload: one problem in registers, generic over
    the `FloatLike` conformer. The algorithm and its bound are documented
    at `numax.linalg._array.basic.pinv`.

    Parameters:
        T: The `FloatLike` conformer of the entries.
        n: The matrix order.
        sweeps: The fixed number of one-sided Jacobi sweeps.
        rcond: Singular values at or below `rcond` times the largest are
            treated as zero.

    Args:
        a: The `n x n` matrix to pseudo-invert, row-major.

    Returns:
        The `n x n` pseudoinverse, row-major.
    """
    return _array_pinv[T=T, n=n, sweeps=sweeps, rcond=rcond](a)


def solve[
    T: FloatLike, n: Int
](a: Array[T, n * n], b: Array[T, n]) -> Array[T, n]:
    """The `Array`-tier overload: one problem in registers, generic over
    the `FloatLike` conformer. The algorithm and its bound are documented
    at `numax.linalg._array.basic.solve`.

    Parameters:
        T: The `FloatLike` conformer of the entries.
        n: The system order.

    Args:
        a: The `n x n` coefficient matrix, row-major.
        b: The length-`n` right-hand side.

    Returns:
        The length-`n` solution `x` with `a @ x == b`.
    """
    return _array_solve[T=T, n=n](a, b)
