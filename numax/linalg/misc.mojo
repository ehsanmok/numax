"""Scalar summaries of a matrix: `scipy.linalg._misc`'s `norm`, plus
`numpy.linalg`'s `trace` and `cond`.

**The `Tensor` tier.** `norm` and `trace` here are compositions of MAX's
reductions -- `ReduceSum` under the `rowwise` scaffolder for the folds,
`elementwise` for the magnitudes and the diagonal gather -- so they thread
on CPU and tier on GPU, and only the scalar comes back.
`numax.linalg.misc` has the tier-1 loops of the same two names, and
`cond`, which stays `Array`-only because `svd` does.

MAX ships no norm of any kind and no `trace`, so what is delegated is the
reduction underneath, not the operation.

`norm` takes `ord` as a compile-time parameter at both tiers -- `NORM_FRO`
(default), `1` or `NORM_INF`, matching `numpy.linalg.norm` -- because each is a
different reduction. Over `Array` that is forced (a tier-1 kernel cannot
branch on which one at run time); here it keeps the three launch sequences
from being chosen at run time. `NORM_FRO` and `NORM_INF` are defined in this module
and shared by both tiers, so `norm[..., NORM_FRO]` reads the same either way.
"""

from numax.core.rowwise import RowCoord
from layout import Coord, TileTensor, coord_to_index_list
from layout.layout import row_major
from layout.tile_tensor import DefaultEngine
from numax.core._drive import elementwise
from std.math import sqrt as _sqrt
from std.utils import IndexList

from .common import _mut_view, _mut_view_as
from ..core.tensorlike import TensorLike, TensorView, dim, is_row_major
from ..core.tensor import Static
from ..core.rowwise import max_axis, reduce_all, sum_axis

from .blas import _target, asum as _asum, nrm2 as _nrm2
from .eigen import svdvals
from std.collections import Array
from ..core.numeric import FloatLike
from ._array.misc import cond as _array_cond
from ._array.misc import norm as _array_norm
from ._array.misc import trace as _array_trace


comptime NORM_FRO = 0
"""`ord` for `norm`: the Frobenius (entrywise 2-) norm. The default."""


comptime NORM_INF = -1
"""`ord` for `norm`: the induced infinity-norm over a matrix, the largest
magnitude over a vector."""


comptime NORM_NEG_INF = -2
"""`ord` for the vector `norm`: the *smallest* magnitude. `numpy`'s
`-inf`. Meaningless for a matrix, and the matrix overload's `where` clause
rejects it."""


comptime _Flat[dtype: DType] = TileTensor[
    dtype,
    type_of(row_major(Coord(0))),
    MutAnyOrigin,
    Engine=DefaultEngine[element_width=1],
]
"""A runtime-shaped rank-1 view over an existing pointer.

What the whole-matrix reductions want: `reduce_all` folds a rank-1 view,
and a Frobenius norm or a trace is a fold over every entry, so the matrix
is read as the vector it already is in memory. Costs nothing -- same
pointer, different layout."""


def trace[
    T: TensorLike,
    gpu: Bool = False,
](a: T) raises -> Scalar[T.dtype] where (
    T.dtype.is_floating_point()
    and T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
    and dim[T, 1] == dim[T, 0]
):
    """**Tier 2.** The sum of the diagonal entries of `A`.
    `numpy.trace`.

    Two MAX launches and no host loop: an `elementwise` gathers the
    diagonal into a vector, then MAX's `ReduceSum` monoid folds it under
    the `rowwise` scaffolder. The gather is the reason it is two rather
    than one -- a diagonal is a strided slice of the flat matrix, and
    masking it inside the fold would cost a lane-index comparison on every
    element instead of touching only the `n` that matter.

    MAX ships no `trace`, so the composition is numax's; the fold is
    MAX's. Reassociated, unlike the `Array` overload's ordered sum.

    Parameters:
        T: The `TensorLike` type of `a`, a square `n x n` floating-point
            matrix with static extents.
        gpu: Run the diagonal gather and the fold on `a`'s device rather
            than the host.

    Args:
        a: The `n x n` matrix.

    Returns:
        The sum of `a`'s `n` diagonal entries, on the host.

    Raises:
        If a device allocation, copy or kernel launch fails.
    """
    comptime n = dim[T, 0]
    var ctx = a.context()
    var diagonal = Static[T.dtype, n](ctx)
    var av = _mut_view(a)
    var dv = diagonal.tile()

    @always_inline
    def gather[w: Int, alignment: Int = 1](coord: Coord) {var av, var dv}:
        var i = coord_to_index_list(coord)[0]
        dv.store[1](Coord(i), av[Coord(i, i)])

    elementwise[simd_width=1, target=_target[gpu]()](gather, Coord(n), ctx)

    var out = Static[T.dtype, 1](ctx)

    @always_inline
    def identity[
        w: Int
    ](tile: SIMD[T.dtype, w], idx: RowCoord[1]) {} -> SIMD[T.dtype, w]:
        return tile

    reduce_all[monoid="sum", gpu=gpu](
        dv, out.tile(), identity, n, Optional(ctx)
    )

    # `tile()` erases the origin, so `diagonal` is not kept alive by `dv`
    # and destruction is ASAP. See `numax.linalg.qr`.
    _ = diagonal^

    return out.to_host()[0]


def norm[
    T: TensorLike,
    ord: Int = NORM_FRO,
    gpu: Bool = False,
](a: T) raises -> Scalar[T.dtype] where (
    is_row_major[T]
    and T.dtype.is_floating_point()
    and (ord == NORM_FRO or ord == 1 or ord == NORM_INF)
    and T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
    and dim[T, 1] == dim[T, 0]
):
    """**Tier 2.** A matrix norm of `A`, over `Tensor`.
    `numpy.linalg.norm(A, ord=...)`.

    `ord` is the `Array` overload's, with the same three values, and each
    is a different composition of MAX's reductions:

    | `ord` | Reduction |
    |---|---|
    | `NORM_FRO` (default) | one `ReduceSum` of squares over the flat matrix |
    | `1` | `sum_axis` down the columns of `abs(A)`, then a maximum |
    | `NORM_INF` | `sum_axis` across the rows of `abs(A)`, then a maximum |

    So the Frobenius norm is a single fused launch -- the square goes in
    `rowwise`'s per-tile transform, exactly as in `nrm2` -- and the two
    induced norms are three: an `elementwise` for the magnitudes, a
    `sum_axis`, and a `max_axis` over the `n` sums. Only the final scalar
    crosses to the host.

    Unrescaled like the `Array` overload, so the Frobenius norm of a matrix
    whose entries approach the square root of `T.dtype`'s overflow threshold
    overflows. The reason differs: there a running maximum would break the
    fixed-iteration invariant, here it would cost a second pass. Scale `A`
    yourself, or take the `1`- or infinity-norm, which cannot overflow this
    way.

    MAX ships no norm of any kind, so the arrangement is numax's.

    Parameters:
        T: The `TensorLike` type of `a`, a row-major square `n x n`
            floating-point matrix with static extents.
        ord: Which norm: `NORM_FRO` (Frobenius), `1` (maximum column sum)
            or `NORM_INF` (maximum row sum).
        gpu: Run the reductions on `a`'s device rather than the host.

    Args:
        a: The `n x n` matrix.

    Returns:
        The requested norm of `a`, on the host.

    Raises:
        If a device allocation, copy or kernel launch fails.
    """
    return _matrix_norm[ord=ord, gpu=gpu](a)


def _matrix_norm[
    T: TensorLike,
    ord: Int = NORM_FRO,
    gpu: Bool = False,
](a: T) raises -> Scalar[T.dtype] where (
    is_row_major[T]
    and T.dtype.is_floating_point()
    and (ord == NORM_FRO or ord == 1 or ord == NORM_INF)
    and T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
    and dim[T, 1] == dim[T, 0]
):
    """Body of the public overload above, under a name a generic caller
    can pick without the prover having to refute the sibling overload."""
    comptime n = dim[T, 0]
    var ctx = a.context()
    var av = _mut_view(a)

    comptime if ord == NORM_FRO:
        var flat: _Flat[T.dtype] = TileTensor(
            av.unsafe_ptr(), row_major(Coord(n * n))
        )
        var out = Static[T.dtype, 1](ctx)

        @always_inline
        def square[
            w: Int
        ](tile: SIMD[T.dtype, w], idx: RowCoord[1]) {} -> SIMD[T.dtype, w]:
            return tile * tile

        reduce_all[monoid="sum", gpu=gpu](
            flat, out.tile(), square, n * n, Optional(ctx)
        )
        return _sqrt(out.to_host()[0])

    var magnitudes = Static[T.dtype, n, n](ctx)
    var mv = magnitudes.tile()

    @always_inline
    def magnitude[w: Int, alignment: Int = 1](coord: Coord) {var av, var mv}:
        mv.store[w](coord, abs(av.load[w](coord)))

    elementwise[simd_width=1, target=_target[gpu]()](
        magnitude, Coord(n, n), ctx
    )

    # Down the columns for the 1-norm, across the rows for the
    # infinity-norm: `sum_axis` collapses the axis it is given. The two
    # calls are written out rather than sharing an `axis` computed from
    # `ord`, because a derived comptime axis has nothing to prove its own
    # bound against.
    var sums = Static[T.dtype, n](ctx)
    comptime if ord == 1:
        sum_axis[axis=0, gpu=gpu](mv, sums.tile(), ctx)
    else:
        sum_axis[axis=1, gpu=gpu](mv, sums.tile(), ctx)

    # `tile()` erases the origin, so `magnitudes` is not kept alive by
    # `mv` and destruction is ASAP. See `numax.linalg.qr`.
    _ = magnitudes^

    var out = Static[T.dtype, 1](ctx)
    max_axis[axis=0, gpu=gpu](sums.tile(), out.tile(), ctx)
    return out.to_host()[0]


def norm[
    T: TensorLike,
    ord: Int = 2,
    gpu: Bool = False,
](a: T) raises -> Scalar[T.dtype] where (
    T.dtype.is_floating_point()
    and (ord == 2 or ord == 1 or ord == NORM_INF or ord == NORM_NEG_INF)
    and T.LayoutType.rank == 1
    and T.LayoutType.all_dims_known
):
    """A vector norm of `a`, over `Tensor`. `numpy.linalg.norm(v, ord=...)`.

    A separate overload from the matrix `norm` above rather than a widened
    one, because `ord` does not mean the same thing on the two ranks --
    `2` is the Euclidean length of a vector and the spectral norm of a
    matrix, and `1` is a sum of magnitudes against a maximum column sum.
    Selecting by rank keeps each set of values meaning one thing:

    | `ord` | This overload computes |
    |---|---|
    | `2` (default) | `sqrt(sum(a**2))`, the Euclidean length |
    | `1` | `sum(abs(a))` |
    | `NORM_INF` | `max(abs(a))` |
    | `NORM_NEG_INF` | `min(abs(a))` |

    Each is a single fused reduction: the square, the magnitude or the
    extremum goes into `rowwise`'s per-tile transform, so nothing makes a
    second pass and only the scalar crosses to the host. `ord == 2` is
    `nrm2` exactly, and a test asserts they agree -- `nrm2` is the BLAS name
    for the same reduction and stays, since a caller reaching for BLAS-1
    should find it there.

    **`numpy`'s `ord=0` is not here**, and would be ambiguous if it were:
    it counts nonzeros rather than measuring anything, and `0` is already
    `NORM_FRO` in this module's vocabulary. `numax.core.sorting.count_nonzero`
    is that operation under a name that says so. The fractional and
    negative-`p` vector norms are out too; they have no use here that
    `ord` in this table does not cover.

    Unrescaled, like the matrix overload: `ord == 2` on a vector whose
    entries approach the square root of `T.dtype`'s overflow threshold
    overflows. Take the `1`- or infinity-norm, which cannot.

    Parameters:
        T: The `TensorLike` type of `a`, a length-`n` floating-point vector
            with a static extent.
        ord: Which norm: `2` (Euclidean), `1` (sum of magnitudes),
            `NORM_INF` (largest magnitude) or `NORM_NEG_INF` (smallest
            magnitude).
        gpu: Run the reduction on `a`'s device rather than the host.

    Args:
        a: The length-`n` vector.

    Returns:
        The requested norm of `a`, on the host.

    Raises:
        If a device allocation, copy or kernel launch fails.
    """
    return _vector_norm[ord=ord, gpu=gpu](a)


def _vector_norm[
    T: TensorLike,
    ord: Int = 2,
    gpu: Bool = False,
](a: T) raises -> Scalar[T.dtype] where (
    T.dtype.is_floating_point()
    and (ord == 2 or ord == 1 or ord == NORM_INF or ord == NORM_NEG_INF)
    and T.LayoutType.rank == 1
    and T.LayoutType.all_dims_known
):
    """Body of the public overload above, under a name a generic caller
    can pick without the prover having to refute the sibling overload."""
    comptime n = dim[T, 0]
    var ctx = a.context()
    var av = _mut_view(a)

    comptime if ord == 2:
        return _nrm2[gpu=gpu](a)
    elif ord == 1:
        return _asum[gpu=gpu](a)
    else:
        # The two extremal norms are a magnitude map and then a fold. There
        # is no fused `max(abs(.))` reduction to reach for -- `max_axis`
        # folds what it is given -- so the magnitudes are materialized once
        # and reduced, which is two launches rather than one.
        var magnitudes = Static[T.dtype, n]._uninitialized(ctx)
        var mv = magnitudes.tile()

        @always_inline
        def take_abs[w: Int, alignment: Int = 1](coord: Coord) {var av, var mv}:
            mv.store[w](coord, abs(av.load[w](coord)))

        elementwise[simd_width=1, target=_target[gpu]()](
            take_abs, Coord(n), ctx
        )
        ctx.synchronize()

        # The fold is MAX's `ReduceMax`/`ReduceMin`, where the magnitudes
        # are, so one scalar comes back rather than the vector.
        comptime monoid = "max" if ord == NORM_INF else "min"
        var best = Static[T.dtype, 1](ctx)

        @always_inline
        def identity[
            w: Int
        ](tile: SIMD[T.dtype, w], idx: RowCoord[1]) {} -> SIMD[T.dtype, w]:
            return tile

        reduce_all[monoid=monoid, gpu=gpu](
            magnitudes.tile(), best.tile(), identity, n, Optional(ctx)
        )
        return best.to_host()[0]


def cond[
    T: TensorLike,
    gpu: Bool = False,
](a: T) raises -> Scalar[T.dtype] where (
    (T.dtype.is_floating_point() and dim[T, 0] >= dim[T, 1] and dim[T, 1] >= 1)
    and T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
):
    """**Tier 2.** The 2-norm condition number, the ratio of the largest
    singular value to the smallest. `numpy.linalg.cond`.

    The number that says how much a solve can amplify input error -- a
    `cond` of `1e12` at `float64` means about four significant digits
    survive. Worth computing before trusting `solve` or `inverse` on a
    matrix of unknown provenance. `svdvals` device-resident, then one
    division.

    A singular matrix returns `inf`, which is what NumPy returns and what
    the division gives. The `Array` tier's `cond` floors the divisor and
    reports a very large finite number instead, because a branchless kernel
    cannot decide to return an infinity; at this tier the decision is free.

    Parameters:
        T: The `TensorLike` type of `a`, an `m x n` floating-point matrix
            with static extents and `m >= n >= 1`.
        gpu: Run the underlying `svdvals` on `a`'s device rather than the
            host.

    Args:
        a: The `m x n` matrix.

    Returns:
        The largest singular value over the smallest, `inf` for a singular
        `a`.

    Raises:
        If a device operation fails, or the `svdvals` iteration does not
        converge (in practice, a NaN or infinity in `a`).
    """
    comptime n = dim[T, 1]
    var s = svdvals[gpu=gpu](a).to_host()
    return s[0] / s[n - 1]


def cond[T: FloatLike, n: Int, sweeps: Int = 12](a: Array[T, n * n]) -> T:
    """The `Array`-tier overload: one problem in registers, generic over
    the `FloatLike` conformer. The algorithm and its bound are documented
    at `numax.linalg._array.misc.cond`.

    Parameters:
        T: The `FloatLike` conformer of the entries.
        n: The matrix order.
        sweeps: The fixed number of one-sided Jacobi sweeps.

    Args:
        a: The `n x n` matrix, row-major.

    Returns:
        The 2-norm condition number, large but finite for a singular `a`.
    """
    return _array_cond[T=T, n=n, sweeps=sweeps](a)


def norm[
    T: FloatLike, n: Int, ord: Int = NORM_FRO
](a: Array[T, n * n]) -> T where ord == NORM_FRO or ord == 1 or ord == NORM_INF:
    """The `Array`-tier overload: one problem in registers, generic over
    the `FloatLike` conformer. The algorithm and its bound are documented
    at `numax.linalg._array.misc.norm`.

    Parameters:
        T: The `FloatLike` conformer of the entries.
        n: The matrix order.
        ord: Which norm: `NORM_FRO` (Frobenius), `1` (maximum column sum)
            or `NORM_INF` (maximum row sum).

    Args:
        a: The `n x n` matrix, row-major.

    Returns:
        The requested norm of `a`.
    """
    return _array_norm[T=T, n=n, ord=ord](a)


def trace[T: FloatLike, n: Int](a: Array[T, n * n]) -> T:
    """The `Array`-tier overload: one problem in registers, generic over
    the `FloatLike` conformer. The algorithm and its bound are documented
    at `numax.linalg._array.misc.trace`.

    Parameters:
        T: The `FloatLike` conformer of the entries.
        n: The matrix order.

    Args:
        a: The `n x n` matrix, row-major.

    Returns:
        The sum of `a`'s `n` diagonal entries.
    """
    return _array_trace[T=T, n=n](a)
