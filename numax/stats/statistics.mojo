"""NumPy-named statistics, composed from `numax.core.functional` and `FloatLike`.

**Tier 2 in shape, both targets in fact, for the reductions.** `mean`,
`variance` and `stddev` fold through MAX's `Welford` monoid over its
`rowwise` scaffolder (`numax.core.rowwise`); `sum`, `prod`, `min` and `max`
-- whole-tensor and along one axis -- fold through `ReduceSum`,
`ReduceProduct`, `ReduceMin` and `ReduceMax`, and `argmax`/`argmin` over the
whole tensor through `ArgMax`/`ArgMin`. All of them take `gpu: Bool = False`
as their last compile-time parameter, are threaded on CPU and tiered on GPU
under `gpu=True`, and never download the input -- only the resulting scalar
or the reduced tensor comes back. A call whose target and whose tensor's
residency disagree runs the pre-0.2 host walk and prints one line on
`stderr` naming the fast spelling, the same policy `numax.core._drive` sets
for the elementwise surface.

`sum` and `prod` are therefore **reassociated**: MAX folds SIMD tiles and
joins partials across threads or lanes, so they differ in the last bits from
the strict left-to-right loops they replaced. `min`, `max`, `argmax` and
`argmin` are order-independent and unchanged.

What stays on a host copy, and says so in its own docstring: `median`,
`mode`, `cumsum` and `cumprod` (a whole slice at once, or a running scan,
rather than a monoid fold), the axis-wise `argmax`/`argmin` (which route to
`nn.argmaxmin`, MAX's only axis-taking entry point), and everything composed
out of those. `numax.core.functional`'s `reduce` and `reduce_axis` remain the
primitives for a fold outside MAX's monoid set.

`docs/parity.md` picks statistics as a genuine `numax` gap with a
selective axis-1 lift: MAX ships no NumPy-named `mean`/`var`/`std`/`median`/
`mode` entry point, but it does ship `argmax`/`argmin` (`nn.argmaxmin`),
which this module routes to directly rather than re-implementing (the
MAX-first check firing first, same shape as `numax.linalg.matmul`'s `Tensor`
overload being MAX's `linalg.matmul`).

What MAX *does* ship, and an earlier revision of this docstring denied, is
the fold underneath: `algorithm.reduce_op`'s `Welford` is an online
mean/variance monoid, and `algorithm.rowwise` drives it on CPU and GPU from
one body. The denial cited `max.algorithm.functional`, a `max.*` path that
does export only `elementwise` -- but the kernel package is the **top-level
`algorithm`** root, the same distinction that puts matmul in `linalg` and not
`max.linalg`. So the entry points here are numax's to name, while the
reduction they sit on is MAX's to provide -- which is now what happens:
`mean`, `variance`, `stddev` and the axis-wise `mean`/`variance_axis` are
`Welford` calls, and numax writes only the shape bookkeeping around them.

Two genuinely different shapes live in this one file, because they answer
two different questions:

- **`Plain`-only, `TileTensor`-based** (`sum`, `prod`, `min`, `max`, `mean`,
  `variance`, `stddev`, `variance_axis`, `median`, `mode`, `argmax`,
  `argmin`, `cumprod`): "what NumPy-shaped
  statistic can I compute over a buffer of raw `dtype` values". These
  compose from MAX's reductions and `numax.core.functional.reduce` the same way
  `numax.core.tensor`'s creation
  routines compose from `TileTensor` -- a thin, `Plain`-only layer, axis 2
  only. `median` selects with `std.builtin.sort.partition` and `mode` sorts
  with the standard library's `sort` -- the fixed-iteration invariant
  restricts what *numax* writes inside a `FloatLike`-generic kernel, not
  what a `Plain`-only orchestration calls out to.
- **`FloatLike`-generic, `List[T]`-based** (`mean`, `variance`, `stddev`,
  `cumsum`): "does calling this at `Compensated` instead of `Plain` recover
  precision a long summation would otherwise lose". These take a
  `List[T]`, not a `TileTensor`, on purpose -- `TileTensor` only ever holds
  raw `dtype` SIMD lanes, and `Compensated`/`Decimal`/`Dual` values have no
  such flat representation to be laid out in one, so an "array of `T`" here
  can only mean a `List` of individually-boxed values. This is the same
  precision motivation `numax.core.compensated`'s own tests already measure
  (`tests/core/test_compensated.mojo`), applied to a running sum instead of a
  single kernel evaluation.

`var` cannot be the public name for the variance function -- `var` is a
reserved keyword that introduces a variable declaration in Mojo, and
`def var(...)` is rejected by the parser outright. Likewise `std` cannot
name the standard-deviation function -- `std` is Mojo's own standard
library package name, always in scope, and `def std(...)` is rejected as
an "invalid redefinition of 'std'". The `FloatLike`-generic variance and
standard deviation are named `variance` and `stddev` here for exactly
these two reasons.

## Axis-wise reductions

`sum`, `prod`, `min`, `max` and `mean` each have a second overload folding
one axis instead of the whole tensor: `sum(a)` is `numpy.sum(a)` and
`sum[axis=k](a)` is `numpy.sum(a, axis=k)`. One name carries both because
the axis form's extra parameter is what tells them apart -- a call naming
no axis cannot reach the folding overload, and a call naming one cannot
reach the whole-tensor overload.

The axis is a compile-time parameter because the result's *rank* depends on it
(`rank - 1`, the reduced axis dropped, matching NumPy's default
`keepdims=False`), and rank is compile-time throughout this library. The
extents are not: the result comes back run-time-shaped, since they are read
from the input rather than named.

`numax.core.functional.reduce_axis` is the same fold one layer down, over a
`TileTensor` a caller allocated the output for, with an arbitrary `combine`
instead of one of MAX's monoids. `sum`, `prod`, `min` and `max` no longer
go through it: they call `numax.core.rowwise`'s `sum_axis`/`prod_axis`/
`min_axis`/`max_axis`, which launch on either target.

**Explicitly out of scope**, matching this module's own gap-only mandate:
sorting, which now lives in `numax.core.sorting` as a tier-2 module (`sort`,
`argsort`, `searchsorted`, `unique`, plus the counting and masking family).
`List.sort()` is still what `median`/`mode` reach for internally; what
changed is that a NumPy caller now has a `numax` name for it too, on the
tier-2 terms `docs/architecture.md` sets out.
"""

from std.math import sqrt as _sqrt
from std.utils.numerics import inf as _inf, nan as _nan, neg_inf as _neg_inf

from std.utils import IndexList

from numax.core.rowwise import RowCoord
from layout import Coord, TileTensor, coord_to_index_list
from layout.layout import row_major, TensorLayout
from numax.core._drive import elementwise
from layout.tile_tensor import DefaultEngine
from max.gpu.host import DeviceContext
from nn.cumsum import cumsum as _nn_cumsum

from ..core.tensorlike import TensorLike, dim, is_row_major
from ..core.tensor import (
    Dynamic,
    Static,
    Tensor,
    _broadcast_gather,
    _scan_device,
    _dyn_shape,
    _dyn_shape_from,
    _same_order,
    _strides_of,
)
from ..core._drive import (
    _check_device,
    _dense,
    _flat,
    _flat_out,
    _flat_unchecked,
    _notice,
    _require_contiguous,
)
from ..core.logic import equal
from ..core.sorting import any_nonzero, argsort, take
from ..core.ops import (
    multiply as _multiply,
    power as _power,
    subtract as _subtract,
)
from ..core.numeric import FloatLike
from ..core.rowwise import (
    argmax_all,
    argmin_all,
    argn_rows,
    max_axis,
    mean_variance_axis,
    min_axis,
    prod_axis,
    reduce_all,
    sum_axis,
)
from .quantiles import _quantiles_device, _select_pair


@always_inline
def _target[gpu: Bool]() -> StaticString:
    """`rowwise`'s target string for numax's `gpu: Bool` parameter."""
    return "gpu" if gpu else "cpu"


def _axis_dst[
    T: TensorLike, axis: Int
](xs: T) raises -> Dynamic[T.dtype, T.LayoutType.rank - 1] where (
    axis >= 0 and axis < T.LayoutType.rank and T.LayoutType.rank > 1
):
    """A destination shaped like `xs` with `axis` dropped.

    Run-time-shaped because the surviving extents are read from the input
    rather than named, which is what `Dynamic` is for.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    comptime rank = LayoutType.rank
    var extents = List[Int](capacity=rank - 1)
    for d in range(rank):
        if d != axis:
            extents.append(xs.dim_at(d))
    return Dynamic[dtype, rank - 1](
        row_major(_dyn_shape_from[rank - 1](extents)), xs.context()
    )


def _host_fold_axis[
    T: TensorLike,
    axis: Int,
    combine: def(SIMD[T.dtype, 1], SIMD[T.dtype, 1]) thin -> SIMD[T.dtype, 1],
](xs: T, init: Scalar[T.dtype]) raises -> Dynamic[
    T.dtype, T.LayoutType.rank - 1
] where (axis >= 0 and axis < T.LayoutType.rank and T.LayoutType.rank > 1):
    """Fold `xs` along `axis` with `combine` on the host, dropping that axis.

    The retained fallback: what the axis reductions did before they routed
    through `numax.core.rowwise`, kept verbatim so a host/device mismatch
    answers with the old walk rather than a second implementation of it.

    A row-major tensor splits around any axis into `outer` (the extents
    before it, multiplied), `length` (the axis), and `inner` (the extents
    after it), so element `(o, k, i)` is at flat index `(o*length +
    k)*inner + i` and one flat walk covers every rank and axis.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    comptime rank = LayoutType.rank
    var length = xs.dim_at(axis)
    var outer = 1
    for d in range(axis):
        outer *= xs.dim_at(d)
    var inner = 1
    for d in range(axis + 1, rank):
        inner *= xs.dim_at(d)

    var values = xs.to_host()
    var out = List[Scalar[dtype]](capacity=outer * inner)
    for o in range(outer):
        for i in range(inner):
            var acc = init
            for k in range(length):
                acc = combine(acc, values[(o * length + k) * inner + i])
            out.append(acc)

    var result = _axis_dst[axis=axis](xs)
    result.copy_from_host(out)
    return result^


def _edge[dtype: DType, largest: Bool]() -> Scalar[dtype]:
    """The identity MAX's `ReduceMax` (`largest`) or `ReduceMin` starts
    from: the most negative or the largest finite value, not an infinity."""
    comptime if largest:
        return Scalar[dtype].MIN_FINITE
    else:
        return Scalar[dtype].MAX_FINITE


def _infinity[dtype: DType, largest: Bool]() -> Scalar[dtype]:
    """What a maximum of nothing but `-inf` (or a minimum of nothing but
    `+inf`) is: that infinity."""
    comptime if largest:
        return _neg_inf[dtype]()
    else:
        return _inf[dtype]()


def _restore_infinity[
    T: TensorLike, largest: Bool, gpu: Bool
](xs: T, r: Scalar[T.dtype]) raises -> Scalar[T.dtype] where (
    is_row_major[T] and T.dtype.is_floating_point()
):
    """`r`, the monoid's whole-tensor answer, with the edge case put right.

    `ReduceMax` starts from `min_finite`, so a tensor of nothing but `-inf`
    folds to `-1.797e308` where NumPy says `-inf` (and `ReduceMin` the same
    way up). The answer can only be the edge when every element is at or
    beyond it, so only then is one count taken: if the edge value itself
    is absent, every element was the infinity.
    """
    comptime dtype = T.dtype
    if r != _edge[dtype, largest]() or xs.size() == 0:
        return r
    if any_nonzero[gpu=gpu](equal[gpu=gpu](xs, _edge[dtype, largest]())):
        return r
    return _infinity[dtype, largest]()


def _restore_infinity_axis[
    T: TensorLike, //, axis: Int, largest: Bool, gpu: Bool
](
    xs: T, mut out: Dynamic[T.dtype, T.LayoutType.rank - 1]
) raises where T.dtype.is_floating_point():
    """`_restore_infinity` for an axis reduction already written to `out`.

    One launch over `out`, one lane per slot: a slot that is not at the
    edge returns at once, and one that is scans its own slice for the edge
    value itself and writes the infinity where it is absent. So the usual
    cost is one read per output element.
    """
    comptime dtype = T.dtype
    var edge = _edge[dtype, largest]()
    var split = _axis_split[axis=axis](xs)
    var length = split[1]
    var inner = split[2]
    var src = _flat_unchecked(xs)
    var dst = _flat_out(out)
    var fill = _infinity[dtype, largest]()

    @always_inline
    def mend[
        width: Int, alignment: Int = 1
    ](coord: Coord) {
        var src, var dst, var length, var inner, var edge, var fill
    }:
        var j = coord_to_index_list(coord)[0]
        if dst[coord][0] != edge:
            return
        var o = j // inner
        var i = j % inner
        for k in range(length):
            if src[Coord((o * length + k) * inner + i)][0] == edge:
                return
        dst.store[1](coord, SIMD[dtype, 1](fill))

    elementwise[simd_width=1, target=_target[gpu]()](
        mend, Coord(out.size()), xs.context()
    )
    xs.context().synchronize()


def _add[dtype: DType](a: Scalar[dtype], b: Scalar[dtype]) -> Scalar[dtype]:
    return a + b


def _mul[dtype: DType](a: Scalar[dtype], b: Scalar[dtype]) -> Scalar[dtype]:
    return a * b


def _smaller[dtype: DType](a: Scalar[dtype], b: Scalar[dtype]) -> Scalar[dtype]:
    return a if a < b else b


def _larger[dtype: DType](a: Scalar[dtype], b: Scalar[dtype]) -> Scalar[dtype]:
    return a if a > b else b


comptime _KeptRank[rank: Int, keepdims: Bool] = rank if keepdims else rank - 1
"""The rank an axis reduction of a rank-`rank` tensor returns: one less, or
the same with the reduced axis kept at extent 1 under `keepdims`."""


def _kept[
    D: TensorLike & Movable & Deinitable,
    //,
    rank: Int,
    axis: Int,
    keepdims: Bool,
](var out: D) raises -> Dynamic[D.dtype, rank]:
    """`out`, an axis reduction's result, as the rank-`rank` tensor the
    caller returns: unchanged, or with the reduced axis put back at extent
    1 when `keepdims` asks for it -- NumPy's `keepdims=True`. The result is
    small (one element per slice), and putting the axis back is one
    device-to-device copy."""
    comptime in_rank = D.LayoutType.rank
    comptime if keepdims:
        var extents = List[Int](capacity=in_rank + 1)
        for d in range(in_rank + 1):
            if d < axis:
                extents.append(out.dim_at(d))
            elif d == axis:
                extents.append(1)
            else:
                extents.append(out.dim_at(d - 1))
        return rebind_var[Dynamic[D.dtype, rank]](
            _same_order(out, row_major(_dyn_shape_from[in_rank + 1](extents)))
        )
    else:
        return rebind_var[Dynamic[D.dtype, rank]](out^)


def sum[
    T: TensorLike, axis: Int, keepdims: Bool = False, gpu: Bool = False
](xs: T) raises -> Dynamic[
    T.dtype, _KeptRank[T.LayoutType.rank, keepdims]
] where (
    is_row_major[T]
    and T.dtype.is_floating_point()
    and axis >= 0
    and axis < T.LayoutType.rank
    and T.LayoutType.rank > 1
    and TileTensor[
        T.dtype,
        T.LayoutType,
        MutAnyOrigin,
        Engine=DefaultEngine[element_width=1],
    ].is_row_major
):
    """`xs` summed along `axis`. `numpy.sum(a, axis=k)`.

    MAX's `ReduceSum` monoid over its `rowwise` scaffolder
    (`numax.core.rowwise.sum_axis`), so it is threaded on CPU, tiered on
    GPU under `gpu=True`, and never downloads `xs`. The sum is
    reassociated, so it differs in the last bits from the host walk this
    replaced.

    `keepdims=True` keeps the reduced axis at extent 1, as NumPy's
    `keepdims` does, so the result broadcasts against `xs`.
    """
    comptime dtype = T.dtype
    if not _check_device[gpu=gpu](xs):
        _notice[gpu]("sum")
        return _kept[_KeptRank[T.LayoutType.rank, keepdims], axis, keepdims](
            _host_fold_axis[axis=axis, combine=_add[dtype]](xs, 0)
        )
    var out = _axis_dst[axis=axis](xs)
    sum_axis[dtype, _, _, axis=axis, gpu=gpu](
        _dense(xs), out.tile(), Optional(xs.context())
    )
    return _kept[_KeptRank[T.LayoutType.rank, keepdims], axis, keepdims](out^)


def prod[
    T: TensorLike, axis: Int, keepdims: Bool = False, gpu: Bool = False
](xs: T) raises -> Dynamic[
    T.dtype, _KeptRank[T.LayoutType.rank, keepdims]
] where (
    T.dtype.is_floating_point()
    and axis >= 0
    and axis < T.LayoutType.rank
    and T.LayoutType.rank > 1
    and TileTensor[
        T.dtype,
        T.LayoutType,
        MutAnyOrigin,
        Engine=DefaultEngine[element_width=1],
    ].is_row_major
):
    """`xs` multiplied along `axis`. `numpy.prod(a, axis=k)`.

    MAX's `ReduceProduct` monoid, `sum`'s sibling, and reassociated for
    the same reason.

    `keepdims=True` keeps the reduced axis at extent 1, as NumPy's
    `keepdims` does, so the result broadcasts against `xs`.
    """
    comptime dtype = T.dtype
    if not _check_device[gpu=gpu](xs):
        _notice[gpu]("prod")
        return _kept[_KeptRank[T.LayoutType.rank, keepdims], axis, keepdims](
            _host_fold_axis[axis=axis, combine=_mul[dtype]](xs, 1)
        )
    var out = _axis_dst[axis=axis](xs)
    prod_axis[dtype, _, _, axis=axis, gpu=gpu](
        _dense(xs), out.tile(), Optional(xs.context())
    )
    return _kept[_KeptRank[T.LayoutType.rank, keepdims], axis, keepdims](out^)


def min[
    T: TensorLike, axis: Int, keepdims: Bool = False, gpu: Bool = False
](xs: T) raises -> Dynamic[
    T.dtype, _KeptRank[T.LayoutType.rank, keepdims]
] where (
    T.dtype.is_floating_point()
    and axis >= 0
    and axis < T.LayoutType.rank
    and T.LayoutType.rank > 1
    and TileTensor[
        T.dtype,
        T.LayoutType,
        MutAnyOrigin,
        Engine=DefaultEngine[element_width=1],
    ].is_row_major
):
    """The smallest element along `axis`. `numpy.min(a, axis=k)`.

    MAX's `ReduceMin` monoid, exact whatever order it folds in. Its
    identity is the largest finite value rather than infinity, so a slice
    of nothing but `+inf` would come back finite; `_restore_infinity_axis`
    puts that right in one launch over the result, scanning only the
    slices whose slot came back at the edge.

    `keepdims=True` keeps the reduced axis at extent 1, as NumPy's
    `keepdims` does, so the result broadcasts against `xs`.
    """
    comptime dtype = T.dtype
    if not _check_device[gpu=gpu](xs):
        _notice[gpu]("min")
        return _kept[_KeptRank[T.LayoutType.rank, keepdims], axis, keepdims](
            _host_fold_axis[axis=axis, combine=_smaller[dtype]](
                xs, _inf[dtype]()
            )
        )
    var out = _axis_dst[axis=axis](xs)
    min_axis[dtype, _, _, axis=axis, gpu=gpu](
        _dense(xs), out.tile(), Optional(xs.context())
    )
    _restore_infinity_axis[axis=axis, largest=False, gpu=gpu](xs, out)
    return _kept[_KeptRank[T.LayoutType.rank, keepdims], axis, keepdims](out^)


def max[
    T: TensorLike, axis: Int, keepdims: Bool = False, gpu: Bool = False
](xs: T) raises -> Dynamic[
    T.dtype, _KeptRank[T.LayoutType.rank, keepdims]
] where (
    T.dtype.is_floating_point()
    and axis >= 0
    and axis < T.LayoutType.rank
    and T.LayoutType.rank > 1
    and TileTensor[
        T.dtype,
        T.LayoutType,
        MutAnyOrigin,
        Engine=DefaultEngine[element_width=1],
    ].is_row_major
):
    """The largest element along `axis`. `numpy.max(a, axis=k)`. MAX's
    `ReduceMax` monoid, `min`'s mirror and exact for the same reason, with
    the same repair for a slice of nothing but `-inf`.

    `keepdims=True` keeps the reduced axis at extent 1, as NumPy's
    `keepdims` does, so the result broadcasts against `xs`.
    """
    comptime dtype = T.dtype
    if not _check_device[gpu=gpu](xs):
        _notice[gpu]("max")
        return _kept[_KeptRank[T.LayoutType.rank, keepdims], axis, keepdims](
            _host_fold_axis[axis=axis, combine=_larger[dtype]](
                xs, _neg_inf[dtype]()
            )
        )
    var out = _axis_dst[axis=axis](xs)
    max_axis[dtype, _, _, axis=axis, gpu=gpu](
        _dense(xs), out.tile(), Optional(xs.context())
    )
    _restore_infinity_axis[axis=axis, largest=True, gpu=gpu](xs, out)
    return _kept[_KeptRank[T.LayoutType.rank, keepdims], axis, keepdims](out^)


def mean[
    T: TensorLike, axis: Int, keepdims: Bool = False, gpu: Bool = False
](xs: T) raises -> Dynamic[
    T.dtype, _KeptRank[T.LayoutType.rank, keepdims]
] where (
    T.dtype.is_floating_point()
    and axis >= 0
    and axis < T.LayoutType.rank
    and T.LayoutType.rank > 1
    and TileTensor[
        T.dtype,
        T.LayoutType,
        MutAnyOrigin,
        Engine=DefaultEngine[element_width=1],
    ].is_row_major
):
    """The arithmetic mean along `axis`. `numpy.mean(a, axis=k)`.

    MAX's `Welford` monoid, as the whole-tensor `mean` above. The variance
    the monoid also produces is discarded here; `variance_axis` returns
    both from the one traversal for a caller that wants them together.

    Parameters:
        T: The tensor type of `xs`; its `dtype` must be floating point.
        axis: The axis to reduce, in `[0, rank)`; it is dropped from the result.
        keepdims: Keep the reduced axis at extent 1, NumPy's `keepdims=True`,
            so the result broadcasts against `xs`.
        gpu: Whether to fold on `xs`'s device; the Welford reduction
            runs wherever `xs` lives, so `gpu=True` needs a device `xs`.

    Args:
        xs: The input tensor.

    Returns:
        A run-time-shaped tensor of rank `rank - 1` holding each slice's mean.

    Raises:
        If a device allocation, launch or copy fails.
    """
    var means = _axis_dst[axis=axis](xs)
    var variances = _axis_dst[axis=axis](xs)
    _welford_axis[axis=axis, gpu=gpu](xs, means, variances, 0)
    return _kept[_KeptRank[T.LayoutType.rank, keepdims], axis, keepdims](means^)


def variance_axis[
    T: TensorLike, axis: Int, gpu: Bool = False
](xs: T, ddof: Int = 0) raises -> Tuple[
    Dynamic[T.dtype, T.LayoutType.rank - 1],
    Dynamic[T.dtype, T.LayoutType.rank - 1],
] where (
    is_row_major[T]
    and T.dtype.is_floating_point()
    and axis >= 0
    and axis < T.LayoutType.rank
    and T.LayoutType.rank > 1
    and TileTensor[
        T.dtype,
        T.LayoutType,
        MutAnyOrigin,
        Engine=DefaultEngine[element_width=1],
    ].is_row_major
):
    """`(mean, variance)` along `axis`, from one traversal.

    `numpy.mean(a, axis=k)` and `numpy.var(a, axis=k, ddof=ddof)` at once.
    Named for the variance rather than the mean because `mean[axis=k]`
    already exists and a caller reaching for both is reaching for this one;
    MAX's `Welford` computes both regardless, so returning only one would
    mean reducing twice to get the other.
    """
    var means = _axis_dst[axis=axis](xs)
    var variances = _axis_dst[axis=axis](xs)
    _welford_axis[axis=axis, gpu=gpu](xs, means, variances, ddof)
    return (means^, variances^)


def _welford_axis[
    T: TensorLike, axis: Int, gpu: Bool
](
    xs: T,
    mut means: Dynamic[T.dtype, T.LayoutType.rank - 1],
    mut variances: Dynamic[T.dtype, T.LayoutType.rank - 1],
    ddof: Int,
) raises where (
    T.dtype.is_floating_point()
    and axis >= 0
    and axis < T.LayoutType.rank
    and T.LayoutType.rank > 1
    and TileTensor[
        T.dtype,
        T.LayoutType,
        MutAnyOrigin,
        Engine=DefaultEngine[element_width=1],
    ].is_row_major
):
    """Fill `means` and `variances` along `axis` from one traversal.

    Both destinations are arguments rather than return values so that
    `mean` can discard one without the caller-visible tuple a returned
    pair would need -- a `Dynamic` is not copyable, so moving one out of a
    tuple is more ceremony than passing two in.
    """
    comptime dtype = T.dtype
    mean_variance_axis[dtype, _, _, axis=axis, gpu=gpu](
        xs.tile(), means.tile(), variances.tile(), ddof, Optional(xs.context())
    )


def _reduce_whole[
    T: TensorLike, monoid: StaticString, gpu: Bool
](xs: T) raises -> Scalar[T.dtype] where is_row_major[T]:
    """`xs` folded to one value under MAX's `monoid`, where it lives.

    The whole tensor is one row: `numax.core._drive._flat` builds the rank-1
    view over its buffer and `numax.core.rowwise.reduce_all` folds along
    axis 0. Only the resulting scalar comes back, so a device-resident `xs`
    stays where it is -- the same shape `_welford` already had for the mean.
    """
    comptime dtype = T.dtype
    var ctx = xs.context()
    var out = Static[dtype, 1](ctx)

    @always_inline
    def identity[
        w: Int
    ](tile: SIMD[dtype, w], idx: RowCoord[1]) {} -> SIMD[dtype, w]:
        return tile

    reduce_all[monoid=monoid, gpu=gpu](
        _flat(xs), out.tile(), identity, xs.size(), Optional(ctx)
    )
    return out.to_host()[0]


def sum[
    T: TensorLike, gpu: Bool = False
](xs: T) raises -> SIMD[T.dtype, 1] where (
    is_row_major[T] and T.dtype.is_floating_point()
):
    """The sum of every element of `xs`. `numpy.sum(a)`.

    MAX's `ReduceSum` monoid over its `rowwise` scaffolder, so this is
    threaded on CPU, tiered on GPU under `gpu=True`, and never downloads
    `xs`. The sum is reassociated -- MAX folds SIMD tiles and joins
    partials -- so it differs in the last bits from the strict
    left-to-right host loop this replaced, and from
    `numax.core.functional.reduce[add_combine]`.
    """
    comptime dtype = T.dtype
    if not _check_device[gpu=gpu](xs):
        _notice[gpu]("sum")
        var n = xs.size()
        var values = xs.to_host()
        var acc = Scalar[dtype](0)
        for i in range(n):
            acc += values[i]
        return acc
    return _reduce_whole[monoid="sum", gpu=gpu](xs)


def prod[
    T: TensorLike, gpu: Bool = False
](xs: T) raises -> SIMD[T.dtype, 1] where (
    is_row_major[T] and T.dtype.is_floating_point()
):
    """The product of every element of `xs`. `numpy.prod(a)`. MAX's
    `ReduceProduct` monoid, `sum`'s sibling and reassociated with it."""
    comptime dtype = T.dtype
    if not _check_device[gpu=gpu](xs):
        _notice[gpu]("prod")
        var n = xs.size()
        var values = xs.to_host()
        var acc = Scalar[dtype](1)
        for i in range(n):
            acc *= values[i]
        return acc
    return _reduce_whole[monoid="prod", gpu=gpu](xs)


def min[
    T: TensorLike, gpu: Bool = False
](xs: T) raises -> SIMD[T.dtype, 1] where (
    is_row_major[T] and T.dtype.is_floating_point()
):
    """The smallest element of `xs`. `numpy.min(a)`, through MAX's
    `ReduceMin` monoid; exact whatever order it folds in. `xs` must have at
    least one element. The monoid starts from the largest finite value, so
    an answer at that edge costs one count to tell it from an all-`+inf`
    input (`_restore_infinity`)."""
    if not _check_device[gpu=gpu](xs):
        _notice[gpu]("min")
        var n = xs.size()
        var values = xs.to_host()
        var best = values[0]
        for i in range(1, n):
            if values[i] < best:
                best = values[i]
        return best
    return _restore_infinity[largest=False, gpu=gpu](
        xs, _reduce_whole[monoid="min", gpu=gpu](xs)
    )


def max[
    T: TensorLike, gpu: Bool = False
](xs: T) raises -> SIMD[T.dtype, 1] where (
    is_row_major[T] and T.dtype.is_floating_point()
):
    """The largest element of `xs`. `numpy.max(a)`, `min`'s mirror through
    `ReduceMax`, with the same repair for an all-`-inf` input. `xs` must
    have at least one element."""
    if not _check_device[gpu=gpu](xs):
        _notice[gpu]("max")
        var n = xs.size()
        var values = xs.to_host()
        var best = values[0]
        for i in range(1, n):
            if values[i] > best:
                best = values[i]
        return best
    return _restore_infinity[largest=True, gpu=gpu](
        xs, _reduce_whole[monoid="max", gpu=gpu](xs)
    )


def _welford[
    T: TensorLike, gpu: Bool
](xs: T, ddof: Int) raises -> Tuple[
    Scalar[T.dtype], Scalar[T.dtype]
] where T.dtype.is_floating_point():
    """`(mean, variance)` of every element of `xs`, in one traversal.

    The whole tensor is one row: a rank-1 view over its buffer reduced
    along axis 0. Only the two resulting scalars come back to the host, so
    a device-resident `xs` stays where it is instead of being downloaded.
    """
    comptime dtype = T.dtype
    var ctx = xs.context()
    var n = xs.size()
    var flat = TileTensor(
        xs.tile().ptr.unsafe_origin_cast[ImmAnyOrigin](), row_major(Coord(n))
    )
    var mean_out = Static[dtype, 1](ctx)
    var var_out = Static[dtype, 1](ctx)
    mean_variance_axis[dtype, _, _, axis=0, gpu=gpu](
        flat, mean_out.tile(), var_out.tile(), ddof, Optional(ctx)
    )
    return (mean_out.to_host()[0], var_out.to_host()[0])


def mean[
    T: TensorLike, gpu: Bool = False
](xs: T) raises -> SIMD[T.dtype, 1] where T.dtype.is_floating_point():
    """The arithmetic mean of `xs`.

    MAX's `Welford` monoid over its `rowwise` scaffolder, so this is
    threaded on CPU, tiered on GPU, and never downloads `xs` -- only the
    resulting scalar crosses back. `gpu=True` requires `xs` to have been
    allocated on an accelerator context.

    `Plain`-only: a mean is a single scalar with no derivative to
    propagate through the division by a plain `Int` count, so there is no
    axis-1 win here the way there is for `variance`/`stddev`/`cumsum`.

    Parameters:
        T: The tensor type of `xs`; its `dtype` must be floating point.
        gpu: Whether to fold on `xs`'s device; the Welford reduction
            runs wherever `xs` lives, so `gpu=True` needs a device `xs`.

    Args:
        xs: The input tensor.

    Returns:
        The mean of every element of `xs`.

    Raises:
        If a device allocation, launch or copy fails.
    """
    var pair = _welford[gpu=gpu](xs, 0)
    return pair[0]


def _median_of[
    dtype: DType
](var values: List[Scalar[dtype]]) -> Scalar[
    dtype
] where dtype.is_floating_point():
    """The median of `values`, by selection, permuting them in place.

    Shared by the whole-tensor `median` and the axis one, so the even-count
    convention is decided once. `numax.stats.quantiles._select_pair` is the
    quickselect underneath -- one `O(n)` pass for the one or two middle
    order statistics, where this used to sort all `n`.
    """
    var n = len(values)
    if n == 0:
        return _nan[dtype]()
    if n % 2 == 1:
        var middle = _select_pair(values, n // 2, n // 2)
        return middle[0]
    var pair = _select_pair(values, n // 2 - 1, n // 2)
    return (pair[0] + pair[1]) / Scalar[dtype](2)


def _mode_of[
    dtype: DType
](var values: List[Scalar[dtype]]) -> Scalar[
    dtype
] where dtype.is_floating_point():
    """The most frequent value in `values`, smallest among ties, sorting
    them in place. Shared by the whole-tensor `mode` and the axis one."""
    var n = len(values)
    sort(values)
    var best_value = values[0]
    var best_count = 1
    var run_value = values[0]
    var run_count = 1
    for i in range(1, n):
        if values[i] == run_value:
            run_count += 1
        else:
            run_value = values[i]
            run_count = 1
        if run_count > best_count:
            best_count = run_count
            best_value = run_value
    return best_value


def _axis_split[T: TensorLike, axis: Int](xs: T) raises -> Tuple[Int, Int, Int]:
    """`xs` split around `axis` into `(outer, length, inner)`.

    The same decomposition `_fold_axis` walks -- element `(o, k, i)` sits at
    flat index `(o * length + k) * inner + i` -- for the reductions that
    need a whole slice at a time rather than a running accumulator.
    """
    comptime LayoutType = T.LayoutType
    var length = xs.dim_at(axis)
    var outer = 1
    for d in range(axis):
        outer *= xs.dim_at(d)
    var inner = 1
    for d in range(axis + 1, LayoutType.rank):
        inner *= xs.dim_at(d)
    return (outer, length, inner)


def _axis_extents[T: TensorLike, axis: Int](xs: T) raises -> List[Int]:
    """`xs`'s extents with `axis` dropped -- the shape an axis reduction
    returns, matching NumPy's default of no `keepdims`."""
    comptime LayoutType = T.LayoutType
    var out = List[Int](capacity=LayoutType.rank - 1)
    for d in range(LayoutType.rank):
        if d != axis:
            out.append(xs.dim_at(d))
    return out^


def median[
    T: TensorLike, gpu: Bool = False
](xs: T) raises -> SIMD[T.dtype, 1] where T.dtype.is_floating_point():
    """The median of `xs` -- the average of the two middle elements when
    `xs` has an even count, matching NumPy's default.

    A median is an order statistic, not a monoid fold. On the host it does
    not sort -- one `O(n)` quickselect puts the one or two middle elements
    in place (`numax.stats.quantiles`) and the rest stay unordered. At
    `gpu=True` it is the device `quantile` at `1/2`: a device sort and a
    two-element gather, so only the middle pair comes back. There a NaN
    anywhere makes the median NaN, as NumPy has it; the host selection
    does not look for one.

    Parameters:
        T: The tensor type of `xs`; its `dtype` must be floating point.
        gpu: Whether to run on `xs`'s device; a residency mismatch falls
            back to the host walk with a notice on `stderr`.

    Args:
        xs: The input tensor.

    Returns:
        The median of every element of `xs`; NaN when `xs` is empty.

    Raises:
        If a device allocation, launch or copy fails, or on a
        residency mismatch under the `"raise"` fallback policy.
    """
    if _check_device[T, gpu](xs):
        comptime if gpu:
            return _quantiles_device(xs, [0.5], "linear", False, True)[0]
    else:
        _notice[gpu]("median")
    return _median_of(xs.to_host())


comptime _ROW_KEY_LIMIT = 1 << 24
"""The most slices `_grouped_sorted_device` can order: its row keys are
`float32`, exact up to `2^24`."""


def _grouped_sorted_device[
    T: TensorLike
](xs: T, length: Int, inner: Int) raises -> Dynamic[
    T.dtype, 1
] where T.dtype.is_floating_point():
    """Every slice of `xs` along an axis of `length`, `inner` elements
    apart, sorted and laid end to end: slice `r = o * inner + i` occupies
    `[r * length, (r + 1) * length)`, ascending.

    Two stable device sorts and no data movement to the host: `argsort`
    by value, then a stable `argsort` of the permuted elements' slice
    numbers (a `float32` key, exact below `_ROW_KEY_LIMIT` slices), which
    groups the slices while keeping each one in value order, and one
    gather. A single slice skips the second sort.
    """
    comptime dtype = T.dtype
    var ctx = xs.context()
    var n = xs.size()
    var flat = _same_order(xs, row_major(_dyn_shape[1](n)))
    var order = argsort[gpu=True](flat)
    if n == length:
        return take[axis=0, gpu=True](flat, order)
    var keys = Dynamic[DType.float32, 1]._uninitialized(
        ctx, row_major(_dyn_shape[1](n))
    )
    var ov = _flat_unchecked(order)
    var kv = _flat_out(keys)
    var span = length * inner

    @always_inline
    def slice_of[
        width: Int, alignment: Int = 1
    ](coord: Coord) {var ov, var kv, var span, var inner}:
        var f = Int(ov[coord][0])
        kv.store[1](coord, Float32((f // span) * inner + f % inner))

    elementwise[simd_width=1, target="gpu"](slice_of, Coord(n), ctx)
    var regroup = argsort[gpu=True](keys)
    var out = Dynamic[dtype, 1]._uninitialized(ctx, row_major(_dyn_shape[1](n)))
    var fv = _flat_unchecked(flat)
    var rv = _flat_unchecked(regroup)
    var dv = _flat_out(out)

    @always_inline
    def gather[
        width: Int, alignment: Int = 1
    ](coord: Coord) {var fv, var ov, var rv, var dv}:
        var j = Int(rv[coord][0])
        dv.store[1](coord, fv[Coord(Int(ov[Coord(j)][0]))][0])

    elementwise[simd_width=1, target="gpu"](gather, Coord(n), ctx)
    ctx.synchronize()
    return out^


def _slice_modes_device[
    dtype: DType
](grouped: Dynamic[dtype, 1], rows: Int, length: Int) raises -> Dynamic[
    dtype, 1
]:
    """The mode of each sorted slice of `grouped` (as
    `_grouped_sorted_device` lays them out), smallest among ties.

    One launch gives every position the key `count * (length + 1) +
    (length - start)` of its run of equal values -- `count` the run's
    length, `start` its first position in the slice, both by binary
    search within the slice -- so the largest key in a slice is its
    longest run, and among equally long runs the earliest, which is the
    smallest value. A device `max_axis` over the `rows x length` keys and
    one gather finish.
    """
    var ctx = grouped.context()
    var keys = Dynamic[DType.int64, 2]._uninitialized(
        ctx, row_major(_dyn_shape[2](rows, length))
    )
    var gv = _flat_unchecked(grouped)
    var kv = _flat_out(keys)

    @always_inline
    def run[
        width: Int, alignment: Int = 1
    ](coord: Coord) {var gv, var kv, var length}:
        var f = coord_to_index_list(coord)[0]
        var base = (f // length) * length
        var value = gv[coord][0]
        var lo = base
        var hi = f
        while lo < hi:
            var mid = (lo + hi) // 2
            if gv[Coord(mid)][0] < value:
                lo = mid + 1
            else:
                hi = mid
        var first = lo
        lo = f
        hi = base + length
        while lo < hi:
            var mid = (lo + hi) // 2
            if gv[Coord(mid)][0] <= value:
                lo = mid + 1
            else:
                hi = mid
        kv.store[1](
            coord,
            Int64(lo - first) * Int64(length + 1)
            + Int64(length - (first - base)),
        )

    elementwise[simd_width=1, target="gpu"](run, Coord(rows * length), ctx)
    var best = Dynamic[DType.int64, 1]._uninitialized(
        ctx, row_major(_dyn_shape[1](rows))
    )
    max_axis[axis=1, gpu=True](keys.tile(), best.tile(), ctx)
    var out = Dynamic[dtype, 1]._uninitialized(
        ctx, row_major(_dyn_shape[1](rows))
    )
    var bv = _flat_unchecked(best)
    var dv = _flat_out(out)

    @always_inline
    def pick[
        width: Int, alignment: Int = 1
    ](coord: Coord) {var gv, var bv, var dv, var length}:
        var r = coord_to_index_list(coord)[0]
        var start = length - Int(bv[coord][0] % Int64(length + 1))
        dv.store[1](coord, gv[Coord(r * length + start)][0])

    elementwise[simd_width=1, target="gpu"](pick, Coord(rows), ctx)
    ctx.synchronize()
    return out^


def median[
    T: TensorLike, axis: Int, keepdims: Bool = False, gpu: Bool = False
](xs: T) raises -> Dynamic[
    T.dtype, _KeptRank[T.LayoutType.rank, keepdims]
] where (
    is_row_major[T]
    and T.dtype.is_floating_point()
    and axis >= 0
    and axis < T.LayoutType.rank
    and T.LayoutType.rank > 1
):
    """`xs` reduced to its median along `axis`. `numpy.median(a, axis=k)`.

    A median is not a fold -- it is an order statistic of the whole slice
    -- so on the host this gathers each slice and selects rather than
    folding through a monoid the way `sum[axis=k]` does. At `gpu=True`,
    with `xs` on a device, every slice is sorted there at once
    (`_grouped_sorted_device`) and one launch reads each slice's middle
    pair; only the result stays, on the device. The even-count convention
    is `_median_of`'s, the same one the whole-tensor overload uses. More
    than `2^24` slices, or empty ones, take the host path; so does a
    residency mismatch, with the `_drive` notice.

    Parameters:
        T: The tensor type of `xs`; its `dtype` must be floating point.
        axis: The axis to reduce, in `[0, rank)`; it is dropped from the result.
        keepdims: Keep the reduced axis at extent 1, NumPy's `keepdims=True`,
            so the result broadcasts against `xs`.
        gpu: Whether to run on `xs`'s device; a residency mismatch falls
            back to the host walk with a notice on `stderr`.

    Args:
        xs: The input tensor; it must be row-major.

    Returns:
        A run-time-shaped tensor of rank `rank - 1` holding each slice's median,
        resident where `xs` is.

    Raises:
        If a device allocation, launch or copy fails, or on a
        residency mismatch under the `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    var split = _axis_split[axis=axis](xs)
    var outer = split[0]
    var length = split[1]
    var inner = split[2]
    var rows = outer * inner
    if _check_device[T, gpu](xs):
        comptime if gpu:
            if length > 0 and rows > 0 and rows <= _ROW_KEY_LIMIT:
                var grouped = _grouped_sorted_device(xs, length, inner)
                var out = Dynamic[dtype, LayoutType.rank - 1]._uninitialized(
                    xs.context(),
                    row_major(
                        _dyn_shape_from[LayoutType.rank - 1](
                            _axis_extents[axis=axis](xs)
                        )
                    ),
                )
                var gv = _flat_unchecked(grouped)
                var dv = _flat_out(out)

                @always_inline
                def middle[
                    width: Int, alignment: Int = 1
                ](coord: Coord) {var gv, var dv, var length}:
                    var base = coord_to_index_list(coord)[0] * length
                    var half = length // 2
                    var value: Scalar[dtype]
                    if length % 2 == 1:
                        value = gv[Coord(base + half)][0]
                    else:
                        value = (
                            gv[Coord(base + half - 1)][0]
                            + gv[Coord(base + half)][0]
                        ) / Scalar[dtype](2)
                    dv.store[1](coord, value)

                elementwise[simd_width=1, target="gpu"](
                    middle, Coord(rows), xs.context()
                )
                xs.context().synchronize()
                return _kept[
                    _KeptRank[T.LayoutType.rank, keepdims], axis, keepdims
                ](out^)
    else:
        _notice[gpu]("median")
    var values = xs.to_host()
    var out = List[Scalar[dtype]](capacity=outer * inner)
    for o in range(outer):
        for i in range(inner):
            var slice_ = List[Scalar[dtype]](capacity=length)
            for k in range(length):
                slice_.append(values[(o * length + k) * inner + i])
            out.append(_median_of(slice_^))
    return _kept[_KeptRank[T.LayoutType.rank, keepdims], axis, keepdims](
        Dynamic[dtype, LayoutType.rank - 1](
            row_major(
                _dyn_shape_from[LayoutType.rank - 1](
                    _axis_extents[axis=axis](xs)
                )
            ),
            out^,
            xs.context(),
        )
    )


def mode[
    T: TensorLike, gpu: Bool = False
](xs: T) raises -> SIMD[T.dtype, 1] where T.dtype.is_floating_point():
    """The most frequent value in `xs`; the smallest among ties, matching
    `scipy.stats.mode`'s convention.

    A sort and a run count over the whole tensor, not a fold. At
    `gpu=True`, with `xs` on a device, both run there (a device sort, then
    `_slice_modes_device` over one slice) and one scalar comes back. A
    residency mismatch takes the host path with the `_drive` notice.

    Parameters:
        T: The tensor type of `xs`; its `dtype` must be floating point.
        gpu: Whether to run on `xs`'s device; a residency mismatch falls
            back to the host walk with a notice on `stderr`.

    Args:
        xs: The input tensor; it must have at least one element.

    Returns:
        The most frequent element of `xs`, the smallest among ties.

    Raises:
        If `xs` is a non-contiguous device view, if a device allocation,
        launch or copy fails, or on a residency mismatch under the `"raise"`
        fallback policy.
    """
    if _check_device[T, gpu](xs):
        comptime if gpu:
            var n = xs.size()
            if n > 0:
                _require_contiguous(xs)
                var grouped = _grouped_sorted_device(xs, n, 1)
                return _slice_modes_device(grouped, 1, n).to_host()[0]
    else:
        _notice[gpu]("mode")
    return _mode_of(xs.to_host())


def mode[
    T: TensorLike, axis: Int, keepdims: Bool = False, gpu: Bool = False
](xs: T) raises -> Dynamic[
    T.dtype, _KeptRank[T.LayoutType.rank, keepdims]
] where (
    T.dtype.is_floating_point()
    and axis >= 0
    and axis < T.LayoutType.rank
    and T.LayoutType.rank > 1
):
    """`xs` reduced to its most frequent value along `axis`.
    `scipy.stats.mode(a, axis=k)`, smallest among ties. At `gpu=True`,
    with `xs` on a device and contiguous, every slice is sorted there at
    once and `_slice_modes_device` finds each slice's longest run; the
    result stays on the device. More than `2^24` slices, or empty ones,
    take the host path; so does a residency mismatch, with the `_drive`
    notice.

    Parameters:
        T: The tensor type of `xs`; its `dtype` must be floating point.
        axis: The axis to reduce, in `[0, rank)`; it is dropped from the result.
        keepdims: Keep the reduced axis at extent 1, NumPy's `keepdims=True`,
            so the result broadcasts against `xs`.
        gpu: Whether to run on `xs`'s device; a residency mismatch falls
            back to the host walk with a notice on `stderr`.

    Args:
        xs: The input tensor; every slice along `axis` must be non-empty.

    Returns:
        A run-time-shaped tensor of rank `rank - 1` holding each slice's mode,
        the smallest among ties, resident where `xs` is.

    Raises:
        If `xs` is a non-contiguous device view, if a device allocation,
        launch or copy fails, or on a residency mismatch under the `"raise"`
        fallback policy.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    var split = _axis_split[axis=axis](xs)
    var outer = split[0]
    var length = split[1]
    var inner = split[2]
    var rows = outer * inner
    if _check_device[T, gpu](xs):
        comptime if gpu:
            if length > 0 and rows > 0 and rows <= _ROW_KEY_LIMIT:
                _require_contiguous(xs)
                var grouped = _grouped_sorted_device(xs, length, inner)
                var modes = _slice_modes_device(grouped, rows, length)
                return _kept[
                    _KeptRank[T.LayoutType.rank, keepdims], axis, keepdims
                ](
                    _same_order(
                        modes,
                        row_major(
                            _dyn_shape_from[LayoutType.rank - 1](
                                _axis_extents[axis=axis](xs)
                            )
                        ),
                    )
                )
    else:
        _notice[gpu]("mode")
    var values = xs.to_host()
    var out = List[Scalar[dtype]](capacity=outer * inner)
    for o in range(outer):
        for i in range(inner):
            var slice_ = List[Scalar[dtype]](capacity=length)
            for k in range(length):
                slice_.append(values[(o * length + k) * inner + i])
            out.append(_mode_of(slice_^))
    return _kept[_KeptRank[T.LayoutType.rank, keepdims], axis, keepdims](
        Dynamic[dtype, LayoutType.rank - 1](
            row_major(
                _dyn_shape_from[LayoutType.rank - 1](
                    _axis_extents[axis=axis](xs)
                )
            ),
            out^,
            xs.context(),
        )
    )


def argmax[
    T: TensorLike, gpu: Bool = False
](xs: T) raises -> Int where is_row_major[T] and T.dtype.is_floating_point():
    """The flat index of the largest element of `xs`. `numpy.argmax(a)`.

    MAX's `ArgMax` monoid over its `rowwise` scaffolder
    (`numax.core.rowwise.argmax_all`), which carries the winning index
    beside the winning value, so the position comes out of the traversal
    the comparison already does and `xs` is never downloaded. The first
    index wins a tie, NumPy's rule. The axis-wise form below stays on
    `nn.argmaxmin`, which is the only MAX entry point that takes an axis.

    Parameters:
        T: The tensor type of `xs`; its `dtype` must be floating point.
        gpu: Whether to run on `xs`'s device; a residency mismatch falls
            back to the host walk with a notice on `stderr`.

    Args:
        xs: The input tensor; it must be row-major and non-empty.

    Returns:
        The flat row-major index of the first largest element.

    Raises:
        If a device allocation, launch or copy fails, or on a
        residency mismatch under the `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    if not _check_device[gpu=gpu](xs):
        _notice[gpu]("argmax")
        var n = xs.size()
        var values = xs.to_host()
        var flat = TileTensor(values, row_major(Coord(n)))
        return argmax_all[dtype, gpu=False](flat, DeviceContext.cpu())
    return argmax_all[dtype, gpu](_flat(xs), xs.context())


def argmin[
    T: TensorLike, gpu: Bool = False
](xs: T) raises -> Int where is_row_major[T] and T.dtype.is_floating_point():
    """The flat index of the smallest element of `xs`. `numpy.argmin(a)`,
    `argmax`'s mirror through MAX's `ArgMin` monoid.

    Parameters:
        T: The tensor type of `xs`; its `dtype` must be floating point.
        gpu: Whether to run on `xs`'s device; a residency mismatch falls
            back to the host walk with a notice on `stderr`.

    Args:
        xs: The input tensor; it must be row-major and non-empty.

    Returns:
        The flat row-major index of the first smallest element.

    Raises:
        If a device allocation, launch or copy fails, or on a
        residency mismatch under the `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    if not _check_device[gpu=gpu](xs):
        _notice[gpu]("argmin")
        var n = xs.size()
        var values = xs.to_host()
        var flat = TileTensor(values, row_major(Coord(n)))
        return argmin_all[dtype, gpu=False](flat, DeviceContext.cpu())
    return argmin_all[dtype, gpu](_flat(xs), xs.context())


def _argn_axis_device[
    T: TensorLike, axis: Int, largest: Bool
](xs: T, out_extents: List[Int], rows: Int) raises -> Dynamic[
    DType.int64, T.LayoutType.rank - 1
]:
    """`_argn_axis` on the device. MAX's `argmaxmin_gpu` reduces the
    innermost axis of a `(rows, length)` view in one streaming pass, so a
    reduction along any other axis first moves that axis last with one
    permuting gather -- `_broadcast_gather` with the extents and strides
    reordered, which reads the input where it is."""
    comptime rank = T.LayoutType.rank
    var ctx = xs.context()
    var length = xs.dim_at(axis)
    var strides = _strides_of(xs)
    var moved_extents = List[Int](capacity=rank)
    var moved_strides = List[Int](capacity=rank)
    for d in range(rank):
        if d != axis:
            moved_extents.append(xs.dim_at(d))
            moved_strides.append(strides[d])
    moved_extents.append(length)
    moved_strides.append(strides[axis])
    var moved = _broadcast_gather[rank](xs, moved_extents, moved_strides)
    var result = Dynamic[DType.int64, rank - 1]._uninitialized(
        ctx, row_major(_dyn_shape_from[rank - 1](out_extents))
    )
    var inp = TileTensor(moved.tile().ptr, row_major(Coord(rows, length)))
    var out = TileTensor(result.tile().ptr, row_major(Coord(rows, 1)))
    argn_rows[T.dtype, largest, gpu=True](inp, out, rows, length, ctx)
    ctx.synchronize()
    _ = moved^
    return result^


def _argn_axis[
    T: TensorLike, axis: Int, largest: Bool, gpu: Bool = False
](xs: T) raises -> Dynamic[DType.int64, T.LayoutType.rank - 1] where (
    T.dtype.is_floating_point()
    and axis >= 0
    and axis < T.LayoutType.rank
    and T.LayoutType.rank > 1
):
    """Indices of the largest or smallest element of `xs` along `axis`.

    **`nn.argmaxmin` handles only the innermost axis**: `_argn` raises
    "axis other than innermost not supported yet" for anything else, and
    wants an output of the input's own rank with that axis at extent 1.
    So the delegation fires for `axis == rank - 1`, where MAX
    `parallelize`s the outer rows, and numax walks the other axes itself.
    Both return the *first* extremum among ties, which is NumPy's rule and
    (verified) also MAX's.

    The returned extents drop `axis`, matching NumPy's default of no
    `keepdims`, so the innermost case reshapes MAX's `(..., 1)` output.
    """
    comptime LayoutType = T.LayoutType
    comptime rank = LayoutType.rank
    var out_extents = _axis_extents[axis=axis](xs)
    var count = 1
    for d in range(rank - 1):
        count *= out_extents[d]
    if _check_device[T, gpu](xs):
        comptime if gpu:
            return _argn_axis_device[axis=axis, largest=largest](
                xs, out_extents, count
            )
    else:
        comptime if largest:
            _notice[gpu]("argmax")
        else:
            _notice[gpu]("argmin")

    var values = xs.to_host()
    var out = List[Scalar[DType.int64]](length=count, fill=0)

    comptime if axis == rank - 1:
        var in_extents = List[Int](capacity=rank)
        var keep_extents = List[Int](capacity=rank)
        for d in range(rank):
            in_extents.append(xs.dim_at(d))
            keep_extents.append(1 if d == axis else xs.dim_at(d))
        var rows = len(out)
        var length = xs.dim_at(axis)
        var inp = TileTensor(values, row_major(Coord(rows, length)))
        var keep = TileTensor(out, row_major(Coord(rows, 1)))
        argn_rows[T.dtype, largest, gpu=False](
            inp, keep, rows, length, DeviceContext.cpu()
        )
    else:
        var split = _axis_split[axis=axis](xs)
        var outer = split[0]
        var length = split[1]
        var inner = split[2]
        for o in range(outer):
            for i in range(inner):
                var best = values[o * length * inner + i]
                var best_k = 0
                for k in range(1, length):
                    var v = values[(o * length + k) * inner + i]
                    var better = v > best if largest else v < best
                    if better:
                        best = v
                        best_k = k
                out[o * inner + i] = Scalar[DType.int64](best_k)

    return Dynamic[DType.int64, rank - 1](
        row_major(_dyn_shape_from[rank - 1](out_extents)), out^, xs.context()
    )


def argmax[
    T: TensorLike, axis: Int, keepdims: Bool = False, gpu: Bool = False
](xs: T) raises -> Dynamic[
    DType.int64, _KeptRank[T.LayoutType.rank, keepdims]
] where (
    T.dtype.is_floating_point()
    and axis >= 0
    and axis < T.LayoutType.rank
    and T.LayoutType.rank > 1
):
    """Indices of the largest element along `axis`. `numpy.argmax(a, axis=k)`.

    Indices are positions *along `axis`*, not flat ones -- which is why
    this returns a tensor where the whole-tensor overload returns a single
    flat `Int`.

    Parameters:
        T: The tensor type of `xs`; its `dtype` must be floating point.
        axis: The axis to reduce, in `[0, rank)`; it is dropped from the result.
        keepdims: Keep the reduced axis at extent 1, NumPy's `keepdims=True`,
            so the result broadcasts against `xs`.
        gpu: Whether to run on `xs`'s device; a residency mismatch falls
            back to the host walk with a notice on `stderr`.

    Args:
        xs: The input tensor.

    Returns:
        An `int64` tensor of rank `rank - 1` holding, for each slice, the
        position along `axis` of its first largest element.

    Raises:
        If a device allocation, launch or copy fails, or on a
        residency mismatch under the `"raise"` fallback policy.
    """
    return _kept[_KeptRank[T.LayoutType.rank, keepdims], axis, keepdims](
        _argn_axis[axis=axis, largest=True, gpu=gpu](xs)
    )


def argmin[
    T: TensorLike, axis: Int, keepdims: Bool = False, gpu: Bool = False
](xs: T) raises -> Dynamic[
    DType.int64, _KeptRank[T.LayoutType.rank, keepdims]
] where (
    T.dtype.is_floating_point()
    and axis >= 0
    and axis < T.LayoutType.rank
    and T.LayoutType.rank > 1
):
    """Indices of the smallest element along `axis`. `numpy.argmin(a, axis=k)`.

    Parameters:
        T: The tensor type of `xs`; its `dtype` must be floating point.
        axis: The axis to reduce, in `[0, rank)`; it is dropped from the result.
        keepdims: Keep the reduced axis at extent 1, NumPy's `keepdims=True`,
            so the result broadcasts against `xs`.
        gpu: Whether to run on `xs`'s device; a residency mismatch falls
            back to the host walk with a notice on `stderr`.

    Args:
        xs: The input tensor.

    Returns:
        An `int64` tensor of rank `rank - 1` holding, for each slice, the
        position along `axis` of its first smallest element.

    Raises:
        If a device allocation, launch or copy fails, or on a
        residency mismatch under the `"raise"` fallback policy.
    """
    return _kept[_KeptRank[T.LayoutType.rank, keepdims], axis, keepdims](
        _argn_axis[axis=axis, largest=False, gpu=gpu](xs)
    )


def _scan_axis[
    T: TensorLike, axis: Int, multiply: Bool
](xs: T) raises -> List[Scalar[T.dtype]]:
    """A running sum or product of `xs` along `axis`, in row-major order.

    The sum half delegates to `nn.cumsum`, which takes `TileTensor` in and
    out, takes its axis as a compile-time parameter, handles any axis (not
    only the innermost, unlike `nn.argmaxmin`) and accumulates in
    `float64` for a `float32` input -- so it is both MAX-first and more
    accurate than the obvious loop. There is no `nn.cumprod`, so the
    product half is numax's own walk over `_axis_split`'s decomposition.

    This is the host half. `nn.cumsum` has no `target` and no
    `DeviceContext` -- the graph operator takes a context and drops it, so
    `mo.cumsum` has no GPU kernel either -- so the device half is numax's
    own `_scan_device`, which `cumsum`/`cumprod` select under `gpu=True`.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    var count = xs.size()
    var values = xs.to_host()
    var out = List[Scalar[dtype]](length=count, fill=0)

    comptime if multiply:
        var split = _axis_split[axis=axis](xs)
        var outer = split[0]
        var length = split[1]
        var inner = split[2]
        for o in range(outer):
            for i in range(inner):
                var acc = Scalar[dtype](1)
                for k in range(length):
                    var at = (o * length + k) * inner + i
                    acc = acc * values[at]
                    out[at] = acc
    else:
        comptime rank = LayoutType.rank
        var extents = List[Int](capacity=rank)
        for d in range(rank):
            extents.append(xs.dim_at(d))
        var shape = row_major(_dyn_shape_from[rank](extents))
        _nn_cumsum[exclusive=False, reverse=False, axis=axis](
            TileTensor(out, shape), TileTensor(values, shape)
        )

    return out^


def cumprod[
    T: TensorLike, gpu: Bool = False
](xs: T) raises -> Static[
    T.dtype, T.LayoutType.static_product
] where T.LayoutType.all_dims_known:
    """The running product of every element of `xs`, flattened row-major.
    `numpy.cumprod(a)`.

    Rank-1 in gives rank-1 out at the same length, so this is the same call
    it always was; at higher rank it flattens, which is what
    `numpy.cumprod` with no `axis` does.

    A scan carries every prefix forward, so it is not one of MAX's monoids;
    `gpu=True` runs numax's own device scan over `xs` where it lives.

    Parameters:
        T: The tensor type of `xs`; its layout must be fully static.
        gpu: Whether to run on `xs`'s device; a residency mismatch falls
            back to the host walk with a notice on `stderr`.

    Args:
        xs: The input tensor.

    Returns:
        A rank-1 static tensor of `xs.size()` running products, row-major.

    Raises:
        If a device allocation, launch or copy fails, or on a
        residency mismatch under the `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    comptime n = LayoutType.static_product
    if _check_device[T, gpu](xs):
        comptime if gpu:
            return _scan_device["prod"](
                xs, Static[dtype, n]._static_layout(), n, 1
            )
    else:
        _notice[gpu]("cumprod")
    var values = xs.to_host()
    var storage = List[Scalar[dtype]](capacity=n)
    var acc = Scalar[dtype](1)
    for i in range(n):
        acc = acc * values[i]
        storage.append(acc)
    return Static[dtype, n](storage^, xs.context())


def cumprod[
    T: TensorLike, axis: Int, gpu: Bool = False
](xs: T) raises -> Tensor[T.dtype, T.LayoutType] where (
    axis >= 0 and axis < T.LayoutType.rank
):
    """The running product along `axis`. `numpy.cumprod(a, axis=k)`.

    Keeps `xs`'s shape rather than dropping the axis -- a scan is not a
    reduction. `gpu=True` runs one device scan per line along `axis`.

    Parameters:
        T: The tensor type of `xs`.
        axis: The axis to scan along, in `[0, rank)`; the shape is kept.
        gpu: Whether to run on `xs`'s device; a residency mismatch falls
            back to the host walk with a notice on `stderr`.

    Args:
        xs: The input tensor.

    Returns:
        A tensor of `xs`'s layout holding the running products along `axis`.

    Raises:
        If a device allocation, launch or copy fails, or on a
        residency mismatch under the `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    if _check_device[T, gpu](xs):
        comptime if gpu:
            var split = _axis_split[axis=axis](xs)
            return _scan_device["prod"](
                xs, xs.tile().layout, split[1], split[2]
            )
    else:
        _notice[gpu]("cumprod")
    return Tensor[dtype, LayoutType](
        xs.tile().layout,
        _scan_axis[axis=axis, multiply=True](xs)^,
        xs.context(),
    )


def variance[
    T: TensorLike, gpu: Bool = False
](xs: T, ddof: Int = 0) raises -> SIMD[
    T.dtype, 1
] where T.dtype.is_floating_point():
    """The variance of every element of `xs`, `ddof` subtracted from the
    divisor (`ddof=1` for the sample variance).

    One traversal through MAX's `Welford` monoid, which carries
    `{count, mean, M2}` and combines partials by Chan's formula, rather
    than the two host passes this used to make. Both the threading and the
    accuracy come from that: Welford never forms `E[x^2]`, so a variance
    small relative to the mean survives, where the one-pass
    subtract-of-squares shortcut cancels away to noise.

    The `List[T]` form below is the `FloatLike`-generic one -- call that at
    `Compensated` when the summation length is what threatens the result.

    Parameters:
        T: The tensor type of `xs`; its `dtype` must be floating point.
        gpu: Whether to fold on `xs`'s device; the Welford reduction
            runs wherever `xs` lives, so `gpu=True` needs a device `xs`.

    Args:
        xs: The input tensor.
        ddof: Delta degrees of freedom; the divisor is `xs.size() - ddof`.

    Returns:
        The variance of every element of `xs`.

    Raises:
        If a device allocation, launch or copy fails.
    """
    var pair = _welford[gpu=gpu](xs, ddof)
    return pair[1]


def stddev[
    T: TensorLike, gpu: Bool = False
](xs: T, ddof: Int = 0) raises -> SIMD[T.dtype, 1] where (
    is_row_major[T] and T.dtype.is_floating_point()
):
    """The standard deviation of `xs`: `variance(xs, ddof)` square-rooted.

    Named `stddev`, not NumPy's `std`, for the reason the `List[T]` form
    below documents: `std` is Mojo's standard library package and cannot be
    defined as a function name at all.

    Parameters:
        T: The row-major tensor type of `xs`; its `dtype` must be floating
            point.
        gpu: Whether to fold on `xs`'s device; the Welford reduction
            runs wherever `xs` lives, so `gpu=True` needs a device `xs`.

    Args:
        xs: The input tensor.
        ddof: Delta degrees of freedom; the divisor is `xs.size() - ddof`.

    Returns:
        The square root of `variance(xs, ddof)`.

    Raises:
        If a device allocation, launch or copy fails.
    """
    return _sqrt(variance[gpu=gpu](xs, ddof))


def ptp[
    T: TensorLike, gpu: Bool = False
](xs: T) raises -> SIMD[T.dtype, 1] where (
    is_row_major[T] and T.dtype.is_floating_point()
):
    """The range of `xs`, `max - min` -- "peak to peak". `numpy.ptp`. The
    two whole-tensor reductions, so host-side as they are.

    Parameters:
        T: The row-major tensor type of `xs`; its `dtype` must be floating
            point.
        gpu: Whether to run on `xs`'s device; a residency mismatch falls
            back to the host walk with a notice on `stderr`.

    Args:
        xs: The input tensor; it must have at least one element.

    Returns:
        The largest element of `xs` minus the smallest.

    Raises:
        If a device allocation, launch or copy fails, or on a
        residency mismatch under the `"raise"` fallback policy.
    """
    return max[gpu=gpu](xs) - min[gpu=gpu](xs)


def average[
    T: TensorLike, gpu: Bool = False
](xs: T) raises -> SIMD[T.dtype, 1] where (
    is_row_major[T] and T.dtype.is_floating_point()
):
    """The plain mean: `numpy.average(a)` without weights is `numpy.mean`.
    Here so that the weighted overload below has its unweighted twin under
    the same name.

    Parameters:
        T: The row-major tensor type of `xs`; its `dtype` must be floating
            point.
        gpu: Whether to fold on `xs`'s device; the Welford reduction
            runs wherever `xs` lives, so `gpu=True` needs a device `xs`.

    Args:
        xs: The input tensor.

    Returns:
        The unweighted mean of every element of `xs`.

    Raises:
        If a device allocation, launch or copy fails.
    """
    return mean[gpu=gpu](xs)


def average[
    T: TensorLike, gpu: Bool = False
](xs: T, weights: T) raises -> SIMD[T.dtype, 1] where (
    is_row_major[T] and T.dtype.is_floating_point()
):
    """The weighted mean `sum(w x) / sum(w)`. `numpy.average(a, weights=w)`.

    Two reductions and one elementwise product, host-side as those are; a
    zero total weight raises, as NumPy's does. The weights must have `xs`'s
    shape -- NumPy's broadcasting of a 1-D `weights` along an axis is the
    axis form this does not have. A second overload rather than an
    `Optional[Tensor]`, since a `Tensor` is not implicitly copyable into
    one.

    Parameters:
        T: The row-major tensor type of `xs` and `weights`; its `dtype` must
            be floating point.
        gpu: Whether to run on `xs`'s device; a residency mismatch falls
            back to the host walk with a notice on `stderr`.

    Args:
        xs: The input tensor.
        weights: The per-element weights, the same shape as `xs`.

    Returns:
        `sum(weights * xs) / sum(weights)`.

    Raises:
        If the weights sum to zero, if a device allocation, launch or copy
        fails, or on a residency mismatch under the `"raise"` fallback policy.
    """
    var total = sum[gpu=gpu](weights)
    if total == 0:
        raise Error("average: the weights sum to zero")
    return sum[gpu=gpu](_multiply[gpu=gpu](xs, weights)) / total


def moment[
    T: TensorLike, gpu: Bool = False
](
    xs: T,
    order: Int,
    center: Optional[Float64] = None,
) raises -> SIMD[
    T.dtype, 1
] where (is_row_major[T] and T.dtype.is_floating_point()):
    """The `order`-th moment of `xs` about `center`, the mean by default:
    `mean((x - c) ** order)`. `scipy.stats.moment(a, order, center=c)`.

    The first central moment is exactly zero, and is returned as exactly
    zero rather than as the rounding noise the subtraction would leave,
    which is SciPy's short-circuit too. One elementwise pass and one
    reduction, host-side as those are.

    Parameters:
        T: The row-major tensor type of `xs`; its `dtype` must be floating
            point.
        gpu: Whether to run on `xs`'s device; a residency mismatch falls
            back to the host walk with a notice on `stderr`.

    Args:
        xs: The input tensor.
        order: The moment's order, non-negative; `0` returns `1`.
        center: The point the moment is taken about; `None` means the mean
            of `xs`.

    Returns:
        The mean of `(xs - center) ** order`.

    Raises:
        If `order` is negative, if a device allocation, launch or copy fails,
        or on a residency mismatch under the `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    if order < 0:
        raise Error("moment: order must be non-negative")
    if order == 0:
        return SIMD[dtype, 1](1)
    var c: SIMD[dtype, 1]
    if center:
        c = SIMD[dtype, 1](center.value())
    else:
        if order == 1:
            return SIMD[dtype, 1](0)
        c = mean[gpu=gpu](xs)
    var deviation = _subtract[gpu=gpu](xs, c)
    var powered = _power[gpu=gpu](deviation, SIMD[dtype, 1](order))
    return mean[gpu=gpu](powered)


def cumsum[
    T: TensorLike, gpu: Bool = False
](xs: T) raises -> Static[
    T.dtype, T.LayoutType.static_product
] where T.LayoutType.all_dims_known:
    """The running sum of every element of `xs`, flattened row-major.
    `numpy.cumsum(a)`.

    The counterpart of `cumprod`; the `List[T]` form below is the
    `FloatLike`-generic one. Rank-1 in gives rank-1 out at the same length,
    and at higher rank it flattens, which is what `numpy.cumsum` with no
    `axis` does. Both host and `gpu=True` paths delegate to MAX's `nn.cumsum`.

    Parameters:
        T: The tensor type of `xs`; its layout must be fully static.
        gpu: Whether to run on `xs`'s device; a residency mismatch falls
            back to the host walk with a notice on `stderr`.

    Args:
        xs: The input tensor.

    Returns:
        A rank-1 static tensor of `xs.size()` running sums, row-major.

    Raises:
        If a device allocation, launch or copy fails, or on a
        residency mismatch under the `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    comptime n = LayoutType.static_product
    if _check_device[T, gpu](xs):
        comptime if gpu:
            var ctx = xs.context()
            var out = Static[dtype, n]._uninitialized(ctx)
            var flat = TileTensor(
                xs.tile().ptr.unsafe_origin_cast[MutAnyOrigin](),
                row_major[n](),
            )
            _nn_cumsum[exclusive=False, reverse=False, axis=0](
                out.tile(), flat, rebind_var[DeviceContext[]](ctx)
            )
            ctx.synchronize()
            return out^
    else:
        _notice[gpu]("cumsum")
    var values = xs.to_host()
    var storage = List[Scalar[dtype]](length=n, fill=0)
    _nn_cumsum[exclusive=False, reverse=False, axis=0](
        TileTensor(storage, row_major(Coord(n))),
        TileTensor(values, row_major(Coord(n))),
    )
    return Static[dtype, n](storage^, xs.context())


def cumsum[
    T: TensorLike, axis: Int, gpu: Bool = False
](xs: T) raises -> Tensor[T.dtype, T.LayoutType] where (
    axis >= 0 and axis < T.LayoutType.rank
):
    """The running sum along `axis`. `numpy.cumsum(a, axis=k)`.

    Keeps `xs`'s shape rather than dropping the axis -- a scan is not a
    reduction. Both host and `gpu=True` paths delegate to MAX's `nn.cumsum`.

    Parameters:
        T: The tensor type of `xs`.
        axis: The axis to scan along, in `[0, rank)`; the shape is kept.
        gpu: Whether to run on `xs`'s device; a residency mismatch falls
            back to the host walk with a notice on `stderr`.

    Args:
        xs: The input tensor.

    Returns:
        A tensor of `xs`'s layout holding the running sums along `axis`.

    Raises:
        If a device allocation, launch or copy fails, or on a
        residency mismatch under the `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    if _check_device[T, gpu](xs):
        comptime if gpu:
            var ctx = xs.context()
            var out = Tensor[dtype, LayoutType](xs.tile().layout, ctx)
            _nn_cumsum[exclusive=False, reverse=False, axis=axis](
                out.tile(), xs.tile(), rebind_var[DeviceContext[]](ctx)
            )
            ctx.synchronize()
            return out^
    else:
        _notice[gpu]("cumsum")
    return Tensor[dtype, LayoutType](
        xs.tile().layout,
        _scan_axis[axis=axis, multiply=False](xs)^,
        xs.context(),
    )


def mean[T: FloatLike](xs: List[T]) -> T:
    """The arithmetic mean of `xs`, over any `FloatLike` conformer.

    Also the helper `variance` composes with below -- calling this at
    `Compensated` keeps the running sum in extra precision before the
    final division, the same axis-1 win `variance`/`std`/`cumsum` document.

    Parameters:
        T: The `FloatLike` conformer the values and the sum are held in.

    Args:
        xs: The values to average; an empty list divides by zero.

    Returns:
        The sum of `xs` divided by `len(xs)`.
    """
    var acc = T.constant(0.0)
    for x in xs:
        acc = acc + x
    return acc / T.constant(Float64(len(xs)))


def variance[T: FloatLike](xs: List[T], ddof: Int = 0) -> T:
    """The variance of `xs`, over any `FloatLike` conformer.

    Named `variance`, not NumPy's `var` -- `var` is a Mojo keyword that
    introduces a variable declaration, so `def var(...)` does not parse.

    `ddof` (delta degrees of freedom) divides by `len(xs) - ddof`; NumPy's
    default `ddof=0` is the population variance.

    Calling this at `Compensated` instead of `Plain` is the real axis-1
    win this module was built to demonstrate: summing many squared
    deviations accumulates rounding error in `Plain`'s ordinary `float32`
    the same way any long summation does (`numax.core.compensated`'s own tests
    already measure this for a single running sum), and `Compensated`
    recovers it here for free -- this kernel was written once, against
    `FloatLike`, with no `Compensated`-specific code path.

    Parameters:
        T: The `FloatLike` conformer the values and the sums are held in.

    Args:
        xs: The values whose variance is taken.
        ddof: Delta degrees of freedom; the divisor is `len(xs) - ddof`.

    Returns:
        The sum of squared deviations from the mean over `len(xs) - ddof`.
    """
    var m = mean(xs)
    var acc = T.constant(0.0)
    for x in xs:
        var d = x - m
        acc = acc + d * d
    return acc / T.constant(Float64(len(xs) - ddof))


def stddev[T: FloatLike](xs: List[T], ddof: Int = 0) -> T:
    """The standard deviation of `xs`: `variance(xs, ddof).sqrt()`.

    Named `stddev`, not NumPy's `std` -- `std` is the name of Mojo's own
    standard library package (`from std.math import ...` etc.), always in
    scope, and a top-level `def std(...)` collides with it outright
    ("invalid redefinition of 'std'"), the same class of keyword/name
    collision `variance` above was renamed to avoid.

    Parameters:
        T: The `FloatLike` conformer the values and the sums are held in.

    Args:
        xs: The values whose standard deviation is taken.
        ddof: Delta degrees of freedom; the divisor is `len(xs) - ddof`.

    Returns:
        The square root of `variance(xs, ddof)`.
    """
    return variance(xs, ddof).sqrt()


def cumsum[T: FloatLike](xs: List[T]) -> List[T]:
    """The running sum of `xs`: `ys[i] = xs[0] + ... + xs[i]`.

    `FloatLike`-generic for the same reason `variance`/`std` are: a long
    running sum is exactly where `Compensated`'s extra precision earns its
    keep over `Plain`, and this kernel gets that for free by being written
    against the trait rather than a concrete `dtype`.

    Parameters:
        T: The `FloatLike` conformer the values and the sums are held in.

    Args:
        xs: The values to accumulate.

    Returns:
        A list of `len(xs)` running sums, `xs[0] + ... + xs[i]` at `i`.
    """
    var result = List[T](capacity=len(xs))
    var acc = T.constant(0.0)
    for x in xs:
        acc = acc + x
        result.append(acc.copy())
    return result^
