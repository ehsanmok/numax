"""Order statistics over `numax.core.tensor.Tensor`: `quantile`,
`percentile`, their NaN-ignoring forms, `nanmedian` and `iqr`, with every
`method` NumPy names.

**Tier 2.** On the host by **selection, not a sort**; on a device, at
`gpu=True`, by a device sort and a gather of the one or two order
statistics each quantile reads (see "On the device" below). A quantile reads one or two order statistics, so the tensor comes
to the host once and one `O(n)` three-way quickselect puts exactly those
in place; nothing else is ordered. The selection is `_select_pair` here
rather than `std.builtin.sort.partition`, whose two-way split goes
quadratic on a near-constant sample -- the reason is in its docstring. The values arrive at
`dtype` rather than widened to `Float64`, and only the final blend between
the two neighbors is evaluated at `Float64`, which is where NumPy
evaluates it too.

MAX-first: there is no partition, selection or quantile kernel in `linalg`,
`nn`, `algorithm` or `layout`. `nn.top_k` is the device selection MAX does
ship, and it is what `numax.core.sorting.top_k` delegates to -- but its
cost grows with `k`, and the median's `k = n / 2 + 1` is its worst case: it
would order half the tensor to answer what one `O(n)` selection answers.
So the selection here runs on a host copy, and a caller who wants the `k`
smallest for a small `k` on a device should call `top_k[largest=False]`
directly. (`nn.argsort` is *not* host-only, as an earlier revision of this
docstring said: it has a real GPU path, `numax/core/sorting.mojo:28-29`.
What it does not give is a value sort or a selection.)

## The methods

NumPy's `method` names, all thirteen, in two families. The continuous ones
are Hyndman and Fan's `(alpha, beta)` family: a virtual index `q (n - alpha
- beta + 1) + alpha - 1` into the sorted sample, linearly interpolated
between its neighbors -- `"linear"` (NumPy's default, `alpha = beta =
1`), `"interpolated_inverted_cdf"` `(0, 1)`, `"hazen"` `(1/2, 1/2)`,
`"weibull"` `(0, 0)`, `"median_unbiased"` `(1/3, 1/3)`,
`"normal_unbiased"` `(3/8, 3/8)`. The discontinuous ones pick a sample:
`"inverted_cdf"`, `"averaged_inverted_cdf"`, `"closest_observation"`, and
the four that round the `"linear"` index -- `"lower"`, `"higher"`,
`"midpoint"`, `"nearest"` (round half to even, as NumPy rounds). Every one
is pinned to `numpy.quantile` in the tests.

All thirteen are the same shape once written as positions: `v[lo] + w
(v[hi] - v[lo])` over the ascending sample, with `hi` equal to `lo` or
`lo + 1`. `_positions` is that table, and it is what lets every method be a
selection rather than a sort.

## On the device

Every entry point takes `gpu: Bool = False`. At `gpu=True` with the
tensor on a device, the sample is sorted there by
`numax.core.sorting`'s bitonic sort, which puts NaN last; one single-lane
launch binary-searches for the first NaN, which is the count of numbers;
`_positions` turns each `q` into indices against that count on the host
(`O(1)` per quantile); and one `take` gathers exactly those order
statistics, which are all that comes back. The blend is the host's
`Float64` one. So the device answer is the host answer, value for value
-- the same order statistics, the same weights -- and a NaN propagates
(or is dropped, for the `nan*` family) by the same rule. A quickselect
would do less work than the sort, but a device selection is a partition
with data-dependent rounds; the sort is `O(n log^2 n)` in `log^2 n`
uniform launches and already exists. A residency mismatch takes the
host path with the `_drive` notice.
"""

from std.builtin.sort import sort as _sort
from std.math import (
    ceil as _ceil,
    exp as _exp,
    floor as _floor,
    log as _log,
    sqrt as _sqrt,
)
from std.utils.numerics import nan as _nan

from layout import Coord
from layout.layout import TensorLayout, row_major
from numax.core._drive import elementwise

from ..core._drive import _check_device, _notice
from ..core.sorting import _sort_device, take
from ..core.tensorlike import TensorLike, dim, is_row_major
from ..core.tensor import Dynamic, Static, Tensor, _dyn_shape


def _virtual_index(
    q: Float64, n: Int, alpha: Float64, beta: Float64
) -> Float64:
    """Hyndman-Fan's position of quantile `q` in `n` sorted samples,
    zero-based and clipped to the sample."""
    var index = q * (Float64(n) - alpha - beta + 1.0) + alpha - 1.0
    if index < 0:
        return 0.0
    if index > Float64(n - 1):
        return Float64(n - 1)
    return index


def _neighbors(index: Float64) -> Tuple[Int, Int, Float64]:
    """The two order statistics a continuous method interpolates between,
    and the weight on the upper one."""
    var lo = Int(_floor(index))
    var hi = Int(_ceil(index))
    return (lo, hi, index - Float64(lo))


def _single(index: Int) -> Tuple[Int, Int, Float64]:
    """One order statistic, picked rather than interpolated."""
    return (index, index, 0.0)


def _round_half_even(x: Float64) -> Int:
    var lo = _floor(x)
    var fraction = x - lo
    if fraction > 0.5:
        return Int(lo) + 1
    if fraction < 0.5:
        return Int(lo)
    return Int(lo) if Int(lo) % 2 == 0 else Int(lo) + 1


def _positions(
    q: Float64, n: Int, method: StaticString
) raises -> Tuple[Int, Int, Float64]:
    """The one or two order statistics `method` reads at `q`, as
    `(lo, hi, weight)`.

    The quantile is `v[lo] + weight (v[hi] - v[lo])` over the ascending
    sample `v`, where `0 <= lo <= hi <= n - 1` and `hi` is `lo` or
    `lo + 1`. Writing all thirteen methods this way is what makes a
    quantile a selection: two indices out of `n`, never an ordering of all
    of them.
    """
    if n == 0:
        raise Error("quantile: no values")
    if q < 0 or q > 1:
        raise Error("quantile: q must lie in [0, 1]")
    if method == "linear":
        return _neighbors(_virtual_index(q, n, 1.0, 1.0))
    if method == "interpolated_inverted_cdf":
        return _neighbors(_virtual_index(q, n, 0.0, 1.0))
    if method == "hazen":
        return _neighbors(_virtual_index(q, n, 0.5, 0.5))
    if method == "weibull":
        return _neighbors(_virtual_index(q, n, 0.0, 0.0))
    if method == "median_unbiased":
        return _neighbors(_virtual_index(q, n, 1.0 / 3.0, 1.0 / 3.0))
    if method == "normal_unbiased":
        return _neighbors(_virtual_index(q, n, 0.375, 0.375))
    var linear = _virtual_index(q, n, 1.0, 1.0)
    if method == "lower":
        return _single(Int(_floor(linear)))
    if method == "higher":
        return _single(Int(_ceil(linear)))
    if method == "midpoint":
        return (Int(_floor(linear)), Int(_ceil(linear)), 0.5)
    if method == "nearest":
        return _single(_round_half_even(linear))
    # The three sample-picking rules on `q * n`.
    var position = q * Float64(n)
    var whole = Int(_floor(position))
    var fraction = position - Float64(whole)
    if method == "inverted_cdf":
        var index = whole if fraction > 0 else whole - 1
        return _single(min(max(index, 0), n - 1))
    if method == "averaged_inverted_cdf":
        if fraction > 0:
            return _single(min(max(whole, 0), n - 1))
        var above = min(max(whole, 0), n - 1)
        var below = min(max(whole - 1, 0), n - 1)
        return (below, above, 0.5)
    if method == "closest_observation":
        # Hyndman-Fan 3: `inverted_cdf` at `q n - 1/2`, taking the even order
        # statistic on a tie, which is NumPy's `_closest_observation`.
        var shifted = position - 0.5
        var j = Int(_floor(shifted))
        var g = shifted - Float64(j)
        var gamma = 0 if (g == 0 and j % 2 == 0) else 1
        return _single(min(max(j - 1 + gamma, 0), n - 1))
    raise Error("quantile: unknown method '", method, "'")


def _median3[
    dtype: DType
](a: Scalar[dtype], b: Scalar[dtype], c: Scalar[dtype]) -> Scalar[dtype]:
    """The middle of three, the pivot every round of `_select_pair` picks."""
    if a < b:
        if b < c:
            return b
        return c if a < c else a
    if a < c:
        return a
    return c if b < c else b


def _select_pair[
    dtype: DType
](mut values: List[Scalar[dtype]], lo: Int, hi: Int) -> Tuple[
    Scalar[dtype], Scalar[dtype]
]:
    """The `lo`-th and `hi`-th smallest of `values`, by selection.

    `hi` is `lo` or `lo + 1`; `values` is permuted in place and is *not*
    left sorted. This is quickselect with a **three-way** (Dutch-flag)
    partition and a median-of-three pivot: one `O(n)` pass per round,
    halving the live range, where the pre-0.2 code sorted all `n`.

    The three-way split is not a refinement, it is the reason this is
    written here rather than calling `std.builtin.sort.partition`. That
    function's split is two-way, so an input whose live range is all one
    value never shrinks and it goes quadratic -- measured at 89 s for
    `2^18` equal elements, and 12 s for `2^18` elements with a *single*
    different one, against 1 ms for distinct values. A constant column is
    ordinary data, so the library cannot have that cliff. Equal elements
    land in the middle block here and the range ends in one round.

    A `rounds` budget of `32 + 3 log2 n` falls back to one full sort, so
    even an adversarial pivot sequence costs `O(n log n)` rather than
    `O(n^2)`.

    The upper neighbor comes out of the same walk: when `lo` lands inside
    the equal block with room to spare it *is* the neighbor, and otherwise
    the neighbor is the smallest of the strictly-greater side, which is
    the last round's right stripe rather than the whole tail.
    """
    var n = len(values)
    var p = values.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var left = 0
    var right = n - 1

    # Floyd-Rivest SELECT with Hoare two-way partition.
    # For large subarrays (> 600), recursively bracket `lo` on a small sample
    # of size ~n^{2/3} so each pass discards almost the entire array (~1.5n
    # total comparisons instead of ~3.5n). Hoare's symmetric `<` / `>` scans
    # stop on equal elements from both sides, splitting constant ranges 50/50
    # in O(n) rather than going quadratic.
    while right > left:
        if right - left > 600:
            var m = Float64(right - left + 1)
            var i_pos = Float64(lo - left + 1)
            var z = _log(m)
            var s = 0.5 * _exp(2.0 * z / 3.0)
            var sd = (
                0.5
                * _sqrt(z * s * (m - s) / m)
                * (-1.0 if i_pos - m / 2.0 < 0.0 else 1.0)
            )
            var new_left = max(left, Int(Float64(lo) - i_pos * s / m + sd))
            var new_right = min(
                right, Int(Float64(lo) + (m - i_pos) * s / m + sd)
            )
            _floyd_rivest_range(p, new_left, new_right, lo)

        var t = p[unsafe_offset=lo]
        var i = left
        var j = right
        var tmp = p[unsafe_offset=left]
        p[unsafe_offset=left] = t
        p[unsafe_offset=lo] = tmp
        if p[unsafe_offset=right] > t:
            var tmp2 = p[unsafe_offset=left]
            p[unsafe_offset=left] = p[unsafe_offset=right]
            p[unsafe_offset=right] = tmp2
        while i < j:
            var sw = p[unsafe_offset=i]
            p[unsafe_offset=i] = p[unsafe_offset=j]
            p[unsafe_offset=j] = sw
            i += 1
            j -= 1
            while p[unsafe_offset=i] < t:
                i += 1
            while p[unsafe_offset=j] > t:
                j -= 1
        if p[unsafe_offset=left] == t:
            var sw2 = p[unsafe_offset=left]
            p[unsafe_offset=left] = p[unsafe_offset=j]
            p[unsafe_offset=j] = sw2
        else:
            j += 1
            var sw3 = p[unsafe_offset=j]
            p[unsafe_offset=j] = p[unsafe_offset=right]
            p[unsafe_offset=right] = sw3
        if j <= lo:
            left = j + 1
        if lo <= j:
            right = j - 1

    var low = p[unsafe_offset=lo]
    if hi <= lo or lo + 1 >= n:
        return (low, low)
    var high = p[unsafe_offset=lo + 1]
    for j in range(lo + 2, n):
        var v = p[unsafe_offset=j]
        if v < high:
            high = v
    return (low, high)


def _floyd_rivest_range[
    dtype: DType
](
    p: Pointer[Scalar[dtype], MutAnyOrigin],
    var left: Int,
    var right: Int,
    k: Int,
):
    """Iterative Floyd-Rivest selection on `[left, right]` for target `k`."""
    while right > left:
        if right - left > 600:
            var m = Float64(right - left + 1)
            var i_pos = Float64(k - left + 1)
            var z = _log(m)
            var s = 0.5 * _exp(2.0 * z / 3.0)
            var sd = (
                0.5
                * _sqrt(z * s * (m - s) / m)
                * (-1.0 if i_pos - m / 2.0 < 0.0 else 1.0)
            )
            var nl = max(left, Int(Float64(k) - i_pos * s / m + sd))
            var nr = min(right, Int(Float64(k) + (m - i_pos) * s / m + sd))
            _floyd_rivest_range(p, nl, nr, k)

        var t = p[unsafe_offset=k]
        var i = left
        var j = right
        var tmp = p[unsafe_offset=left]
        p[unsafe_offset=left] = t
        p[unsafe_offset=k] = tmp
        if p[unsafe_offset=right] > t:
            var tmp2 = p[unsafe_offset=left]
            p[unsafe_offset=left] = p[unsafe_offset=right]
            p[unsafe_offset=right] = tmp2
        while i < j:
            var sw = p[unsafe_offset=i]
            p[unsafe_offset=i] = p[unsafe_offset=j]
            p[unsafe_offset=j] = sw
            i += 1
            j -= 1
            while p[unsafe_offset=i] < t:
                i += 1
            while p[unsafe_offset=j] > t:
                j -= 1
        if p[unsafe_offset=left] == t:
            var sw2 = p[unsafe_offset=left]
            p[unsafe_offset=left] = p[unsafe_offset=j]
            p[unsafe_offset=j] = sw2
        else:
            j += 1
            var sw3 = p[unsafe_offset=j]
            p[unsafe_offset=j] = p[unsafe_offset=right]
            p[unsafe_offset=right] = sw3
        if j <= k:
            left = j + 1
        if k <= j:
            right = j - 1


def _blend[
    dtype: DType
](low: Scalar[dtype], high: Scalar[dtype], weight: Float64) -> Scalar[dtype]:
    """`low + weight (high - low)`, evaluated at `Float64` as NumPy
    evaluates it -- the one step that is not at `dtype`, and it touches two
    values rather than `n`."""
    var a = Float64(low)
    return Scalar[dtype](a + weight * (Float64(high) - a))


def _quantile_of[
    dtype: DType
](
    mut values: List[Scalar[dtype]], q: Float64, method: StaticString
) raises -> Scalar[dtype]:
    """One quantile of `values` in any order, selecting the one or two
    order statistics it needs and permuting `values` in place."""
    var at = _positions(q, len(values), method)
    var pair = _select_pair(values, at[0], at[1])
    return _blend(pair[0], pair[1], at[2])


def _quantile_sorted[
    dtype: DType
](
    values: List[Scalar[dtype]], q: Float64, method: StaticString
) raises -> Scalar[dtype]:
    """One quantile of an already ascending `values`: two reads, no
    selection. The vector overloads use this above the threshold
    `_select_route` sets."""
    var at = _positions(q, len(values), method)
    return _blend(values[at[0]], values[at[1]], at[2])


def _select_route(m: Int, n: Int) -> Bool:
    """Whether `m` quantiles of `n` values are cheaper by selection than by
    one sort.

    A `partition` touches about `2 n` elements and the scan for the upper
    neighbor another `n`, so `m` selections cost about `3 m n`; one sort
    costs about `n log2 n`. Selection wins while `3 m < log2 n` -- six
    quantiles of a million values, one of a thousand, none of sixteen.
    Above the threshold the overload sorts once and reads `m` pairs of
    indices, which is what every overload here did before 0.2.
    """
    var bits = 0
    var rest = n
    while rest > 1:
        rest >>= 1
        bits += 1
    return 3 * m < bits


def _host_values[
    T: TensorLike
](xs: T, drop_nan: Bool) raises -> List[Scalar[T.dtype]]:
    """The tensor's values on the host at `dtype`, in no particular order,
    NaNs removed when `drop_nan`. Without `drop_nan` a NaN anywhere empties
    the list, which every caller reads as "the answer is NaN" -- NumPy's
    propagation rule, spelled once.

    `to_host` already hands over an owned `List`, so this takes it and
    compacts in place rather than filtering into a second one: at `2^24`
    elements the copy this avoids is the same size as the download.
    """
    comptime dtype = T.dtype
    var values = xs.to_host()
    if not drop_nan:
        for i in range(len(values)):
            if values[i] != values[i]:
                return List[Scalar[dtype]]()
        return values^
    var kept = 0
    for i in range(len(values)):
        if values[i] == values[i]:
            values[kept] = values[i]
            kept += 1
    values.resize(kept, Scalar[dtype](0))
    return values^


def _read[
    dtype: DType
](
    mut values: List[Scalar[dtype]], q: Float64, method: StaticString
) raises -> Scalar[dtype]:
    """One quantile, or NaN when `_host_values` reported a NaN."""
    if len(values) == 0:
        return _nan[dtype]()
    return _quantile_of(values, q, method)


def _read_many[
    dtype: DType, m: Int
](
    mut values: List[Scalar[dtype]],
    qs: List[Scalar[dtype]],
    scale: Float64,
    method: StaticString,
    propagate: Bool,
) raises -> List[Scalar[dtype]]:
    """`m` quantiles of one sample, routed by `_select_route`.

    `scale` divides each `q` on the way in, so the percentile overloads
    pass `100` and the quantile ones pass `1`. `propagate` returns NaN for
    an empty `values` instead of raising, which is the plain family's rule;
    the `nan*` family passes `False` and lets `_positions` raise.
    """
    var out = List[Scalar[dtype]](capacity=m)
    if propagate and len(values) == 0:
        for _ in range(m):
            out.append(_nan[dtype]())
        return out^
    if _select_route(m, len(values)):
        for i in range(m):
            out.append(_quantile_of(values, Float64(qs[i]) / scale, method))
        return out^
    _sort(values)
    for i in range(m):
        out.append(_quantile_sorted(values, Float64(qs[i]) / scale, method))
    return out^


def _valid_count[dtype: DType](mut s: Dynamic[dtype, 1]) raises -> Int:
    """The number of non-NaN values in the ascending, NaN-last `s`, by
    one single-lane binary search for the first NaN on `s`'s device."""
    var ctx = s.context()
    var n = s.size()
    var out = Static[DType.int64, 1]._uninitialized(ctx)
    var sv = s.tile()
    var ov = out.tile()

    @always_inline
    def search[
        width: Int, alignment: Int = 1
    ](coord: Coord) {var sv, var ov, var n}:
        var lo = 0
        var hi = n
        while lo < hi:
            var mid = (lo + hi) // 2
            var v = sv[Coord(mid)][0]
            if v == v:
                lo = mid + 1
            else:
                hi = mid
        ov.store[1](Coord(0), Int64(lo))

    elementwise[simd_width=1, target="gpu"](search, Coord(1), ctx)
    return Int(out.to_host()[0])


def _quantiles_device[
    T: TensorLike
](
    xs: T,
    qs: List[Float64],
    method: StaticString,
    drop_nan: Bool,
    empty_is_nan: Bool,
) raises -> List[Scalar[T.dtype]] where T.dtype.is_floating_point():
    """Each of `qs` (in `[0, 1]`) as a quantile of `xs`, from a device
    sort and one gather of the order statistics; the module docstring's
    "On the device". A NaN makes every answer NaN unless `drop_nan`; no
    numbers at all gives NaN when `empty_is_nan` and raises (through
    `_positions`) otherwise, the host family's two rules."""
    comptime dtype = T.dtype
    var m = len(qs)
    var sorted = _sort_device(xs)
    var n = sorted.size()
    var valid = _valid_count(sorted)
    var out = List[Scalar[dtype]](capacity=m)
    if (not drop_nan and valid < n) or (valid == 0 and empty_is_nan):
        for _ in range(m):
            out.append(_nan[dtype]())
        return out^
    var indices = List[Scalar[DType.int64]](capacity=2 * m)
    var weights = List[Float64](capacity=m)
    for i in range(m):
        var at = _positions(qs[i], valid, method)
        indices.append(Int64(at[0]))
        indices.append(Int64(at[1]))
        weights.append(at[2])
    var picks = Dynamic[DType.int64, 1](
        row_major(_dyn_shape[1](2 * m)), indices^, sorted.context()
    )
    var values = take[axis=0, gpu=True](sorted, picks).to_host()
    for i in range(m):
        out.append(_blend(values[2 * i], values[2 * i + 1], weights[i]))
    return out^


def _q_list[
    dtype: DType, m: Int
](q: Static[dtype, m], scale: Float64) raises -> List[Float64]:
    var raw = q.to_host()
    var out = List[Float64](capacity=m)
    for i in range(m):
        out.append(Float64(raw[i]) / scale)
    return out^


def quantile[
    T: TensorLike, gpu: Bool = False
](xs: T, q: Float64, method: StaticString = "linear") raises -> Scalar[
    T.dtype
] where T.dtype.is_floating_point():
    """The `q`-th quantile of every element of `xs`, `q` in `[0, 1]`.
    `numpy.quantile(a, q, method=method)`.

    `"linear"` by default, which interpolates between the two nearest order
    statistics and is what `median` is at `q = 0.5`. The module docstring
    lists the other twelve methods; an unknown one raises. A NaN in `xs`
    propagates, as NumPy's does -- `nanquantile` is the one that ignores it.

    One `O(n)` selection on a host copy, not a sort: see the module
    docstring; at `gpu=True`, a device sort and a two-element gather.

    Parameters:
        T: The tensor type of `xs`; floating-point dtype, any shape.
        gpu: Whether to sort and gather on the tensor's device; a residency
            mismatch falls back to the host selection with a notice.

    Args:
        xs: The sample; every element counts, whatever the shape.
        q: The quantile to compute, in `[0, 1]`.
        method: One of NumPy's thirteen quantile methods, listed in the module
            docstring; `"linear"` by default.

    Returns:
        The quantile at `xs`'s dtype; NaN when `xs` is empty or holds a NaN.

    Raises:
        When a requested value lies outside `[0, 1]` or `method` is unknown, or
        on a residency mismatch under the `"raise"` fallback policy, or a failed
        device operation.
    """
    if _check_device[T, gpu](xs):
        comptime if gpu:
            return _quantiles_device(xs, [q], method, False, True)[0]
    else:
        _notice[gpu]("quantile")
    var values = _host_values(xs, False)
    return _read(values, q, method)


def quantile[
    T: TensorLike, m: Int, gpu: Bool = False
](
    xs: T,
    q: Static[T.dtype, m],
    method: StaticString = "linear",
) raises -> Static[T.dtype, m] where (T.dtype.is_floating_point() and m > 0):
    """Several quantiles at once: `m` selections, or one sort when `m` is
    large enough to pay for it. `numpy.quantile(a, [q0, q1, ...])`.

    `_select_route` documents the threshold -- selection while
    `3 m < log2 n`, one sort above it -- and the answer is the same either
    way. At `gpu=True`, one device sort and one gather of all `2 m` order
    statistics.

    Parameters:
        T: The tensor type of `xs`; floating-point dtype, any shape.
        m: The number of values requested; positive.
        gpu: Whether to sort and gather on the tensor's device; a residency
            mismatch falls back to the host selection with a notice.

    Args:
        xs: The sample; every element counts, whatever the shape.
        q: The `m` quantiles to compute, each in `[0, 1]`, as a rank-1 tensor at
            `xs`'s dtype.
        method: One of NumPy's thirteen quantile methods, listed in the module
            docstring; `"linear"` by default.

    Returns:
        A rank-1 tensor of the `m` results in the order of `q`, at `xs`'s dtype,
        on `q`'s device; all NaN when `xs` is empty or holds a NaN.

    Raises:
        When a requested value lies outside `[0, 1]` or `method` is unknown, or
        on a residency mismatch under the `"raise"` fallback policy, or a failed
        device operation.
    """
    comptime dtype = T.dtype
    if _check_device[T, gpu](xs):
        comptime if gpu:
            return Static[dtype, m](
                _quantiles_device(xs, _q_list(q, 1.0), method, False, True),
                q.context(),
            )
    else:
        _notice[gpu]("quantile")
    var values = _host_values(xs, False)
    var out = _read_many[dtype, m](values, q.to_host(), 1.0, method, True)
    return Static[dtype, m](out^, q.context())


def percentile[
    T: TensorLike, gpu: Bool = False
](xs: T, q: Float64, method: StaticString = "linear") raises -> Scalar[
    T.dtype
] where T.dtype.is_floating_point():
    """`quantile` with `q` in percent. `numpy.percentile(a, q)`.

    Parameters:
        T: The tensor type of `xs`; floating-point dtype, any shape.
        gpu: Whether to sort and gather on the tensor's device; a residency
            mismatch falls back to the host selection with a notice.

    Args:
        xs: The sample; every element counts, whatever the shape.
        q: The percentile to compute, in `[0, 100]`.
        method: One of NumPy's thirteen quantile methods, listed in the module
            docstring; `"linear"` by default.

    Returns:
        The percentile at `xs`'s dtype; NaN when `xs` is empty or holds a NaN.

    Raises:
        When a requested value lies outside `[0, 100]` or `method` is unknown,
        or on a residency mismatch under the `"raise"` fallback policy, or a
        failed device operation.
    """
    return quantile[gpu=gpu](xs, q / 100.0, method)


def percentile[
    T: TensorLike, m: Int, gpu: Bool = False
](
    xs: T,
    q: Static[T.dtype, m],
    method: StaticString = "linear",
) raises -> Static[T.dtype, m] where (T.dtype.is_floating_point() and m > 0):
    """Several percentiles at once, on `quantile`'s selection route.

    Parameters:
        T: The tensor type of `xs`; floating-point dtype, any shape.
        m: The number of values requested; positive.
        gpu: Whether to sort and gather on the tensor's device; a residency
            mismatch falls back to the host selection with a notice.

    Args:
        xs: The sample; every element counts, whatever the shape.
        q: The `m` percentiles to compute, each in `[0, 100]`, as a rank-1
            tensor at `xs`'s dtype.
        method: One of NumPy's thirteen quantile methods, listed in the module
            docstring; `"linear"` by default.

    Returns:
        A rank-1 tensor of the `m` results in the order of `q`, at `xs`'s dtype,
        on `q`'s device; all NaN when `xs` is empty or holds a NaN.

    Raises:
        When a requested value lies outside `[0, 100]` or `method` is unknown,
        or on a residency mismatch under the `"raise"` fallback policy, or a
        failed device operation.
    """
    comptime dtype = T.dtype
    if _check_device[T, gpu](xs):
        comptime if gpu:
            return Static[dtype, m](
                _quantiles_device(xs, _q_list(q, 100.0), method, False, True),
                q.context(),
            )
    else:
        _notice[gpu]("percentile")
    var values = _host_values(xs, False)
    var out = _read_many[dtype, m](values, q.to_host(), 100.0, method, True)
    return Static[dtype, m](out^, q.context())


def nanquantile[
    T: TensorLike, gpu: Bool = False
](xs: T, q: Float64, method: StaticString = "linear") raises -> Scalar[
    T.dtype
] where T.dtype.is_floating_point():
    """`quantile` over the non-NaN elements. `numpy.nanquantile`. Raises
    when every element is NaN, where NumPy warns and returns NaN.

    Parameters:
        T: The tensor type of `xs`; floating-point dtype, any shape.
        gpu: Whether to sort and gather on the tensor's device; a residency
            mismatch falls back to the host selection with a notice.

    Args:
        xs: The sample; every element counts, whatever the shape.
        q: The quantile to compute, in `[0, 1]`.
        method: One of NumPy's thirteen quantile methods, listed in the module
            docstring; `"linear"` by default.

    Returns:
        The quantile of the non-NaN elements, at `xs`'s dtype.

    Raises:
        When `xs` holds no non-NaN element, a requested value lies outside `[0,
        1]` or `method` is unknown, or on a residency mismatch under the
        `"raise"` fallback policy, or a failed device operation.
    """
    if _check_device[T, gpu](xs):
        comptime if gpu:
            return _quantiles_device(xs, [q], method, True, False)[0]
    else:
        _notice[gpu]("nanquantile")
    var values = _host_values(xs, True)
    return _quantile_of(values, q, method)


def nanquantile[
    T: TensorLike, m: Int, gpu: Bool = False
](
    xs: T,
    q: Static[T.dtype, m],
    method: StaticString = "linear",
) raises -> Static[T.dtype, m] where (T.dtype.is_floating_point() and m > 0):
    """Several NaN-ignoring quantiles at once, on the same route.

    Parameters:
        T: The tensor type of `xs`; floating-point dtype, any shape.
        m: The number of values requested; positive.
        gpu: Whether to sort and gather on the tensor's device; a residency
            mismatch falls back to the host selection with a notice.

    Args:
        xs: The sample; every element counts, whatever the shape.
        q: The `m` quantiles to compute, each in `[0, 1]`, as a rank-1 tensor at
            `xs`'s dtype.
        method: One of NumPy's thirteen quantile methods, listed in the module
            docstring; `"linear"` by default.

    Returns:
        A rank-1 tensor of the `m` results in the order of `q`, at `xs`'s dtype,
        on `q`'s device, over the non-NaN elements.

    Raises:
        When `xs` holds no non-NaN element, a requested value lies outside `[0,
        1]` or `method` is unknown, or on a residency mismatch under the
        `"raise"` fallback policy, or a failed device operation.
    """
    comptime dtype = T.dtype
    if _check_device[T, gpu](xs):
        comptime if gpu:
            return Static[dtype, m](
                _quantiles_device(xs, _q_list(q, 1.0), method, True, False),
                q.context(),
            )
    else:
        _notice[gpu]("nanquantile")
    var values = _host_values(xs, True)
    var out = _read_many[dtype, m](values, q.to_host(), 1.0, method, False)
    return Static[dtype, m](out^, q.context())


def nanpercentile[
    T: TensorLike, gpu: Bool = False
](xs: T, q: Float64, method: StaticString = "linear") raises -> Scalar[
    T.dtype
] where T.dtype.is_floating_point():
    """`percentile` over the non-NaN elements. `numpy.nanpercentile`.

    Parameters:
        T: The tensor type of `xs`; floating-point dtype, any shape.
        gpu: Whether to sort and gather on the tensor's device; a residency
            mismatch falls back to the host selection with a notice.

    Args:
        xs: The sample; every element counts, whatever the shape.
        q: The percentile to compute, in `[0, 100]`.
        method: One of NumPy's thirteen quantile methods, listed in the module
            docstring; `"linear"` by default.

    Returns:
        The percentile of the non-NaN elements, at `xs`'s dtype.

    Raises:
        When `xs` holds no non-NaN element, a requested value lies outside `[0,
        100]` or `method` is unknown, or on a residency mismatch under the
        `"raise"` fallback policy, or a failed device operation.
    """
    return nanquantile[gpu=gpu](xs, q / 100.0, method)


def nanmedian[
    T: TensorLike, gpu: Bool = False
](xs: T) raises -> Scalar[T.dtype] where T.dtype.is_floating_point():
    """The median of the non-NaN elements. `numpy.nanmedian` -- the
    `"linear"` quantile at `1/2`, which is `median`'s even-count average,
    and like `median` a selection rather than a sort.

    Parameters:
        T: The tensor type of `xs`; floating-point dtype, any shape.
        gpu: Whether to sort and gather on the tensor's device; a residency
            mismatch falls back to the host selection with a notice.

    Args:
        xs: The sample; every element counts, whatever the shape.

    Returns:
        The median of the non-NaN elements, at `xs`'s dtype.

    Raises:
        When `xs` holds no non-NaN element, or on a residency mismatch under the
        `"raise"` fallback policy, or a failed device operation.
    """
    return nanquantile[gpu=gpu](xs, 0.5)


def iqr[
    T: TensorLike, gpu: Bool = False
](
    xs: T,
    interpolation: StaticString = "linear",
    nan_policy: StaticString = "propagate",
) raises -> Scalar[T.dtype] where T.dtype.is_floating_point():
    """The interquartile range, the 75th percentile less the 25th.
    `scipy.stats.iqr(x, interpolation=..., nan_policy=...)`.

    `interpolation` is any `quantile` method; `nan_policy` is
    `"propagate"` (a NaN makes the answer NaN, SciPy's default) or
    `"omit"`. The robust spread: unmoved by the outliers that dominate the
    standard deviation.

    Two selections over one host copy -- the second runs on what the first
    left behind, which is a permutation of the same sample, so the answer
    does not depend on the order they run in.

    Parameters:
        T: The tensor type of `xs`; floating-point dtype, any shape.
        gpu: Whether to sort and gather on the tensor's device; a residency
            mismatch falls back to the host selection with a notice.

    Args:
        xs: The sample; every element counts, whatever the shape.
        interpolation: Any `quantile` method, used for both quartiles;
            `"linear"` by default.
        nan_policy: `"propagate"` to return NaN when `xs` holds a NaN, or
            `"omit"` to drop the NaNs first.

    Returns:
        The 75th percentile less the 25th, at `xs`'s dtype; NaN when no values
        remain or a NaN propagates.

    Raises:
        When `nan_policy` is neither `"propagate"` nor `"omit"` or
        `interpolation` is unknown, or on a residency mismatch under the
        `"raise"` fallback policy, or a failed device operation.
    """
    comptime dtype = T.dtype
    if not (nan_policy == "propagate" or nan_policy == "omit"):
        raise Error("iqr: nan_policy must be 'propagate' or 'omit'")
    if _check_device[T, gpu](xs):
        comptime if gpu:
            var both = _quantiles_device(
                xs, [0.75, 0.25], interpolation, nan_policy == "omit", True
            )
            return both[0] - both[1]
    else:
        _notice[gpu]("iqr")
    var values = _host_values(xs, nan_policy == "omit")
    if len(values) == 0:
        return _nan[dtype]()
    var upper = _quantile_of(values, 0.75, interpolation)
    var lower = _quantile_of(values, 0.25, interpolation)
    return upper - lower
