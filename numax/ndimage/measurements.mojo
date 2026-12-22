"""Connected-component labeling over `Tensor`: `label`, SciPy's
`scipy.ndimage.label`.

**Tier 2.** Minimum-label propagation with pointer jumping, on the input's
device at `gpu=True`: every foreground element starts labeled with its own
flat index, and each round takes the smallest label among itself and its
neighbors, then replaces its label by that pixel's label (the jump that
makes long components converge in a logarithmic number of rounds rather
than in their diameter). A round is one launch; the host reads one
changed-flag maximum per round to stop. At the fixed point every
component carries the flat index of its first element in raster order,
which is exactly the order SciPy numbers components in, so a scan over
the components' roots renumbers them `1, 2, ...` to match.

Connectivity is SciPy's `generate_binary_structure(rank, connectivity)`:
neighbors whose offsets are each in `{-1, 0, 1}` with at most
`connectivity` of them nonzero -- faces at `1`, all `3^rank - 1` at
`rank`.

## The MAX gate

Nothing: MAX has no connected-component labeling. **Extend.**
"""

from numax.core._repr import write_struct
from numax.core.rowwise import RowCoord
from layout import Coord, coord_to_index_list
from max.gpu.host import DeviceContext
from layout.layout import row_major
from numax.core._drive import elementwise

from ..core.rowwise import reduce_all
from ..core.tensorlike import TensorLike
from ..core.tensor import (
    Dynamic,
    _dyn_shape,
    _dyn_shape_from,
    _same_order,
    _scan_device,
)


def _target[gpu: Bool]() -> StaticString:
    comptime if gpu:
        return "gpu"
    else:
        return "cpu"


struct Labeled[rank: Int](Movable, Writable):
    """What `label` returns: SciPy's `(labeled_array, num_features)`."""

    var labels: Dynamic[DType.int32, Self.rank]
    """`0` for background, `1 .. num_features` for the components."""
    var num_features: Int
    """How many components."""

    def __init__(
        out self, var labels: Dynamic[DType.int32, Self.rank], num_features: Int
    ):
        """Build from the parts.

        Args:
            labels: The labeled array.
            num_features: The component count.
        """
        self.labels = labels^
        self.num_features = num_features

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


def _renumber_labels[
    rank: Int, gpu: Bool
](
    lab: Dynamic[DType.int32, 1],
    dims: SIMD[DType.int64, 8],
    count: Int,
    ctx: DeviceContext.Unknown,
) raises -> Labeled[rank]:
    # Roots are the elements whose label is their own index; their
    # running count renumbers every component in raster order.
    var roots = Dynamic[DType.int32, 1](row_major(_dyn_shape[1](count)), ctx)
    var rp = roots.tile()
    var lp2 = lab.tile()

    @always_inline
    def mark[w: Int, alignment: Int = 1](coord: Coord) {var rp, var lp2}:
        var i = coord_to_index_list(coord)[0]
        rp.unsafe_ptr()[unsafe_offset=i] = Int32(1) if lp2.unsafe_ptr()[
            unsafe_offset=i
        ] == Int32(i + 1) else Int32(0)

    elementwise[simd_width=1, target=_target[gpu]()](mark, Coord(count), ctx)
    ctx.synchronize()
    var ranks: Dynamic[DType.int32, 1]
    var total: Int
    comptime if gpu:
        ranks = _scan_device["sum"](
            roots, row_major(_dyn_shape[1](count)), count, 1
        )
        total = Int(ranks.to_host()[count - 1])
    else:
        var host = roots.to_host()
        var running = Int32(0)
        for j in range(count):
            running += host[j]
            host[j] = running
        total = Int(running)
        ranks = Dynamic[DType.int32, 1](row_major(_dyn_shape[1](count)), ctx)
        ranks.copy_from_host(host^)
    var out = Dynamic[DType.int32, 1](row_major(_dyn_shape[1](count)), ctx)
    var kp = ranks.tile()
    var op = out.tile()
    var lp3 = lab.tile()

    @always_inline
    def renumber[
        w: Int, alignment: Int = 1
    ](coord: Coord) {var kp, var op, var lp3}:
        var i = coord_to_index_list(coord)[0]
        var l = Int(lp3.unsafe_ptr()[unsafe_offset=i])
        op.unsafe_ptr()[unsafe_offset=i] = kp.unsafe_ptr()[
            unsafe_offset=l - 1
        ] if l != 0 else Int32(0)

    elementwise[simd_width=1, target=_target[gpu]()](
        renumber, Coord(count), ctx
    )
    ctx.synchronize()
    var extents = List[Int](capacity=rank)
    for a in range(rank):
        extents.append(Int(dims[a]))
    var shaped = Dynamic[DType.int32, rank](
        out._buffer,
        row_major(_dyn_shape_from[rank](extents)),
        out._ctx,
        out.host_addressable,
    )
    return Labeled[rank](shaped^, total)


def label[
    T: TensorLike, gpu: Bool = False
](input: T, connectivity: Int = 1) raises -> Labeled[T.LayoutType.rank] where (
    T.LayoutType.rank >= 1 and T.LayoutType.rank <= 8
):
    """Label the connected components of the nonzero elements of `input`.
    `scipy.ndimage.label(input, structure=generate_binary_structure(rank,
    connectivity))`.

    Parameters:
        T: The tensor type of `input`, rank 1 to 8.
        gpu: Whether to label on the input's device.

    Args:
        input: The array; nonzero elements are foreground.
        connectivity: `1` joins elements sharing a face, `rank` elements
            sharing any corner.

    Returns:
        A `Labeled` with the `int32` labels, SciPy's numbering, and the
        component count.

    Raises:
        On a connectivity outside `[1, rank]`, or a device failure.
    """
    comptime rank = T.LayoutType.rank
    if connectivity < 1 or connectivity > rank:
        raise Error(
            "label: connectivity must be in [1, ", rank, "], got ", connectivity
        )
    var dims = SIMD[DType.int64, 8](1)
    comptime for a in range(rank):
        dims[a] = Int64(input.dim_at(a))
    var strides = SIMD[DType.int64, 8](1)
    for a in range(rank - 2, -1, -1):
        strides[a] = strides[a + 1] * dims[a + 1]
    var count = input.size()
    var src = _same_order(input, row_major(_dyn_shape[1](count)))
    var ctx = src.context()
    var lab = Dynamic[DType.int32, 1](row_major(_dyn_shape[1](count)), ctx)
    var nxt = Dynamic[DType.int32, 1](row_major(_dyn_shape[1](count)), ctx)
    var flags = Dynamic[DType.int32, 1](row_major(_dyn_shape[1](count)), ctx)
    var sp = src.tile().unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var lp = lab.tile()

    @always_inline
    def seed[w: Int, alignment: Int = 1](coord: Coord) {var sp, var lp}:
        var i = coord_to_index_list(coord)[0]
        lp.unsafe_ptr()[unsafe_offset=i] = Int32(i + 1) if sp[
            unsafe_offset=i
        ] != 0 else Int32(0)

    elementwise[simd_width=1, target=_target[gpu]()](seed, Coord(count), ctx)
    ctx.synchronize()

    var neighbors = 1
    for _ in range(rank):
        neighbors *= 3
    while True:
        var ap = lab.tile()
        var bp = nxt.tile()
        var fp = flags.tile()

        @always_inline
        def step[
            w: Int, alignment: Int = 1
        ](coord: Coord) {
            var ap,
            var bp,
            var fp,
            var dims,
            var strides,
            var neighbors,
            var connectivity,
        }:
            var i = coord_to_index_list(coord)[0]
            var own = ap.unsafe_ptr()[unsafe_offset=i]
            var best = own
            if own != 0:
                var at = SIMD[DType.int64, 8](0)
                var rest = i
                comptime for a in range(rank):
                    at[a] = Int64(rest // Int(strides[a]))
                    rest = rest % Int(strides[a])
                for code in range(neighbors):
                    var c = code
                    var nonzero = 0
                    var offset = 0
                    var inside = True
                    comptime for a in range(rank):
                        var d = c % 3 - 1
                        c //= 3
                        if d != 0:
                            nonzero += 1
                        var j = Int(at[a]) + d
                        if j < 0 or j >= Int(dims[a]):
                            inside = False
                        offset += j * Int(strides[a])
                    if nonzero == 0 or nonzero > connectivity or not inside:
                        continue
                    var other = ap.unsafe_ptr()[unsafe_offset=offset]
                    if other != 0 and other < best:
                        best = other
                # The jump: the label of the pixel the label names.
                var jumped = ap.unsafe_ptr()[unsafe_offset=Int(best) - 1]
                if jumped != 0 and jumped < best:
                    best = jumped
            bp.unsafe_ptr()[unsafe_offset=i] = best
            fp.unsafe_ptr()[unsafe_offset=i] = Int32(
                1
            ) if best != own else Int32(0)

        elementwise[simd_width=1, target=_target[gpu]()](
            step, Coord(count), ctx
        )
        ctx.synchronize()
        var changed: Int
        comptime if gpu:
            var peak = Dynamic[DType.int32, 1](row_major(_dyn_shape[1](1)), ctx)

            @always_inline
            def identity[
                ww: Int
            ](tile: SIMD[DType.int32, ww], idx: RowCoord[1]) {} -> SIMD[
                DType.int32, ww
            ]:
                return tile

            reduce_all[monoid="max", gpu=True](
                flags.tile(), peak.tile(), identity, count, Optional(ctx)
            )
            changed = Int(peak.to_host()[0])
        else:
            var host = flags.to_host()
            changed = 0
            for j in range(count):
                if host[j] != 0:
                    changed = 1
                    break
        if changed == 0:
            break
        swap(lab, nxt)

    _ = src^
    return _renumber_labels[rank, gpu](lab, dims, count, ctx)


struct BoundingBox(Copyable, Movable, Writable):
    """Bounding box for one labeled object returned by `find_objects`.

    For an object present in `labels`, `present == True` and axis `a` spans the
    half-open slice `[starts[a], stops[a])`, matching Python's
    `slice(starts[a], stops[a])` in `scipy.ndimage.find_objects`.
    """

    var starts: List[Int]
    var stops: List[Int]
    var present: Bool

    def __init__(
        out self, var starts: List[Int], var stops: List[Int], present: Bool
    ):
        self.starts = starts^
        self.stops = stops^
        self.present = present

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


def sum_labels[
    T: TensorLike, L: TensorLike
](
    input: T,
    labels: L,
    index: Optional[List[Int]] = None,
) raises -> Dynamic[T.dtype, 1] where (
    T.dtype.is_floating_point()
    and T.LayoutType.rank == L.LayoutType.rank
    and T.LayoutType.rank >= 1
    and T.LayoutType.rank <= 8
):
    """Sum the values of `input` over each labeled region.
    `scipy.ndimage.sum_labels(input, labels, index)`.

    If `index` is `None`, sums over labels `1 .. max(labels)` (returns an empty
    length-0 tensor if no positive labels exist). If `index` is provided,
    returns one sum per requested label in the given order.

    Parameters:
        T: The tensor type of `input`, floating point.
        L: The tensor type of `labels`, same rank as `input`.

    Args:
        input: Value array.
        labels: Integer/numeric label array of the same shape as `input`.
        index: Optional list of label values to sum over.

    Returns:
        1-D tensor of per-label sums.

    Raises:
        If `input` and `labels` shapes do not match.
    """
    comptime dtype = T.dtype
    comptime rank = T.LayoutType.rank
    var count = input.size()
    comptime for a in range(rank):
        if input.dim_at(a) != labels.dim_at(a):
            raise Error("sum_labels: input and labels shapes must match")
    var vals = input.to_host()
    var labs = labels.to_host()

    var max_lab = 0
    for i in range(count):
        var lv = Int(labs[i])
        if lv > max_lab:
            max_lab = lv

    var target_idx: List[Int]
    if Bool(index):
        target_idx = index.value().copy()
    else:
        target_idx = List[Int](capacity=max_lab)
        for k in range(1, max_lab + 1):
            target_idx.append(k)

    var m = len(target_idx)
    var acc = List[Float64](length=max_lab + 1, fill=0.0)
    for i in range(count):
        var lv = Int(labs[i])
        if lv >= 0 and lv <= max_lab:
            acc[lv] += Float64(vals[i])

    var out_list = List[Scalar[dtype]](capacity=m)
    for j in range(m):
        var lbl = target_idx[j]
        if lbl >= 0 and lbl <= max_lab:
            out_list.append(Scalar[dtype](acc[lbl]))
        else:
            out_list.append(Scalar[dtype](0))
    var out = Dynamic[dtype, 1](row_major(_dyn_shape[1](m)), input.context())
    if m > 0:
        out.copy_from_host(out_list^)
    return out^


def center_of_mass[
    T: TensorLike
](input: T) raises -> Dynamic[DType.float64, 1] where (
    T.dtype.is_floating_point()
    and T.LayoutType.rank >= 1
    and T.LayoutType.rank <= 8
):
    """Center of mass of the whole array `input`.
    `scipy.ndimage.center_of_mass(input)`.

    Parameters:
        T: The tensor type of `input`, rank 1 to 8, floating point.

    Args:
        input: Mass/intensity array.

    Returns:
        1-D `float64` tensor of length `rank` holding the centroid coordinates.

    Raises:
        On device failure.
    """
    comptime rank = T.LayoutType.rank
    var dims = SIMD[DType.int64, 8](1)
    comptime for a in range(rank):
        dims[a] = Int64(input.dim_at(a))
    var strides = SIMD[DType.int64, 8](1)
    for a in range(rank - 2, -1, -1):
        strides[a] = strides[a + 1] * dims[a + 1]

    var count = input.size()
    var vals = input.to_host()
    var total_mass = 0.0
    var moments = List[Float64](length=rank, fill=0.0)
    for i in range(count):
        var w = Float64(vals[i])
        total_mass += w
        var rest = i
        comptime for a in range(rank):
            var coord = rest // Int(strides[a])
            rest = rest % Int(strides[a])
            moments[a] += w * Float64(coord)
    for a in range(rank):
        moments[a] = (
            moments[a] / total_mass if total_mass != 0.0 else Float64.max * 0.0
        )
    var out = Dynamic[DType.float64, 1](
        row_major(_dyn_shape[1](rank)), input.context()
    )
    out.copy_from_host(moments^)
    return out^


def center_of_mass[
    T: TensorLike, L: TensorLike
](
    input: T,
    labels: L,
    index: Optional[List[Int]] = None,
) raises -> Dynamic[DType.float64, 2] where (
    T.dtype.is_floating_point()
    and T.LayoutType.rank == L.LayoutType.rank
    and T.LayoutType.rank >= 1
    and T.LayoutType.rank <= 8
):
    """Center of mass of each labeled region in `input`.
    `scipy.ndimage.center_of_mass(input, labels, index)`.

    Parameters:
        T: The tensor type of `input`, rank 1 to 8, floating point.
        L: The tensor type of `labels`, same rank as `input`.

    Args:
        input: Mass/intensity array.
        labels: Label array of the same shape as `input`.
        index: Optional list of labels to measure (defaults to `1 .. max(labels)`).

    Returns:
        2-D `float64` tensor of shape `(num_labels, rank)` with row `j` holding
        the centroid coordinates of `index[j]`.

    Raises:
        If `input` and `labels` shapes do not match.
    """
    comptime rank = T.LayoutType.rank
    var dims = SIMD[DType.int64, 8](1)
    comptime for a in range(rank):
        if input.dim_at(a) != labels.dim_at(a):
            raise Error("center_of_mass: input and labels shapes must match")
        dims[a] = Int64(input.dim_at(a))
    var strides = SIMD[DType.int64, 8](1)
    for a in range(rank - 2, -1, -1):
        strides[a] = strides[a + 1] * dims[a + 1]

    var count = input.size()
    var vals = input.to_host()
    var labs = labels.to_host()

    var max_lab = 0
    for i in range(count):
        var lv = Int(labs[i])
        if lv > max_lab:
            max_lab = lv

    var target_idx: List[Int]
    if Bool(index):
        target_idx = index.value().copy()
    else:
        target_idx = List[Int](capacity=max_lab)
        for k in range(1, max_lab + 1):
            target_idx.append(k)

    var masses = List[Float64](length=max_lab + 1, fill=0.0)
    var moments = List[Float64](length=(max_lab + 1) * rank, fill=0.0)
    for i in range(count):
        var lv = Int(labs[i])
        if lv < 0 or lv > max_lab:
            continue
        var w = Float64(vals[i])
        masses[lv] += w
        var rest = i
        comptime for a in range(rank):
            var coord = rest // Int(strides[a])
            rest = rest % Int(strides[a])
            moments[lv * rank + a] += w * Float64(coord)

    var m = len(target_idx)
    var out_vals = List[Float64](capacity=m * rank)
    for j in range(m):
        var lbl = target_idx[j]
        var mass = masses[lbl] if (lbl >= 0 and lbl <= max_lab) else 0.0
        for a in range(rank):
            if lbl >= 0 and lbl <= max_lab and mass != 0.0:
                out_vals.append(moments[lbl * rank + a] / mass)
            else:
                out_vals.append(Float64.max * 0.0)
    var out = Dynamic[DType.float64, 2](
        row_major(_dyn_shape[2](m, rank)), input.context()
    )
    if m > 0:
        out.copy_from_host(out_vals^)
    return out^


def find_objects[
    L: TensorLike
](labels: L, max_label: Int = 0) raises -> List[BoundingBox] where (
    L.LayoutType.rank >= 1 and L.LayoutType.rank <= 8
):
    """Find axis-aligned bounding boxes of labeled objects `1 .. max_label`.
    `scipy.ndimage.find_objects(input, max_label=max_label)`.

    Parameters:
        L: The tensor type of `labels`, rank 1 to 8.

    Args:
        labels: Integer label array (`0` is background; positive labels are
            objects).
        max_label: Maximum label to search for (`0` uses `max(labels)`).

    Returns:
        A `List[BoundingBox]` of length `max_label` where entry `k - 1` gives
        the half-open slice `[starts[a], stops[a])` along each axis for label
        `k` (or `present == False` if label `k` does not appear).
    """
    comptime rank = L.LayoutType.rank
    var dims = SIMD[DType.int64, 8](1)
    comptime for a in range(rank):
        dims[a] = Int64(labels.dim_at(a))
    var strides = SIMD[DType.int64, 8](1)
    for a in range(rank - 2, -1, -1):
        strides[a] = strides[a + 1] * dims[a + 1]

    var count = labels.size()
    var labs = labels.to_host()

    var limit = max_label
    if limit <= 0:
        limit = 0
        for i in range(count):
            var lv = Int(labs[i])
            if lv > limit:
                limit = lv

    var seen = List[Bool](length=limit, fill=False)
    var mins = List[Int](length=limit * rank, fill=0)
    var maxs = List[Int](length=limit * rank, fill=0)

    for i in range(count):
        var lv = Int(labs[i])
        if lv < 1 or lv > limit:
            continue
        var idx = lv - 1
        var rest = i
        if not seen[idx]:
            seen[idx] = True
            comptime for a in range(rank):
                var c = rest // Int(strides[a])
                rest = rest % Int(strides[a])
                mins[idx * rank + a] = c
                maxs[idx * rank + a] = c + 1
        else:
            comptime for a in range(rank):
                var c = rest // Int(strides[a])
                rest = rest % Int(strides[a])
                if c < mins[idx * rank + a]:
                    mins[idx * rank + a] = c
                if c + 1 > maxs[idx * rank + a]:
                    maxs[idx * rank + a] = c + 1

    var result = List[BoundingBox](capacity=limit)
    for idx in range(limit):
        var st = List[Int](capacity=rank)
        var sp = List[Int](capacity=rank)
        for a in range(rank):
            st.append(mins[idx * rank + a])
            sp.append(maxs[idx * rank + a])
        result.append(BoundingBox(st^, sp^, seen[idx]))
    return result^
