"""Einstein summation (`einsum`) and contraction path planning (`einsum_path`)
lowered to MAX's `linalg.matmul` and `linalg.bmm.batched_matmul`.

Supports both compile-time subscript strings (`einsum["ij,jk->ik"](a, b)`)
and runtime strings (`einsum("ij,jk->ik", a, b)`), explicit `->` and implicit
NumPy output ordering, repeated indices (traces `"ii->"`, diagonals `"ii->i"`),
transposes, reductions, outer/inner products, batched matrix multiplies
(`"bij,bjk->bik"`), multi-axis tensor contractions (`"ijkl,klmn->ijmn"`), and
ellipsis (`"...ij,...jk->...ik"`).

A contraction of two operands is one MAX `linalg.matmul`, or one
`linalg.bmm.batched_matmul` when an index is shared by both and kept. An
operand already in that product's order is read where it is; any other is
gathered into order first, summed over the indices only it has. All of it
runs on the operands' own device. Operands split between host and device, and
`float64` on a device, contract on the host and return to `a`'s device.
"""

from layout import Coord, TileTensor, row_major
from linalg.bmm import batched_matmul as _max_batched_matmul
from max.gpu.host import DeviceContext
from std.sys.info import simd_width_of
from std.utils import IndexList

from numax.core._drive import (
    _can_auto_gpu,
    _flat_out,
    _FlatIn,
    _launch,
    _max_matmul,
    _precise_matmul,
    _parallel,
    _target,
    _width,
)
from numax.core.rowwise import RowCoord, reduce_all, sum_axis
from numax.core.tensor import Dynamic, _dyn_shape, _dyn_shape_from
from numax.core.tensorlike import TensorLike


# ===========================================================================
# Subscript parsing & ellipsis expansion
# ===========================================================================


struct _ParsedEinsum(Movable):
    var inputs: List[List[Int]]  # label ID per axis per operand
    var output: List[Int]  # label ID per output axis

    def __init__(out self, var inputs: List[List[Int]], var output: List[Int]):
        self.inputs = inputs^
        self.output = output^


def _expand_ellipsis(raw: String, rank: Int, ell_rank: Int) raises -> List[Int]:
    """Expand a single operand/output subscript string into integer label IDs.

    ASCII letters use their byte value (65..122); ellipsis dimensions use
    synthetic negative IDs `-1, -2, ..., -ell_rank` so they never collide with
    named letter indices.
    """
    var bytes = raw.as_bytes()
    var n = len(bytes)
    var out = List[Int]()
    var saw_ell = False
    var i = 0
    while i < n:
        var ch = Int(bytes[i])
        if ch == ord(" ") or ch == ord("\t"):
            i += 1
            continue
        if ch == ord("."):
            if (
                i + 2 >= n
                or Int(bytes[i + 1]) != ord(".")
                or Int(bytes[i + 2]) != ord(".")
            ):
                raise Error("einsum: malformed ellipsis in subscript string")
            if saw_ell:
                raise Error("einsum: multiple ellipses in one operand")
            saw_ell = True
            for e in range(ell_rank):
                out.append(-(e + 1))
            i += 3
            continue
        if (ch >= ord("a") and ch <= ord("z")) or (
            ch >= ord("A") and ch <= ord("Z")
        ):
            out.append(ch)
            i += 1
            continue
        raise Error("einsum: invalid character in subscript string")

    if rank >= 0 and len(out) != rank:
        raise Error(
            "einsum: operand rank (",
            rank,
            ") does not match subscript count (",
            len(out),
            ")",
        )
    return out^


def _count_named_chars(raw: String) raises -> Tuple[Int, Bool]:
    var bytes = raw.as_bytes()
    var n = len(bytes)
    var count = 0
    var has_ell = False
    var i = 0
    while i < n:
        var ch = Int(bytes[i])
        if ch == ord(" ") or ch == ord("\t"):
            i += 1
            continue
        if ch == ord("."):
            if (
                i + 2 >= n
                or Int(bytes[i + 1]) != ord(".")
                or Int(bytes[i + 2]) != ord(".")
            ):
                raise Error("einsum: malformed ellipsis")
            has_ell = True
            i += 3
            continue
        count += 1
        i += 1
    return (count, has_ell)


def _split_subscripts(
    subscripts: String, ranks: List[Int]
) raises -> _ParsedEinsum:
    """Parse `"lhs->rhs"` or implicit `"lhs"` with full ellipsis support."""
    var arrow_opt = subscripts.find("->")
    var lhs: String
    var has_arrow = arrow_opt is not None
    var rhs = String("")
    if has_arrow:
        var arrow_pos = arrow_opt.value()
        lhs = String(subscripts[byte=0:arrow_pos])
        rhs = String(
            subscripts[byte = arrow_pos + 2 : subscripts.byte_length()]
        )
    else:
        lhs = subscripts

    # Split lhs on ','
    var raw_inputs = List[String]()
    var bytes = lhs.as_bytes()
    var start = 0
    for i in range(len(bytes)):
        if Int(bytes[i]) == ord(","):
            raw_inputs.append(String(lhs[byte=start:i]))
            start = i + 1
    raw_inputs.append(String(lhs[byte = start : len(bytes)]))

    if len(raw_inputs) != len(ranks):
        raise Error(
            "einsum: expected ",
            len(raw_inputs),
            " operands from subscript string, got ",
            len(ranks),
        )

    # Determine ellipsis rank across all operands.
    var ell_rank = 0
    for k in range(len(raw_inputs)):
        var info = _count_named_chars(raw_inputs[k])
        if info[1]:
            var need = ranks[k] - info[0]
            if need < 0:
                raise Error(
                    "einsum: operand has too few dimensions for subscripts"
                )
            if need > ell_rank:
                ell_rank = need

    var parsed_inputs = List[List[Int]](capacity=len(raw_inputs))
    for k in range(len(raw_inputs)):
        parsed_inputs.append(
            _expand_ellipsis(raw_inputs[k], ranks[k], ell_rank)
        )

    var parsed_output = List[Int]()
    if has_arrow:
        parsed_output = _expand_ellipsis(rhs, -1, ell_rank)
    else:
        # Implicit NumPy rule: ellipsis dims first, then unique labels that
        # appear exactly once across all inputs in alphabetical order.
        for e in range(ell_rank):
            parsed_output.append(-(e + 1))
        var counts = List[Int](length=128, fill=0)
        for k in range(len(parsed_inputs)):
            for j in range(len(parsed_inputs[k])):
                var lbl = parsed_inputs[k][j]
                if lbl >= 0 and lbl < 128:
                    counts[lbl] += 1
        for c in range(128):
            if counts[c] == 1:
                parsed_output.append(c)

    return _ParsedEinsum(parsed_inputs^, parsed_output^)


# ===========================================================================
# Contraction path planner (`einsum_path`)
# ===========================================================================


struct EinsumPath(Movable):
    """Planned pairwise contraction sequence and FLOP estimates from `einsum_path`.
    """

    var contractions: List[Tuple[Int, Int]]
    var flop_count: Int
    var naive_flops: Int

    def __init__(
        out self,
        var contractions: List[Tuple[Int, Int]],
        flop_count: Int,
        naive_flops: Int,
    ):
        self.contractions = contractions^
        self.flop_count = flop_count
        self.naive_flops = naive_flops


def _label_in(lbl: Int, lst: List[Int]) -> Bool:
    for i in range(len(lst)):
        if lst[i] == lbl:
            return True
    return False


def _unique_union(a: List[Int], b: List[Int]) -> List[Int]:
    var out = List[Int]()
    for i in range(len(a)):
        if not _label_in(a[i], out):
            out.append(a[i])
    for i in range(len(b)):
        if not _label_in(b[i], out):
            out.append(b[i])
    return out^


def _get_dim(lbl: Int, dim_keys: List[Int], dim_vals: List[Int]) -> Int:
    for i in range(len(dim_keys)):
        if dim_keys[i] == lbl:
            return dim_vals[i]
    return 1


def einsum_path(
    subscripts: String, shapes: List[List[Int]]
) raises -> EinsumPath:
    """Greedy minimum-FLOP contraction path planner for N-operand `einsum`.

    Returns the sequence of pairwise operand indices to contract (referencing
    the active list after each contraction removes `(i, j)` and appends the
    intermediate), together with planned and naive FLOP estimates.
    """
    var n_ops = len(shapes)
    var ranks = List[Int](capacity=n_ops)
    for k in range(n_ops):
        ranks.append(len(shapes[k]))
    var parsed = _split_subscripts(subscripts, ranks)

    # Map each label to its extent
    var dim_keys = List[Int]()
    var dim_vals = List[Int]()
    for k in range(n_ops):
        for j in range(len(parsed.inputs[k])):
            var lbl = parsed.inputs[k][j]
            var ext = shapes[k][j]
            var found = False
            for idx in range(len(dim_keys)):
                if dim_keys[idx] == lbl:
                    if dim_vals[idx] != ext:
                        raise Error("einsum_path: mismatched extents for label")
                    found = True
                    break
            if not found:
                dim_keys.append(lbl)
                dim_vals.append(ext)

    # Naive cost: product of all distinct label extents * n_ops
    var naive_flops = n_ops
    for i in range(len(dim_vals)):
        naive_flops *= dim_vals[i]

    var active = List[List[Int]](capacity=n_ops)
    for k in range(n_ops):
        active.append(parsed.inputs[k].copy())

    var contractions = List[Tuple[Int, Int]]()
    var total_flops = 0

    while len(active) > 1:
        var m = len(active)
        var best_i = 0
        var best_j = 1
        var best_cost = -1
        var best_out = List[Int]()

        for i in range(m):
            for j in range(i + 1, m):
                var u = _unique_union(active[i], active[j])
                var cost = 2
                for idx in range(len(u)):
                    cost *= _get_dim(u[idx], dim_keys, dim_vals)

                # Labels kept after contracting (i, j): those appearing in output
                # or in any remaining operand r != i, j.
                var kept = List[Int]()
                for idx in range(len(u)):
                    var lbl = u[idx]
                    var keep = _label_in(lbl, parsed.output)
                    if not keep:
                        for r in range(m):
                            if r != i and r != j and _label_in(lbl, active[r]):
                                keep = True
                                break
                    if keep:
                        kept.append(lbl)

                if best_cost < 0 or cost < best_cost:
                    best_cost = cost
                    best_i = i
                    best_j = j
                    best_out = kept^

        contractions.append((best_i, best_j))
        total_flops += best_cost
        # Build next active list (drop best_i and best_j, append best_out)
        var next_active = List[List[Int]](capacity=m - 1)
        for r in range(m):
            if r != best_i and r != best_j:
                next_active.append(active[r].copy())
        next_active.append(best_out^)
        active = next_active^

    return EinsumPath(contractions^, total_flops, naive_flops)


# ===========================================================================
# Low-level shape / stride / permutation / GEMM lowering helpers
# ===========================================================================


def _shape_of[T: TensorLike](a: T) raises -> List[Int]:
    var s = List[Int](capacity=T.rank)
    for i in range(T.rank):
        s.append(a.dim_at(i))
    return s^


def _index_of(lbl: Int, lst: List[Int]) -> Int:
    for i in range(len(lst)):
        if lst[i] == lbl:
            return i
    return -1


# ===========================================================================
# Contraction kernels, over flat storage on either target
# ===========================================================================


comptime _MAX_AXES = 16
"""Axes one gather addresses, after neighbors that stay adjacent merge."""

comptime _Storage[dtype: DType] = _FlatIn[dtype, ImmUntrackedOrigin]
"""An operand's elements as one run. Untracked, since a contraction reads
either the caller's tensor or a rearranged copy of it; whoever makes a copy
keeps it alive past the launches."""


struct _Axes(Copyable, Movable):
    """What each distinct label of an operand walks: its extent and stride.

    A repeated label walks all of its axes at once, so its stride is their
    sum and a diagonal is an ordinary axis from here on.
    """

    var labels: List[Int]
    var extents: List[Int]
    var strides: List[Int]

    def __init__(out self):
        self.labels = []
        self.extents = []
        self.strides = []

    def add(mut self, label: Int, extent: Int, stride: Int) raises:
        var at = _index_of(label, self.labels)
        if at < 0:
            self.labels.append(label)
            self.extents.append(extent)
            self.strides.append(stride)
            return
        if self.extents[at] != extent:
            raise Error("einsum: mismatched extents on a repeated index")
        self.strides[at] += stride

    @staticmethod
    def dense(labels: List[Int], extents: List[Int]) raises -> Self:
        """The axes of a row-major operand."""
        var strides = List[Int](length=len(labels), fill=1)
        for i in range(len(labels) - 2, -1, -1):
            strides[i] = strides[i + 1] * extents[i + 1]
        var out = Self()
        for i in range(len(labels)):
            out.add(labels[i], extents[i], strides[i])
        return out^

    def extent(self, label: Int) -> Int:
        """`label`'s extent, or 1 when this operand does not have it."""
        var at = _index_of(label, self.labels)
        return self.extents[at] if at >= 0 else 1

    def size(self, labels: List[Int]) -> Int:
        var total = 1
        for i in range(len(labels)):
            total *= self.extent(labels[i])
        return total

    def is_dense_in(self, order: List[Int]) -> Bool:
        """Whether the storage already is row-major over `order`."""
        var expected = 1
        for i in range(len(order) - 1, -1, -1):
            var at = _index_of(order[i], self.labels)
            if self.extents[at] != 1 and self.strides[at] != expected:
                return False
            expected *= self.extents[at]
        return True


def _storage[
    T: TensorLike, //, *, dtype: DType = T.dtype
](a: T) raises -> _Storage[dtype]:
    """`a`'s storage, first element to last, strided or not."""
    var span = 1
    for d in range(T.rank):
        span += (a.dim_at(d) - 1) * a.stride_at(d)
    return _Storage[dtype](
        ptr=a.tile()
        .unsafe_ptr()
        .unsafe_bitcast[Scalar[dtype]]()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUntrackedOrigin](),
        layout=row_major(Coord(max(span, 0))),
    )


def _axes[T: TensorLike](a: T, labels: List[Int]) raises -> _Axes:
    var out = _Axes()
    for d in range(T.rank):
        out.add(labels[d], a.dim_at(d), a.stride_at(d))
    return out^


def _flat_tensor[
    dtype: DType
](n: Int, ctx: DeviceContext.Unknown) raises -> Dynamic[dtype, 1]:
    return Dynamic[dtype, 1]._uninitialized(ctx, row_major(_dyn_shape[1](n)))


@always_inline
def _offset[
    index_dtype: DType
](
    index: Int,
    extents: IndexList[_MAX_AXES],
    strides: IndexList[_MAX_AXES],
    rank: Int,
) -> Int:
    """Where the `index`-th cell of the first `rank` axes is stored."""
    var rest = Scalar[index_dtype](index)
    var at = 0
    for k in range(rank):
        var d = rank - 1 - k
        var extent = Scalar[index_dtype](extents[d])
        var next = rest // extent
        at += Int(rest - next * extent) * strides[d]
        rest = next
    return at


def _gather[
    dtype: DType, gpu: Bool
](
    x: _Storage[dtype],
    axes: _Axes,
    order: List[Int],
    ctx: DeviceContext.Unknown,
) raises -> Dynamic[dtype, 1]:
    """`x` as a row-major run over the labels of `order`."""
    var rank = 0
    var extents = IndexList[_MAX_AXES](1)
    var strides = IndexList[_MAX_AXES](0)
    var total = 1
    for i in range(len(order)):
        var at = _index_of(order[i], axes.labels)
        var extent = axes.extents[at]
        var stride = axes.strides[at]
        total *= extent
        if extent == 1:
            continue
        # One axis with the last when the pair is walked as a run.
        if rank > 0 and strides[rank - 1] == extent * stride:
            extents[rank - 1] *= extent
            strides[rank - 1] = stride
            continue
        if rank == _MAX_AXES:
            raise Error("einsum: more than ", _MAX_AXES, " separate axes")
        extents[rank] = extent
        strides[rank] = stride
        rank += 1

    var out = _flat_tensor[dtype](total, ctx)
    var dst = _flat_out(out)

    comptime if gpu:
        var narrow = total <= Int(UInt32.max)

        @always_inline
        def cell[
            w: Int, alignment: Int = 1
        ](i: Coord) {
            var x, var dst, var extents, var strides, var rank, var narrow
        }:
            var index = Int(i[0].value())
            # A device divides 64-bit integers in software.
            var at = _offset[DType.uint32](
                index, extents, strides, rank
            ) if narrow else _offset[DType.uint64](
                index, extents, strides, rank
            )
            dst.store[1](i, x[Coord(at)])

        _launch[gpu=True, lanes=1](cell, total, ctx)
    else:
        var inner = extents[max(rank - 1, 0)]
        var step = strides[max(rank - 1, 0)]
        var rows = total // max(inner, 1)

        def row(
            r: Int,
        ) {
            var x,
            var dst,
            var extents,
            var strides,
            var rank,
            var inner,
            var step,
        }:
            var base = _offset[DType.uint64](r, extents, strides, rank - 1)
            var j = 0
            if step == 1:
                comptime lanes = simd_width_of[dtype]()
                while j + lanes <= inner:
                    dst.store[lanes](
                        Coord(r * inner + j), x.load[lanes](Coord(base + j))
                    )
                    j += lanes
            while j < inner:
                dst.store[1](Coord(r * inner + j), x[Coord(base + j * step)])
                j += 1

        _parallel(row, rows, total)
    return out^


def _row_sums[
    dtype: DType, gpu: Bool
](
    x: _Storage[dtype], rows: Int, cols: Int, ctx: DeviceContext.Unknown
) raises -> Dynamic[dtype, 1]:
    """The sum of each row of a dense `rows x cols`."""
    var out = _flat_tensor[dtype](rows, ctx)
    if rows == 1:

        @always_inline
        def same[
            w: Int
        ](tile: SIMD[dtype, w], idx: RowCoord[1]) {} -> SIMD[dtype, w]:
            return tile

        reduce_all[monoid="sum", gpu=gpu](
            x, _flat_out(out), same, cols, Optional(ctx)
        )
    else:
        sum_axis[axis=1, gpu=gpu](
            TileTensor(x.unsafe_ptr(), row_major(Coord(rows, cols))),
            _flat_out(out),
            Optional(ctx),
        )
    return out^


def _arranged[
    dtype: DType, gpu: Bool
](
    x: _Storage[dtype],
    axes: _Axes,
    order: List[Int],
    ctx: DeviceContext.Unknown,
) raises -> Optional[Dynamic[dtype, 1]]:
    """`x` summed over the labels `order` leaves out and laid out row-major
    over the rest; `None` when the storage already is that."""
    var summed = List[Int]()
    for i in range(len(axes.labels)):
        if not _label_in(axes.labels[i], order):
            summed.append(axes.labels[i])
    var full = order.copy()
    full.extend(summed.copy())
    var dense = axes.is_dense_in(full)
    if len(summed) == 0:
        if dense:
            return None
        return _gather[dtype, gpu](x, axes, full, ctx)
    var rows = axes.size(order)
    var cols = axes.size(summed)
    if dense:
        return _row_sums[dtype, gpu](x, rows, cols, ctx)
    var gathered = _gather[dtype, gpu](x, axes, full, ctx)
    var out = _row_sums[dtype, gpu](_storage(gathered), rows, cols, ctx)
    _ = gathered^
    return out^


def _products[
    dtype: DType, gpu: Bool
](
    x: _Storage[dtype],
    y: _Storage[dtype],
    batch: Int,
    m: Int,
    n: Int,
    ctx: DeviceContext.Unknown,
) raises -> Dynamic[dtype, 1]:
    """`x[b, i] * y[b, j]` over `batch x m x n`: the product with nothing to
    sum, from an elementwise one at `m = n = 1` to an outer one at
    `batch = 1`."""
    var out = _flat_tensor[dtype](batch * m * n, ctx)
    var dst = _flat_out(out)
    if m == 1 and n == 1:

        @always_inline
        def times[w: Int, alignment: Int = 1](i: Coord) {var x, var y, var dst}:
            dst.store[w](i, x.load[w](i) * y.load[w](i))

        _launch[gpu=gpu, lanes=_width[dtype, gpu]()](times, batch, ctx)
        return out^

    comptime if gpu:

        @always_inline
        def cell[
            w: Int, alignment: Int = 1
        ](i: Coord) {var x, var y, var dst, var m, var n}:
            var row = Int(i[0].value()) // n
            var j = Int(i[0].value()) % n
            dst.store[1](i, x[Coord(row)] * y[Coord(row // m * n + j)])

        _launch[gpu=True, lanes=1](cell, batch * m * n, ctx)
    else:

        def scaled(row: Int) {var x, var y, var dst, var m, var n}:
            comptime lanes = simd_width_of[dtype]()
            var scale = x[Coord(row)]
            var base = row // m * n
            var j = 0
            while j + lanes <= n:
                dst.store[lanes](
                    Coord(row * n + j), scale * y.load[lanes](Coord(base + j))
                )
                j += lanes
            while j < n:
                dst.store[1](Coord(row * n + j), scale * y[Coord(base + j)])
                j += 1

        _parallel(scaled, batch * m, batch * m * n)
    return out^


def _matrix_products[
    dtype: DType, gpu: Bool, use_tf32: Bool
](
    x: _Storage[dtype],
    y: _Storage[dtype],
    batch: Int,
    m: Int,
    k: Int,
    n: Int,
    ctx: DeviceContext.Unknown,
) raises -> Dynamic[dtype, 1]:
    """`batch` products of a dense `m x k` and a dense `k x n`."""
    if k == 1:
        return _products[dtype, gpu](x, y, batch, m, n, ctx)
    if m == 1 and n == 1:
        var terms = _products[dtype, gpu](x, y, batch * k, 1, 1, ctx)
        var sums = _row_sums[dtype, gpu](_storage(terms), batch, k, ctx)
        _ = terms^
        return sums^

    var out = _flat_tensor[dtype](batch * m * n, ctx)
    var c = _flat_out(out).unsafe_ptr()
    var a = x.unsafe_ptr().unsafe_mut_cast[True]()
    var b = y.unsafe_ptr().unsafe_mut_cast[True]()
    if batch == 1:
        var c2 = TileTensor(c, row_major(Coord(m, n)))
        var a2 = TileTensor(a, row_major(Coord(m, k)))
        var b2 = TileTensor(b, row_major(Coord(k, n)))
        comptime if use_tf32:
            _max_matmul[target=_target[gpu]()](c2, a2, b2, ctx)
        else:
            _precise_matmul[target=_target[gpu]()](c2, a2, b2, ctx)
        return out^
    var c3 = TileTensor(c, row_major(Coord(batch, m, n)))
    var a3 = TileTensor(a, row_major(Coord(batch, m, k)))
    var b3 = TileTensor(b, row_major(Coord(batch, k, n)))
    comptime if gpu:
        _max_batched_matmul(
            c3, a3, b3, context=Optional(rebind_var[DeviceContext[]](ctx))
        )
    else:
        _max_batched_matmul(
            c3, a3, b3, context=Optional(rebind_var[DeviceContext.CPU](ctx))
        )
    return out^


def _contract[
    dtype: DType, gpu: Bool, use_tf32: Bool
](
    a: _Storage[dtype],
    a_axes: _Axes,
    b: _Storage[dtype],
    b_axes: _Axes,
    output: List[Int],
    ctx: DeviceContext.Unknown,
) raises -> Dynamic[dtype, 1]:
    """The contraction of two operands, row-major over `output`.

    Every label is one of four things: in both operands and the output
    (batch), in both and not the output (contracted), in one and the output
    (free), or in one alone, which is summed before anything else. With the
    operands laid out as `(batch, free, contracted)` and `(batch,
    contracted, free)` the whole contraction is one batched matrix product.
    """
    for i in range(len(a_axes.labels)):
        var at = _index_of(a_axes.labels[i], b_axes.labels)
        if at >= 0 and b_axes.extents[at] != a_axes.extents[i]:
            raise Error("einsum: mismatched extents between two operands")

    var batch = List[Int]()
    var a_free = List[Int]()
    var b_free = List[Int]()
    for i in range(len(output)):
        var lbl = output[i]
        var in_a = _label_in(lbl, a_axes.labels)
        var in_b = _label_in(lbl, b_axes.labels)
        if in_a and in_b:
            batch.append(lbl)
        elif in_a:
            a_free.append(lbl)
        else:
            # Swapped, the product comes out in the output's own order.
            if (
                len(a_free) == 0
                and len(b_free) == 0
                and _has_free(a_axes, b_axes, output)
            ):
                return _contract[dtype, gpu, use_tf32](
                    b, b_axes, a, a_axes, output, ctx
                )
            b_free.append(lbl)
    var summed = List[Int]()
    for i in range(len(a_axes.labels)):
        var lbl = a_axes.labels[i]
        if _label_in(lbl, b_axes.labels) and not _label_in(lbl, output):
            summed.append(lbl)

    var order = batch.copy()
    order.extend(a_free.copy())
    order.extend(b_free.copy())
    var batches = a_axes.size(batch)
    var m = a_axes.size(a_free)
    var k = a_axes.size(summed)
    var n = b_axes.size(b_free)
    if batches * m * n * k == 0:
        return Dynamic[dtype, 1](row_major(_dyn_shape[1](batches * m * n)), ctx)

    var a_order = batch.copy()
    a_order.extend(a_free.copy())
    a_order.extend(summed.copy())
    var b_order = batch.copy()
    b_order.extend(summed.copy())
    b_order.extend(b_free.copy())
    var a_copy = _arranged[dtype, gpu](a, a_axes, a_order, ctx)
    var b_copy = _arranged[dtype, gpu](b, b_axes, b_order, ctx)
    var c = _matrix_products[dtype, gpu, use_tf32](
        _storage(a_copy.value()) if a_copy else a,
        _storage(b_copy.value()) if b_copy else b,
        batches,
        m,
        k,
        n,
        ctx,
    )
    _ = a_copy^
    _ = b_copy^

    var extents = List[Int](capacity=len(order))
    for i in range(len(order)):
        extents.append(max(a_axes.extent(order[i]), b_axes.extent(order[i])))
    var moved = _arranged[dtype, gpu](
        _storage(c), _Axes.dense(order, extents), output, ctx
    )
    if moved:
        _ = c^
        return moved.take()
    return c^


def _has_free(a: _Axes, b: _Axes, output: List[Int]) -> Bool:
    """Whether `a` has a label the output keeps and `b` lacks."""
    for i in range(len(a.labels)):
        if _label_in(a.labels[i], output) and not _label_in(
            a.labels[i], b.labels
        ):
            return True
    return False


def _contract_three[
    dtype: DType, gpu: Bool, use_tf32: Bool
](
    a: _Storage[dtype],
    a_axes: _Axes,
    b: _Storage[dtype],
    b_axes: _Axes,
    c: _Storage[dtype],
    c_axes: _Axes,
    output: List[Int],
    ctx: DeviceContext.Unknown,
) raises -> Dynamic[dtype, 1]:
    """`a` with `b`, then the result with `c`."""
    var kept = List[Int]()
    var extents = List[Int]()
    for axes in [a_axes.copy(), b_axes.copy()]:
        for i in range(len(axes.labels)):
            var lbl = axes.labels[i]
            if (
                _label_in(lbl, output) or _label_in(lbl, c_axes.labels)
            ) and not _label_in(lbl, kept):
                kept.append(lbl)
                extents.append(axes.extents[i])
    var middle = _contract[dtype, gpu, use_tf32](
        a, a_axes, b, b_axes, kept, ctx
    )
    var out = _contract[dtype, gpu, use_tf32](
        _storage(middle), _Axes.dense(kept, extents), c, c_axes, output, ctx
    )
    _ = middle^
    return out^


# ===========================================================================
# Residency and shape, per number of operands
# ===========================================================================


def _check_output(parsed: _ParsedEinsum, out_rank: Int) raises:
    ref out = parsed.output
    if len(out) != out_rank and not (out_rank == 1 and len(out) == 0):
        raise Error(
            "einsum: output rank mismatch (requested ",
            out_rank,
            ", subscript produces ",
            len(out),
            ")",
        )
    for i in range(len(out)):
        var found = False
        for k in range(len(parsed.inputs)):
            found = found or _label_in(out[i], parsed.inputs[k])
        if not found:
            raise Error("einsum: an output index appears in no operand")
        if _index_of(out[i], out) != i:
            raise Error("einsum: an output index is repeated")


def _shaped[
    dtype: DType, out_rank: Int
](
    var flat: Dynamic[dtype, 1], output: List[Int], *operands: _Axes
) raises -> Dynamic[dtype, out_rank]:
    """`flat` retyped to the extents of `output`; one element for none."""
    var extents = List[Int](capacity=out_rank)
    for i in range(len(output)):
        var extent = 1
        for k in range(len(operands)):
            if _label_in(output[i], operands[k].labels):
                extent = operands[k].extent(output[i])
        extents.append(extent)
    if len(output) == 0:
        extents.append(1)
    return Dynamic[dtype, out_rank](
        flat._buffer.copy(),
        row_major(_dyn_shape_from[out_rank](extents)),
        flat._ctx,
        flat.on_host(),
    )


def _host_copy[
    T: TensorLike, //, dtype: DType
](a: T) raises -> Dynamic[dtype, 1]:
    return Dynamic[dtype, 1](
        row_major(_dyn_shape[1](a.size())), a.to_host[dtype]()
    )


def _unary_einsum_impl[
    out_rank: Int, A: TensorLike
](subscripts: String, a: A) raises -> Dynamic[A.dtype, out_rank]:
    var parsed = _split_subscripts(subscripts, [Int(A.rank)])
    _check_output(parsed, out_rank)
    ref output = parsed.output
    var axes = _axes(a, parsed.inputs[0])
    var ctx = a.context()

    def run[
        gpu: Bool
    ](
        x: _Storage[A.dtype], x_axes: _Axes, where_: DeviceContext.Unknown
    ) raises {imm output} -> Dynamic[A.dtype, 1]:
        var size = x_axes.size(output)
        if x_axes.size(x_axes.labels) == 0:
            return Dynamic[A.dtype, 1](row_major(_dyn_shape[1](size)), where_)
        var out = _arranged[A.dtype, gpu](x, x_axes, output, where_)
        if out:
            return out.take()
        # Nothing to do is still a copy, not a view.
        return _gather[A.dtype, gpu](x, x_axes, output, where_)

    comptime if _can_auto_gpu[A.dtype]():
        if not a.on_host():
            return _shaped[A.dtype, out_rank](
                run[True](_storage(a), axes, ctx), output, axes
            )
    if a.on_host():
        return _shaped[A.dtype, out_rank](
            run[False](_storage(a), axes, ctx), output, axes
        )
    var h = _host_copy[A.dtype](a)
    var out = run[False](
        _storage(h),
        _Axes.dense(parsed.inputs[0], _shape_of(a)),
        h.context(),
    )
    _ = h^
    return _shaped[A.dtype, out_rank](out.to(ctx), output, axes)


def _binary_einsum_impl[
    out_rank: Int, use_tf32: Bool, A: TensorLike, B: TensorLike
](subscripts: String, a: A, b: B) raises -> Dynamic[A.dtype, out_rank] where (
    B.dtype == A.dtype
):
    var parsed = _split_subscripts(subscripts, [Int(A.rank), Int(B.rank)])
    _check_output(parsed, out_rank)
    ref output = parsed.output
    var a_axes = _axes(a, parsed.inputs[0])
    var b_axes = _axes(b, parsed.inputs[1])
    var ctx = a.context()

    comptime if _can_auto_gpu[A.dtype]():
        if not a.on_host() and not b.on_host():
            return _shaped[A.dtype, out_rank](
                _contract[A.dtype, True, use_tf32](
                    _storage(a),
                    a_axes,
                    _storage[dtype=A.dtype](b),
                    b_axes,
                    output,
                    ctx,
                ),
                output,
                a_axes,
                b_axes,
            )
    if a.on_host() and b.on_host():
        return _shaped[A.dtype, out_rank](
            _contract[A.dtype, False, use_tf32](
                _storage(a),
                a_axes,
                _storage[dtype=A.dtype](b),
                b_axes,
                output,
                ctx,
            ),
            output,
            a_axes,
            b_axes,
        )
    var ha = _host_copy[A.dtype](a)
    var hb = _host_copy[A.dtype](b)
    var out = _contract[A.dtype, False, use_tf32](
        _storage(ha),
        _Axes.dense(parsed.inputs[0], _shape_of(a)),
        _storage(hb),
        _Axes.dense(parsed.inputs[1], _shape_of(b)),
        output,
        ha.context(),
    )
    _ = ha^
    _ = hb^
    return _shaped[A.dtype, out_rank](out.to(ctx), output, a_axes, b_axes)


def _ternary_einsum_impl[
    out_rank: Int,
    use_tf32: Bool,
    A: TensorLike,
    B: TensorLike,
    C: TensorLike,
](subscripts: String, a: A, b: B, c: C) raises -> Dynamic[
    A.dtype, out_rank
] where (B.dtype == A.dtype and C.dtype == A.dtype):
    """3-operand einsum using `einsum_path` to pick the cheapest contraction pair.
    """
    var parsed = _split_subscripts(
        subscripts, [Int(A.rank), Int(B.rank), Int(C.rank)]
    )
    _check_output(parsed, out_rank)
    ref output = parsed.output
    var shapes: List[List[Int]] = [_shape_of(a), _shape_of(b), _shape_of(c)]
    var first = einsum_path(subscripts, shapes).contractions[0]
    # The operand the first contraction leaves out.
    var last = 3 - first[0] - first[1]
    var ctx = a.context()

    def run[
        gpu: Bool
    ](
        x: _Storage[A.dtype],
        xa: _Axes,
        y: _Storage[A.dtype],
        ya: _Axes,
        z: _Storage[A.dtype],
        za: _Axes,
        where_: DeviceContext.Unknown,
    ) raises {imm output, var last} -> Dynamic[A.dtype, 1]:
        if last == 2:
            return _contract_three[A.dtype, gpu, use_tf32](
                x, xa, y, ya, z, za, output, where_
            )
        if last == 1:
            return _contract_three[A.dtype, gpu, use_tf32](
                x, xa, z, za, y, ya, output, where_
            )
        return _contract_three[A.dtype, gpu, use_tf32](
            y, ya, z, za, x, xa, output, where_
        )

    var a_axes = _axes(a, parsed.inputs[0])
    var b_axes = _axes(b, parsed.inputs[1])
    var c_axes = _axes(c, parsed.inputs[2])
    comptime if _can_auto_gpu[A.dtype]():
        if not a.on_host() and not b.on_host() and not c.on_host():
            return _shaped[A.dtype, out_rank](
                run[True](
                    _storage(a),
                    a_axes,
                    _storage[dtype=A.dtype](b),
                    b_axes,
                    _storage[dtype=A.dtype](c),
                    c_axes,
                    ctx,
                ),
                output,
                a_axes,
                b_axes,
                c_axes,
            )
    if a.on_host() and b.on_host() and c.on_host():
        return _shaped[A.dtype, out_rank](
            run[False](
                _storage(a),
                a_axes,
                _storage[dtype=A.dtype](b),
                b_axes,
                _storage[dtype=A.dtype](c),
                c_axes,
                ctx,
            ),
            output,
            a_axes,
            b_axes,
            c_axes,
        )
    var ha = _host_copy[A.dtype](a)
    var hb = _host_copy[A.dtype](b)
    var hc = _host_copy[A.dtype](c)
    var out = run[False](
        _storage(ha),
        _Axes.dense(parsed.inputs[0], shapes[0]),
        _storage(hb),
        _Axes.dense(parsed.inputs[1], shapes[1]),
        _storage(hc),
        _Axes.dense(parsed.inputs[2], shapes[2]),
        ha.context(),
    )
    _ = ha^
    _ = hb^
    _ = hc^
    return _shaped[A.dtype, out_rank](
        out.to(ctx), output, a_axes, b_axes, c_axes
    )


# --- Public runtime-string overloads ---


def einsum[
    out_rank: Int, A: TensorLike
](subscripts: String, a: A) raises -> Dynamic[A.dtype, out_rank]:
    """Unary Einstein summation (`"ii->"`, `"ii->i"`, `"ij->ji"`, `"ij->i"`)."""
    return _unary_einsum_impl[out_rank](subscripts, a)


def einsum[
    out_rank: Int, A: TensorLike, B: TensorLike, use_tf32: Bool = True
](subscripts: String, a: A, b: B) raises -> Dynamic[A.dtype, out_rank] where (
    B.dtype == A.dtype
):
    """Binary Einstein summation lowered to MAX `matmul` / `batched_matmul`.
    `use_tf32=False` asks
    for a closer `float32` product on a device that would multiply in TF32;
    see `matmul`.
    """
    return _binary_einsum_impl[out_rank, use_tf32](subscripts, a, b)


def einsum[
    out_rank: Int,
    A: TensorLike,
    B: TensorLike,
    C: TensorLike,
    use_tf32: Bool = True,
](subscripts: String, a: A, b: B, c: C) raises -> Dynamic[
    A.dtype, out_rank
] where (B.dtype == A.dtype and C.dtype == A.dtype):
    """Ternary Einstein summation planned via `einsum_path` and lowered to MAX GEMM.
    `use_tf32=False` asks
    for a closer `float32` product on a device that would multiply in TF32;
    see `matmul`.
    """
    return _ternary_einsum_impl[out_rank, use_tf32](subscripts, a, b, c)


# --- Public compile-time subscript overloads (`einsum["ij,jk->ik", 2](a, b)`) ---


def einsum[
    subscripts: StaticString, out_rank: Int, A: TensorLike
](a: A) raises -> Dynamic[A.dtype, out_rank]:
    """Compile-time subscript unary Einstein summation."""
    return _unary_einsum_impl[out_rank](String(subscripts), a)


def einsum[
    subscripts: StaticString,
    out_rank: Int,
    A: TensorLike,
    B: TensorLike,
    use_tf32: Bool = True,
](a: A, b: B) raises -> Dynamic[A.dtype, out_rank] where B.dtype == A.dtype:
    """Compile-time subscript binary Einstein summation. `use_tf32=False` asks
    for a closer `float32` product on a device that would multiply in TF32;
    see `matmul`.
    """
    return _binary_einsum_impl[out_rank, use_tf32](String(subscripts), a, b)


def einsum[
    subscripts: StaticString,
    out_rank: Int,
    A: TensorLike,
    B: TensorLike,
    C: TensorLike,
    use_tf32: Bool = True,
](a: A, b: B, c: C) raises -> Dynamic[A.dtype, out_rank] where (
    B.dtype == A.dtype and C.dtype == A.dtype
):
    """Compile-time subscript ternary Einstein summation. `use_tf32=False` asks
    for a closer `float32` product on a device that would multiply in TF32;
    see `matmul`.
    """
    return _ternary_einsum_impl[out_rank, use_tf32](String(subscripts), a, b, c)
