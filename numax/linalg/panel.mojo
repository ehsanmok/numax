"""Kernel-author primitives for blocked factorization: the panel steps.

**Tier 2**, `TileTensor`-only, not re-exported. These are the pieces a
blocked right-looking factorization needs and MAX does not ship: the
unblocked factorization of one diagonal block, the two triangular solves
(BLAS `trsm`, one per side), and the pivoted factorization of one column
panel. `numax.linalg.cholesky` and `numax.linalg.lu` are their only
callers. `linalg.matmul` does the cubic work between panel steps.

Written in MAX's idiom rather than numax's so they stay upstreamable:
`TileTensor` in and out, `target: StaticString = "cpu"`,
`ctx: DeviceContext.Optional`, and a LAPACK-style `info` tensor instead of
a raised error, because a kernel cannot raise. The caller reads `info` once
at the end of the factorization and raises there -- checking it per block
step would put a device synchronization inside the loop.

**Every one of these takes the whole matrix plus offsets, never a
sub-view.** That is not a style choice. MAX's `matmul` ignores the row
stride of its arguments -- a tile view is accepted, then read as if it were
contiguous, which silently mixes rows -- so a
blocked algorithm cannot pass tile views to it and has to pack instead --
and once packing is on the table, the panel kernels may as well address the
original matrix directly and save the copy. Offsets are `Int` arguments;
the block size is a compile-time bound so nothing is allocated per step.

**How the work is spread.** Two shapes appear, and which one a routine gets
follows from whether its columns are independent:

- The two `trsm`s, `gemv_sub` and the packing are embarrassingly parallel
  over rows or columns, so they go through `max.algorithm.elementwise` --
  one MAX launch, CPU threading and GPU dispatch included, no kernel
  written here.
- `potrf_diag` and `getrf_panel` are sequential over columns, with a
  cross-thread dependency at each one. They are single-thread-block kernels
  with `barrier()` between phases, so the whole panel is one launch rather
  than one launch per column.
- `laswp` and `trsv_diag` are sequential outright and small enough that
  they stay that way: `O(n)` and `O(block^2)` respectively, beside the
  `O(n^2)` of the `gemv_sub`s between them.

The single-block shape is the known ceiling, and it is worth stating
plainly because it is where a device-resident factorization stops being
free. `potrf_diag`'s block is `block x block` and costs `block^3 / 3`
flops, which is negligible at any `n`. `getrf_panel`'s panel is the full
remaining height, so it costs `O(n * block^2)` per step and `O(n^2 *
block / 2)` overall, all on one SM while the rest of the device idles.
Smaller `block` shrinks it; the upgrade is a recursive panel (LAPACK's
`getrf2`), which splits the panel until it fits one block and recovers the
parallelism through GEMM. Nothing above changes when that lands.

Inside the block, every cross-thread fold -- `getrf_panel`'s pivot choice
and the column norms of `geqr2_panel`, `sytd2_column` and `gebd2_*`
(`_block_sum`) -- is a halving tree in threadgroup memory. They were
serial passes by thread 0 over a global scratch row, and on Metal that
pass, not the single block, was most of an LU: a 16-column
`getrf_panel` went from 0.66 ms to 0.22 at `n = 2048`
(`docs/performance.md`).
"""

from std.memory import stack_allocation
from layout import Coord, TileTensor, coord_to_index_list
from layout.layout import TensorLayout, row_major
from numax.core._drive import _precise_matmul
from layout.tile_tensor import DefaultEngine

from numax.core._drive import (
    _expect_target,
    _parallel,
    _target,
    elementwise,
)
from max.gpu import AddressSpace, barrier
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx
from std.math import ceildiv, sqrt
from std.sys.info import align_of, simd_width_of

from .common import _Dense, _vector_aligned


comptime _PANEL_THREADS = 256
"""Threads in the single block `potrf_diag` and `getrf_panel` launch with.

One block, so this is the whole parallelism those two kernels get. 256 is
eight warps on CUDA and eight SIMD groups on Metal, enough to cover the
memory latency of a `block x block` tile without needing more shared state
than a strided loop.
"""


comptime _UNROLL = 8
"""How many elements a device loop loads before it uses any.

A thread issues loads without waiting for them and stalls at the first use,
so a loop that loads one element and folds it pays the full memory latency
every iteration. These kernels are chains of such loops, and the compiler
does not unroll them because the trip counts are run-time values.
"""


comptime _STAGE = 64
"""The widest block a device kernel copies out of the matrix to work on: 16
KB of threadgroup memory at `float32`, for the diagonal block that
`potrf_diag` factors and `trsm_right_lower_t` solves against."""


comptime _SPAN = 16
"""Threads side by side on consecutive columns in `getrf_panel`'s update.

Neighboring threads run in lockstep and share the cache lines they load
together. One thread per row, the obvious split, makes a group of
thirty-two threads load thirty-two lines.
"""


comptime _KernelView[dtype: DType, Lay: TensorLayout] = TileTensor[
    dtype, Lay, MutAnyOrigin, Engine=DefaultEngine[element_width=1]
]
"""What a routine passed by name to `enqueue_function` takes. Its parameters
must all be bound at the call, and a `TileTensor` argument reaches the device
with its origin erased whatever it was on the host, so there is no origin to
name. A host caller's tracked tile converts on its own."""


comptime _View[dtype: DType, Lay: TensorLayout, origin: MutOrigin] = TileTensor[
    dtype, Lay, origin, Engine=DefaultEngine[element_width=1]
]
"""What a routine that captures its operands in a closure takes: an
element-at-a-time view at the borrow it was built from, so the closure keeps
the tensor behind it alive until the launch has been made.

Mojo's exclusivity check rejects two tracked mutable views of one buffer in
one call, which a blocked factorization makes when it reads one block of a
matrix and writes another. Such a caller passes the first tracked and the
second through `_second_view`.
"""


def _second_view[
    dtype: DType, Lay: TensorLayout
](view: _View[dtype, Lay, _]) -> _View[dtype, Lay, MutUntrackedOrigin]:
    """`view` with its origin untracked, to pass beside another view of the
    same buffer. Sound only there: that other view, tracked, is what keeps
    the buffer alive."""
    return _View[dtype, Lay, MutUntrackedOrigin](
        ptr=view.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        layout=view.layout,
    )


@always_inline
def _lane[gpu: Bool]() -> Int:
    """This thread's index within the block; `0` on the host."""
    comptime if gpu:
        return Int(thread_idx.x)
    else:
        return 0


@always_inline
def _lanes[gpu: Bool]() -> Int:
    """How many threads share the work; `1` on the host, so the same loop
    body walks the whole range there and strides by the block width on the
    accelerator."""
    comptime if gpu:
        return Int(block_dim.x)
    else:
        return 1


@always_inline
def _sync[gpu: Bool]():
    """A block-wide barrier on the accelerator, nothing on the host."""
    comptime if gpu:
        barrier()


@always_inline
def _block_sum[
    dtype: DType, gpu: Bool, width: Int = 1
](partial: SIMD[dtype, width], t: Int, nt: Int) -> SIMD[dtype, width]:
    """The block's sum of every thread's `partial`, returned to every
    thread, lane by lane. On the device a halving tree in threadgroup
    memory (`nt` a power of two, at most `_PANEL_THREADS`): the serial pass
    by thread 0 over a global scratch row it replaces cost a column's worth
    of dependent loads per call. On the host `nt` is 1 and `partial` is
    already the sum."""
    comptime if gpu:
        var buffer = stack_allocation[
            _PANEL_THREADS * width,
            Scalar[dtype],
            address_space=AddressSpace.shared,
        ]()
        for q in range(width):
            buffer[unsafe_offset=t * width + q] = partial[q]
        _sync[gpu]()
        var stride = nt // 2
        while stride > 0:
            if t < stride:
                for q in range(width):
                    buffer[unsafe_offset=t * width + q] = (
                        buffer[unsafe_offset=t * width + q]
                        + buffer[unsafe_offset=(t + stride) * width + q]
                    )
            _sync[gpu]()
            stride = stride // 2
        var total = SIMD[dtype, width](0)
        for q in range(width):
            total[q] = buffer[unsafe_offset=q]
        _sync[gpu]()
        return total
    else:
        return partial


@always_inline
def _load_batch[
    dtype: DType, Lay: TensorLayout, //, count: SIMDLength = _UNROLL
](a: _View[dtype, Lay, _], i: Int, j: Int, di: Int, dj: Int) -> SIMD[
    dtype, count
]:
    """`a[i + u di, j + u dj]` for every lane `u`; see `_UNROLL`."""
    var x = SIMD[dtype, count](0)
    comptime for u in range(count):
        x[u] = a[Coord(i + u * di, j + u * dj)]
    return x


@always_inline
def _store_batch[
    dtype: DType, Lay: TensorLayout, count: SIMDLength, //
](
    a: _View[dtype, Lay, _],
    x: SIMD[dtype, count],
    i: Int,
    j: Int,
    di: Int,
    dj: Int,
):
    """`_load_batch`'s inverse."""
    comptime for u in range(count):
        a.store[1](Coord(i + u * di, j + u * dj), x[u])


@always_inline
def _strided_dot[
    dtype: DType, ALay: TensorLayout, BLay: TensorLayout
](
    a: _View[dtype, ALay, _],
    ai: Int,
    aj: Int,
    b: _View[dtype, BLay, _],
    bi: Int,
    bj: Int,
    count: Int,
    a_down: Bool = True,
    b_down: Bool = True,
) -> Scalar[dtype]:
    """The dot product of `count` entries of `a` from `(ai, aj)` and of `b`
    from `(bi, bj)`, each walked down a column or along a row, by one device
    thread."""
    var adi = 1 if a_down else 0
    var bdi = 1 if b_down else 0
    var total = Scalar[dtype](0)
    var r = 0
    while r + _UNROLL <= count:
        var x = _load_batch(a, ai + r * adi, aj + r * (1 - adi), adi, 1 - adi)
        var y = _load_batch(b, bi + r * bdi, bj + r * (1 - bdi), bdi, 1 - bdi)
        total += (x * y).reduce_add()
        r += _UNROLL
    while r < count:
        total += (
            a[Coord(ai + r * adi, aj + r * (1 - adi))]
            * b[Coord(bi + r * bdi, bj + r * (1 - bdi))]
        )
        r += 1
    return total


def _host_dots[
    dtype: DType,
    ALay: TensorLayout,
    RLay: TensorLayout,
    //,
    *,
    rows: Bool = False,
](
    a: _View[dtype, ALay, _],
    i: Int,
    j: Int,
    count: Int,
    v: List[Scalar[dtype]],
    red: _View[dtype, RLay, _],
    at: Int,
):
    """`red[at + c] = a[i:, j + c] . v` for `count` columns `c`, or
    `a[i + c, j:] . v` at `rows=True`, on the host. Columns go a vector of
    them at a time, so a row-major `a` is read along its rows."""
    comptime lanes = simd_width_of[dtype]()
    comptime scalar = align_of[Scalar[dtype]]()
    var length = len(v)

    @always_inline
    def columns[w: Int](c: Int) {imm}:
        var total = SIMD[dtype, w](0)
        for r in range(length):
            total += a.load[w, alignment=scalar](Coord(i + r, j + c)) * v[r]
        red.store[w, alignment=scalar](Coord(at + c), total)

    def task(t: Int) {imm}:
        comptime if rows:
            var total = SIMD[dtype, lanes](0)
            var r = 0
            while r + lanes <= length:
                total += a.load[lanes, alignment=scalar](
                    Coord(i + t, j + r)
                ) * v.unsafe_ptr().unsafe_load[width=lanes](r)
                r += lanes
            var tail = total.reduce_add()
            while r < length:
                tail += a[Coord(i + t, j + r)] * v[r]
                r += 1
            red.store[1](Coord(at + t), tail)
        else:
            var c = t * lanes
            if c + lanes <= count:
                columns[lanes](c)
                return
            while c + 4 <= count:
                columns[4](c)
                c += 4
            while c < count:
                columns[1](c)
                c += 1

    # A vectorized multiply-add is about a quarter of the scalar one
    # `_parallel` counts in.
    _parallel(
        task, count if rows else ceildiv(count, lanes), count * length // 4
    )


def _host_vector[
    dtype: DType, Lay: TensorLayout
](a: _View[dtype, Lay, _], i: Int, j: Int, count: Int, down: Bool) -> List[
    Scalar[dtype]
]:
    """A dense copy of `count` entries of `a` from `(i, j)`, down a column
    or along a row, for `_host_dots`."""
    var out = List[Scalar[dtype]](capacity=count)
    for r in range(count):
        out.append(a[Coord(i + r, j) if down else Coord(i, j + r)])
    return out^


@always_inline
def _at[
    trans: Bool, dtype: DType, Lay: TensorLayout
](a: _View[dtype, Lay, _], i: Int, j: Int) -> Scalar[dtype]:
    """`a[i, j]`, or `a[j, i]` at `trans=True`.

    The one place the transposed solves differ from the untransposed ones,
    so it lives here rather than being spelled out at each of the four
    read sites."""
    comptime if trans:
        return a[Coord(j, i)]
    else:
        return a[Coord(i, j)]


def _potrf_staged[
    dtype: DType, ALayout: TensorLayout, ILayout: TensorLayout
](
    a: _KernelView[dtype, ALayout],
    info: _KernelView[DType.int32, ILayout],
    k: Int,
    nb: Int,
    t: Int,
    nt: Int,
) where dtype.is_floating_point():
    """`potrf_diag`'s body on a copy of the block in threadgroup memory."""
    var l = stack_allocation[
        _STAGE * _STAGE, Scalar[dtype], address_space=AddressSpace.shared
    ]()
    var e = t
    while e < nb * nb:
        l[unsafe_offset=e] = a[Coord(k + e // nb, k + e % nb)]
        e += nt
    _sync[True]()

    # The update's threads: `nb`-wide rows of them, one per column.
    var wide = nt // 8
    for j in range(nb):
        if t == 0:
            var d = l[unsafe_offset=j * nb + j]
            if d <= 0:
                if info[Coord(0)] == 0:
                    info.store[1](Coord(0), Int32(k + j + 1))
                d = Scalar[dtype](1e-30)
            l[unsafe_offset=j * nb + j] = sqrt(d)
        _sync[True]()

        var root = l[unsafe_offset=j * nb + j]
        var i = j + 1 + t
        while i < nb:
            l[unsafe_offset=i * nb + j] = l[unsafe_offset=i * nb + j] / root
            i += nt
        _sync[True]()

        i = j + 1 + t // wide
        while i < nb:
            var c = j + 1 + t % wide
            while c <= i:
                l[unsafe_offset=i * nb + c] = (
                    l[unsafe_offset=i * nb + c]
                    - l[unsafe_offset=i * nb + j] * l[unsafe_offset=c * nb + j]
                )
                c += wide
            i += 8
        _sync[True]()

    e = t
    while e < nb * nb:
        if e % nb <= e // nb:
            a.store[1](Coord(k + e // nb, k + e % nb), l[unsafe_offset=e])
        e += nt


def potrf_diag[
    dtype: DType,
    ALayout: TensorLayout,
    ILayout: TensorLayout,
    gpu: Bool = False,
](
    a: _KernelView[dtype, ALayout],
    info: _KernelView[DType.int32, ILayout],
    k: Int32,
    nb: Int32,
) where dtype.is_floating_point():
    """Unblocked Cholesky of the `nb x nb` block at `(k, k)`, in place.

    Right-looking within the block: take the square root of the diagonal,
    scale the column below it, then rank-1 update the lower triangle to its
    right. Only the lower triangle is read and written; the upper triangle
    of the block is left exactly as it was.

    Writes the 1-based index of the first non-positive pivot to `info` and
    keeps going, so a caller that hands this a matrix which is not positive
    definite gets a finite answer plus a flag rather than a fault. The
    pivot is floored at the same time, which is what keeps the rest of the
    block finite. Already-set values of `info` are not overwritten, so it
    reports the *first* failure across every block step of a factorization.

    A device block of at most `_STAGE` columns is factored in threadgroup
    memory. The flops are few either way, but each column waits on the one
    before, so the block costs `nb` round trips to wherever it lives.

    Launch on the accelerator with `grid_dim=1`,
    `block_dim=_PANEL_THREADS`; the host path runs it single-threaded.
    """
    var t = _lane[gpu]()
    var nt = _lanes[gpu]()
    var k0 = Int(k)
    var n_b = Int(nb)

    comptime if gpu:
        if n_b <= _STAGE:
            _potrf_staged(a, info, k0, n_b, t, nt)
            return

    for j in range(n_b):
        # One thread takes the square root, because every other thread's
        # next phase divides by it.
        if t == 0:
            var d = a[Coord(k0 + j, k0 + j)]
            if d <= 0:
                if info[Coord(0)] == 0:
                    info.store[1](Coord(0), Int32(k0 + j + 1))
                d = Scalar[dtype](1e-30)
            a.store[1](Coord(k0 + j, k0 + j), sqrt(d))
        _sync[gpu]()

        var root = a[Coord(k0 + j, k0 + j)]
        var i = j + 1 + t
        while i < n_b:
            a.store[1](Coord(k0 + i, k0 + j), a[Coord(k0 + i, k0 + j)] / root)
            i += nt
        _sync[gpu]()

        # A22 -= L21 @ L21.T within the block, lower triangle only. One row
        # per thread, so the reads of column `j` are the only ones repeated.
        i = j + 1 + t
        while i < n_b:
            var lij = a[Coord(k0 + i, k0 + j)]
            for c in range(j + 1, i + 1):
                a.store[1](
                    Coord(k0 + i, k0 + c),
                    a[Coord(k0 + i, k0 + c)] - lij * a[Coord(k0 + c, k0 + j)],
                )
            i += nt
        _sync[gpu]()


def getrf_panel[
    dtype: DType,
    ALayout: TensorLayout,
    PLayout: TensorLayout,
    ILayout: TensorLayout,
    gpu: Bool = False,
](
    a: _KernelView[dtype, ALayout],
    pivots: _KernelView[DType.int32, PLayout],
    info: _KernelView[DType.int32, ILayout],
    k: Int32,
    nb: Int32,
    n: Int32,
) where dtype.is_floating_point():
    """Unblocked LU with partial pivoting of the panel at columns `k..k+nb`.

    The panel is the full remaining height, rows `k..n`, so this both
    factors columns `k..k+nb` and leaves `L21` below them ready for the
    trailing update. Row interchanges are applied across **all** `n`
    columns as they are found, which is why no separate pivot-application
    pass follows: the trailing block is already permuted when the GEMM
    reaches it.

    `pivots[j]` records the row that column `j` interchanged with, in the
    same convention LAPACK's `getrf` uses, so a caller can rebuild the
    permutation without tracking it here. `info` gets the 1-based index of
    the first exactly-zero pivot, as in `potrf_diag`.

    `pivots` needs `n + _PANEL_THREADS` entries, not `n`: the tail is the
    scratch each thread parks its pivot candidate in, since a
    single-block kernel has nowhere else to put `_PANEL_THREADS` values
    that the first thread then reduces.

    Four phases per column, separated by barriers: reduce the threads'
    pivot candidates, swap the two rows, scale the column below the
    diagonal, then rank-1 update the rest of the panel. On a device the
    update tracks the largest entry of the next column as it writes it, so
    only the first column needs a scan of its own.

    Launch on the accelerator with `grid_dim=1`,
    `block_dim=_PANEL_THREADS`; the host path runs it single-threaded. See
    the module docstring for why one block, and what replaces it.
    """
    var t = _lane[gpu]()
    var nt = _lanes[gpu]()
    var k0 = Int(k)
    var n_b = Int(nb)
    var rows = Int(n)
    var cols = Int(n)

    # Every thread's best candidate, then thread 0's verdict, both parked in
    # row `0` of `pivots` past the `n` entries it needs for the permutation.
    var scratch = cols

    # This thread's pivot candidate.
    var best = k0
    var best_magnitude = Scalar[dtype](0)

    for j in range(n_b):
        var col = k0 + j

        # The first column is scanned for its pivot. On a device the update
        # that writes a later column has already scanned it.
        var i = col + t
        if j == 0 or not gpu:
            best = col
            best_magnitude = Scalar[dtype](0)
            while i < rows:
                var magnitude = abs(a[Coord(i, col)])
                if magnitude > best_magnitude:
                    best_magnitude = magnitude
                    best = i
                i += nt
        comptime if gpu:
            # A halving tree over the block in threadgroup memory, each
            # magnitude beside its row so the verdict needs no global
            # loads; ties go to the lower row -- the host scan's (and
            # LAPACK's) first-maximum rule.
            var mags = stack_allocation[
                _PANEL_THREADS, Scalar[dtype], address_space=AddressSpace.shared
            ]()
            var rows_of = stack_allocation[
                _PANEL_THREADS, Int32, address_space=AddressSpace.shared
            ]()
            # Every thread scanned the first column; the threads at the head
            # of each `_SPAN` updated every later one.
            var every = 1 if j == 0 else _SPAN
            var id = t // every if t % every == 0 else nt
            if id < nt:
                mags[unsafe_offset=id] = best_magnitude
                rows_of[unsafe_offset=id] = Int32(best)
            _sync[gpu]()
            var stride = nt // every // 2
            while stride > 0:
                if id < stride:
                    var other = mags[unsafe_offset=id + stride]
                    var mine = mags[unsafe_offset=id]
                    var other_row = rows_of[unsafe_offset=id + stride]
                    if other > mine or (
                        other == mine and other_row < rows_of[unsafe_offset=id]
                    ):
                        mags[unsafe_offset=id] = other
                        rows_of[unsafe_offset=id] = other_row
                _sync[gpu]()
                stride = stride // 2
            if t == 0:
                pivots.store[1](Coord(col), rows_of[unsafe_offset=0])
                if mags[unsafe_offset=0] == 0 and info[Coord(0)] == 0:
                    info.store[1](Coord(0), Int32(col + 1))
            _sync[gpu]()
        else:
            pivots.store[1](Coord(scratch + t), Int32(best))
            if t == 0:
                var winner = Int(pivots[Coord(scratch)])
                var winning_magnitude = abs(a[Coord(winner, col)])
                for c in range(1, nt):
                    var candidate = Int(pivots[Coord(scratch + c)])
                    var magnitude = abs(a[Coord(candidate, col)])
                    if magnitude > winning_magnitude:
                        winning_magnitude = magnitude
                        winner = candidate
                pivots.store[1](Coord(col), Int32(winner))
                if winning_magnitude == 0 and info[Coord(0)] == 0:
                    info.store[1](Coord(0), Int32(col + 1))

        var pivot_row = Int(pivots[Coord(col)])
        if pivot_row != col:
            var c = t
            comptime if gpu:
                while c + 3 * nt < cols:
                    var x = _load_batch[4](a, col, c, 0, nt)
                    var y = _load_batch[4](a, pivot_row, c, 0, nt)
                    _store_batch(a, y, col, c, 0, nt)
                    _store_batch(a, x, pivot_row, c, 0, nt)
                    c += 4 * nt
            while c < cols:
                var keep = a[Coord(col, c)]
                a.store[1](Coord(col, c), a[Coord(pivot_row, c)])
                a.store[1](Coord(pivot_row, c), keep)
                c += nt
        _sync[gpu]()

        var pivot = a[Coord(col, col)]
        if pivot == 0:
            pivot = Scalar[dtype](1e-30)

        # Scale and rank-1 update over the remaining panel columns.
        comptime if gpu:
            i = col + 1 + t
            while i < rows:
                a.store[1](Coord(i, col), a[Coord(i, col)] / pivot)
                i += nt
            _sync[gpu]()
            var step = nt // _SPAN
            best = col + 1
            best_magnitude = Scalar[dtype](0)
            var c = j + 1 + t % _SPAN
            while c < n_b:
                var other = k0 + c
                var u = a[Coord(col, other)]
                var r = col + 1 + t // _SPAN
                while r + step * (_UNROLL - 1) < rows:
                    var x = _load_batch(a, r, col, step, 0)
                    var y = _load_batch(a, r, other, step, 0) - u * x
                    _store_batch(a, y, r, other, step, 0)
                    if c == j + 1:
                        comptime for l in range(_UNROLL):
                            if abs(y[l]) > best_magnitude:
                                best_magnitude = abs(y[l])
                                best = r + l * step
                    r += step * _UNROLL
                while r < rows:
                    var y = a[Coord(r, other)] - u * a[Coord(r, col)]
                    a.store[1](Coord(r, other), y)
                    if c == j + 1 and abs(y) > best_magnitude:
                        best_magnitude = abs(y)
                        best = r
                    r += step
                c += _SPAN
            _sync[gpu]()
        else:
            i = col + 1 + t
            while i < rows:
                var multiplier = a[Coord(i, col)] / pivot
                a.store[1](Coord(i, col), multiplier)
                for c in range(j + 1, n_b):
                    a.store[1](
                        Coord(i, k0 + c),
                        a[Coord(i, k0 + c)]
                        - multiplier * a[Coord(col, k0 + c)],
                    )
                i += nt
            _sync[gpu]()


comptime _MIN_SPLIT = 4
"""The narrowest panel `getrf2` will split.

Below this the recursion's own GEMM is a couple of columns wide and its
three launches cost more than the rank-one updates they replace. It also
keeps the split clear of a one-column output, which sends `matmul` down the
GEMV path that `numax.linalg.qr`'s `_MIN_GEMM_COLS` records as a segfault
at `float64`.
"""


def getrf2[
    dtype: DType,
    ALayout: TensorLayout,
    PLayout: TensorLayout,
    ILayout: TensorLayout,
    gpu: Bool = False,
](
    a: _View[dtype, ALayout, _],
    pivots: _View[DType.int32, PLayout, _],
    info: _View[DType.int32, ILayout, _],
    left: _Dense[dtype, _],
    right: _Dense[dtype, _],
    product: _Dense[dtype, _],
    k: Int,
    nb: Int,
    n: Int,
    base: Int,
    ctx: DeviceContext,
) raises where dtype.is_floating_point():
    """LAPACK's `getrf2`: the panel at columns `k..k+nb`, split until it
    fits `base`, with the two halves joined by a GEMM.

    **What this is for.** `getrf_panel` below is a single-block kernel whose
    panel spans the full remaining height, so it costs `O(n * block^2)` per
    step on one SM -- and on the host, where `_lanes` is 1, on one thread.
    Profiled at `n = 1024`, `block = 32`, `float32`, it was 57.9% of a whole
    LU. This splits the panel's columns in half, factors the left half, and
    turns the left half's effect on the right half into `linalg.matmul`,
    recursively, until a half is narrow enough that `getrf_panel` is the
    cheaper way to finish it. The recursion's cubic term therefore lands in
    MAX's GEMM, which is threaded, instead of in one scalar loop.

    **The launch count does not fall, and that is not the point.** A
    recursion with cutoff `base` has `n / base` leaves over the whole
    factorization against today's `n / block` panels, so it is launch-neutral
    at `base == block` and worse below it. What it buys is that the serial
    residue stops scaling with `block`: it becomes `O(n^2 * base / 2)` rather
    than `O(n^2 * block / 2)`, which is what lets `block` grow to a size the
    trailing GEMM prefers.

    **Pivoting is numax's convention, not LAPACK's, and it shortens this.**
    `getrf_panel` applies each interchange across all `n` columns as it finds
    it, so a row swapped inside the left half is already swapped everywhere
    -- including in the right half and in the already-written columns of `L`.
    LAPACK needs a pivot-replay pass on each side of the split; this needs
    none, and the body is just recurse-left, solve, GEMM, recurse-right.

    `left`, `right` and `product` are the caller's scratch, reused at every
    level. Their shapes shrink as the recursion descends, so each level
    rebuilds its own view over the same pointer; the buffers must be sized
    for the widest level, which is the caller's `n x block`, `block x n` and
    `n x n`. Stream ordering is what makes the reuse safe -- a deeper level's
    GEMM completes before the shallower one that follows it is enqueued.
    """
    _expect_target[_target[gpu]()](ctx)
    if nb <= base or nb < _MIN_SPLIT:
        comptime if gpu:
            rebind_var[DeviceContext[]](ctx).enqueue_function[
                getrf_panel[
                    dtype,
                    ALayout=ALayout,
                    PLayout=PLayout,
                    ILayout=ILayout,
                    gpu=True,
                ]
            ](
                a,
                pivots,
                info,
                Int32(k),
                Int32(nb),
                Int32(n),
                grid_dim=1,
                block_dim=_PANEL_THREADS,
            )
        else:
            getrf_panel(a, pivots, info, Int32(k), Int32(nb), Int32(n))
        return

    var half = nb // 2

    getrf2[ALayout=ALayout, PLayout=PLayout, ILayout=ILayout, gpu=gpu](
        a, pivots, info, left, right, product, k, half, n, base, ctx
    )

    # `U12 := L11^-1 A12`, over the panel's own right half only. The columns
    # past `k + nb` belong to the caller's trailing block and are its GEMM's.
    trsm_left_lower_unit[target="gpu" if gpu else "cpu"](
        a, k, half, k + nb, ctx
    )

    var rows = n - k - half
    var cols = nb - half
    if rows > 0 and cols > 0:
        var r0 = k + half

        var l21: _Dense[dtype, _] = TileTensor(
            left.ptr_at_offset(Coord(0, 0)), row_major(Coord(rows, half))
        )
        var u12: _Dense[dtype, _] = TileTensor(
            right.ptr_at_offset(Coord(0, 0)), row_major(Coord(half, cols))
        )
        pack_block[target="gpu" if gpu else "cpu"](
            a, l21, r0, k, rows, half, ctx
        )
        pack_block[target="gpu" if gpu else "cpu"](
            a, u12, k, r0, half, cols, ctx
        )

        var out: _Dense[dtype, _] = TileTensor(
            product.ptr_at_offset(Coord(0, 0)), row_major(Coord(rows, cols))
        )

        @always_inline
        def subtract[
            _dtype: DType,
            width: SIMDLength,
            *,
            alignment: Int = align_of[SIMD[_dtype, width]](),
        ](idx: Coord, value: SIMD[_dtype, width]) {var a, var r0} -> None:
            var at = Coord(r0 + Int(idx[0]), r0 + Int(idx[1]))
            if _vector_aligned[_dtype, width](
                Int(a.unsafe_ptr()), Int(a.layout.stride[0]().value()), at
            ):
                a.store[width](
                    at, a.load[width](at) - rebind[SIMD[dtype, width]](value)
                )
            else:
                a.store[width, alignment=align_of[Scalar[_dtype]]()](
                    at,
                    a.load[width, alignment=align_of[Scalar[_dtype]]()](at)
                    - rebind[SIMD[dtype, width]](value),
                )

        _precise_matmul[target="gpu" if gpu else "cpu"](
            out, l21, u12, subtract, ctx
        )

    getrf2[ALayout=ALayout, PLayout=PLayout, ILayout=ILayout, gpu=gpu](
        a, pivots, info, left, right, product, k + half, nb - half, n, base, ctx
    )


def sytd2_column[
    dtype: DType,
    ALayout: TensorLayout,
    VLayout: TensorLayout,
    TauLayout: TensorLayout,
    SLayout: TensorLayout,
    gpu: Bool = False,
](
    a: _KernelView[dtype, ALayout],
    vpad: _KernelView[dtype, VLayout],
    tau: _KernelView[dtype, TauLayout],
    scratch: _KernelView[dtype, SLayout],
    k: Int32,
    n: Int32,
) where dtype.is_floating_point():
    """Form column `k`'s Householder reflector for a symmetric
    tridiagonal reduction, and write it out padded. LAPACK's `sytd2`
    inner step, without the update.

    The reflector annihilates `a[k+2.., k]`, leaving `a[k+1, k]` as the
    subdiagonal entry `T` keeps. What it writes back is LAPACK's packed
    form -- `a[k+1, k]` holds that entry, `a[k+2.., k]` holds `v` past its
    implicit leading `1`, and `tau[k]` holds the scale.

    The difference from `geqr2_panel`, and the reason this is its own
    kernel: a QR reflector is applied to the columns to its right, while
    this one has to be applied on *both* sides of the trailing block.
    Neither the update nor the panel's remaining columns happen here --
    the caller does the update with two matrix products, which is what
    keeps the cubic term in MAX's GEMM.

    `vpad` is the reflector as a full-length vector -- zero at and above
    `k`, `1` at `k + 1`, `v` below -- so the caller can multiply the
    *whole* matrix by it and keep the leading block untouched for free,
    rather than staging the trailing block dense on every column.

    `scratch` is `_PANEL_THREADS + 1` entries for the norm reduction, the
    same shape `geqr2_panel` uses.

    Launch on the accelerator with `grid_dim=1`,
    `block_dim=_PANEL_THREADS`; the host path runs it single-threaded.
    """
    var t = _lane[gpu]()
    var nt = _lanes[gpu]()
    var k0 = Int(k)
    var rows = Int(n)
    var first = k0 + 1

    # ||x|| over the column strictly below the subdiagonal.
    var partial = Scalar[dtype](0)
    var i = first + 1 + t
    while i < rows:
        var value = a[Coord(i, k0)]
        partial += value * value
        i += nt
    var below = _block_sum[dtype, gpu](partial, t, nt)
    var alpha = a[Coord(first, k0)]

    # Already tridiagonal in this column: the reflector is the identity,
    # `tau = 0`, and the scaling that would divide by zero never runs.
    if below == 0:
        if t == 0:
            tau.store[1](Coord(k0), Scalar[dtype](0))
        i = t
        while i < rows:
            var one_at = Scalar[dtype](1) if i == first else Scalar[dtype](0)
            vpad.store[1](Coord(i), one_at)
            i += nt
        _sync[gpu]()
        return

    var beta = sqrt(alpha * alpha + below)
    if alpha > 0:
        beta = -beta
    var this_tau = (beta - alpha) / beta
    var scale = Scalar[dtype](1) / (alpha - beta)

    i = first + 1 + t
    while i < rows:
        a.store[1](Coord(i, k0), a[Coord(i, k0)] * scale)
        i += nt
    if t == 0:
        a.store[1](Coord(first, k0), beta)
        tau.store[1](Coord(k0), this_tau)
    _sync[gpu]()

    # `vpad`: zero at and above `k`, the implicit `1` at `k + 1`, `v` below.
    i = t
    while i < rows:
        var value = Scalar[dtype](0)
        if i == first:
            value = Scalar[dtype](1)
        elif i > first:
            value = a[Coord(i, k0)]
        vpad.store[1](Coord(i), value)
        i += nt
    _sync[gpu]()


def latrd_column[
    dtype: DType,
    ALayout: TensorLayout,
    LLayout: TensorLayout,
    target: StaticString = "cpu",
](
    a: _View[dtype, ALayout, _],
    left: _View[dtype, LLayout, _],
    k0: Int,
    j: Int,
    half: Int,
    n: Int,
    ctx: DeviceContext,
) raises where dtype.is_floating_point():
    """Bring column `k0 + j` up to date with the panel's own reflectors.
    The first half of LAPACK's `latrd` inner step.

    A blocked tridiagonal reduction defers the trailing update to the end
    of the panel, so when column `i = k0 + j` is reached the matrix still
    lacks the rank-two updates of the `j` columns before it. This applies
    exactly those, and only to the one column the reflector is about to be
    formed from:

        A[i:, i] -= V[i:, :j] @ W[i, :j]^T + W[i:, :j] @ V[i, :j]^T

    `left` is the panel's `[V | W]`, `V` in columns `0 .. half-1` and `W`
    in columns `half .. 2*half-1`, which is the operand
    `_subtract_panel` later hands to the GEMM -- so the panel is
    accumulated once and read twice, here per column and there per panel.

    Nothing happens at `j == 0`: the first column of a panel is already
    current, and the pair (`latrd_column`, `sytd2_column`) degenerates to
    `sytd2_column` alone, which is the unblocked step.

    Independent per row, so it is one `max.algorithm.elementwise` on the
    accelerator and `_parallel` on the host
    -- the shape `gemv_sub` uses, and for the same reason: one element per
    row is below `elementwise`'s count threshold however much work each
    row carries.

    The reflector itself is `sytd2_column`, called immediately after this
    on the updated column.
    """
    if j <= 0:
        return
    var i = k0 + j
    var rows = n - i
    if rows <= 0:
        return

    @always_inline
    def update_row(index: Int) {var}:
        var row = i + index
        var total = a[Coord(row, i)]
        for c in range(j):
            total = total - left[Coord(row, c)] * left[Coord(i, half + c)]
            total = total - left[Coord(row, half + c)] * left[Coord(i, c)]
        a.store[1](Coord(row, i), total)

    comptime if target == "cpu":
        _parallel(update_row, rows, rows * j * 4)
    else:

        @always_inline
        def update[
            w: Int, alignment: Int = 1
        ](coord: Coord) {
            var a, var left, var i, var j, var half, var update_row
        }:
            update_row(coord_to_index_list(coord)[0])

        elementwise[simd_width=1, target=target](update, Coord(rows), ctx)


def latrd_w[
    dtype: DType,
    VLayout: TensorLayout,
    PLayout: TensorLayout,
    LLayout: TensorLayout,
    RLayout: TensorLayout,
    TauLayout: TensorLayout,
    target: StaticString = "cpu",
](
    vpad: _View[dtype, VLayout, _],
    p: _View[dtype, PLayout, _],
    left: _View[dtype, LLayout, _],
    right: _View[dtype, LLayout, _],
    red: _View[dtype, RLayout, _],
    tau: _View[dtype, TauLayout, _],
    k0: Int,
    j: Int,
    half: Int,
    n: Int,
    ctx: DeviceContext,
) raises where dtype.is_floating_point():
    """Build column `j` of a `latrd` panel's `W`, and park `v` and `w` in
    the two GEMM operands. The second half of LAPACK's `latrd` inner step.

    `p` is the *raw* product `A v`, where `A` is the matrix as stored --
    still missing the panel's own rank-two updates, exactly as
    `latrd_column`'s column was. Those updates are applied here instead of
    to the matrix, out of the `j` vectors already in the panel:

        p_current = p - V (W^T v) - W (V^T v)
        w         = tau * p_current - (tau^2 / 2) (p_current . v) v

    and `p_current . v = p . v - 2 sum_c (V^T v)_c (W^T v)_c` falls out of
    the same three reductions, so the whole step needs `2j + 1` dot
    products and no second pass. At `j == 0` it is
    `w = tau * p - (tau^2 / 2) (p . v) v`, the unblocked formula, with `p .
    v` computed here rather than by a separate `dot` -- which is what takes
    the per-column device-to-host synchronization out of the reduction.

    **Three launches, one per phase, because the middle one is the only
    part with a cross-thread dependency.** The `2j + 1` reductions are
    independent of each other, so they are one task each; the scalar
    `alpha` needs all of them and is one thread; the `w` build and the two
    operand stores are independent per row. Phases one and three take
    `gemv_sub`'s shape -- `_parallel` on the
    host, one `elementwise` on the accelerator -- and that is what keeps
    the `O(n j)` arithmetic off a single thread. As one single-block
    kernel it ran serially on the host and `sytrd` got monotonically
    *slower* from `block = 8` to `block = 64`, which is the shape a serial
    term makes in a panel-width sweep.

    `red` is `2 * half + 2` entries: `p . v` at `0`, `V^T v` at `1 ..
    j`, `W^T v` at `j + 1 .. 2j`, and `alpha` in the last slot, which is
    fixed rather than at `2j + 1` so the build phase reads one index
    whatever the panel column is.

    `tau` is read from the device, at `tau[k0 + j]`, for the same reason
    the reductions are: a host read of the scale would be a
    synchronization per column. A zero `tau` -- a column that was already
    reduced -- needs no branch, because it scales `w` to zero and the
    panel's update then adds nothing.

    **`w` is forced to zero at and above row `i = k0 + j`, and that is
    load-bearing.** `v` already vanishes there, but `p` does not: it is `A
    v` over the whole matrix, so its leading entries are the rows the
    reflector does not touch. Leaving them in `w` would make the panel's
    update write the columns where the reflectors are packed, and the
    factorization would lose the vectors it needs to form `Q`.

    The two operands are `left = [V | W]` and `right = [W | V]`, each `n x
    2*half` with `V`/`W` in the leading half -- so `left @ right^T` is
    `sum_c (v_c w_c^T + w_c v_c^T)`, the panel's whole symmetric rank-`2j`
    update in one GEMM with `transpose_b=True`. That identity is what lets
    numax skip the `syr2k` MAX does not ship.
    """
    var i = k0 + j
    var first = i + 1
    var cols = 2 * j + 1
    var slot = 2 * half + 1

    # Phase one: the `2j + 1` reductions, one task each. The two vectors are
    # read as `n x 1` matrices.
    var pm = TileTensor(p.ptr_at_offset(Coord(0)), row_major(Coord(n, 1)))
    var vm = TileTensor(vpad.ptr_at_offset(Coord(0)), row_major(Coord(n, 1)))
    var rows = n - first

    @always_inline
    def reduce_one(r: Int) {var}:
        var total: Scalar[dtype]
        if r == 0:
            total = _strided_dot(pm, first, 0, vm, first, 0, rows)
        else:
            var c = r - 1 if r <= j else half + r - 1 - j
            total = _strided_dot(left, first, c, vm, first, 0, rows)
        red.store[1](Coord(r), total)

    comptime if target == "cpu":
        var v = _host_vector(vm, first, 0, rows, down=True)
        _host_dots(pm, first, 0, 1, v, red, 0)
        _host_dots(left, first, 0, j, v, red, 1)
        _host_dots(left, first, half, j, v, red, j + 1)
    else:

        @always_inline
        def reduce_all[
            w: Int, alignment: Int = 1
        ](coord: Coord) {var p, var vpad, var left, var red, var reduce_one}:
            reduce_one(coord_to_index_list(coord)[0])

        elementwise[simd_width=1, target=target](reduce_all, Coord(cols), ctx)

    # Phase two: `alpha`, which needs every reduction and is one scalar.
    @always_inline
    def fold_alpha() {var}:
        var this_tau = tau[Coord(i)]
        var total = red[Coord(0)]
        for c in range(j):
            total -= (
                Scalar[dtype](2) * red[Coord(1 + c)] * red[Coord(1 + j + c)]
            )
        red.store[1](
            Coord(slot), -this_tau * this_tau * total / Scalar[dtype](2)
        )

    comptime if target == "cpu":
        fold_alpha()
    else:

        @always_inline
        def fold[
            w: Int, alignment: Int = 1
        ](coord: Coord) {
            var red, var tau, var i, var j, var slot, var fold_alpha
        }:
            fold_alpha()

        elementwise[simd_width=1, target=target](fold, Coord(1), ctx)

    # Phase three: the masked axpy and the two operand stores, per row.
    @always_inline
    def build_row(row: Int) {var}:
        var this_tau = tau[Coord(i)]
        var alpha = red[Coord(slot)]
        var v = vpad[Coord(row)]
        var w = Scalar[dtype](0)
        if row >= first:
            var acc = p[Coord(row)]
            for c in range(j):
                acc -= left[Coord(row, c)] * red[Coord(1 + j + c)]
                acc -= left[Coord(row, half + c)] * red[Coord(1 + c)]
            w = this_tau * acc + alpha * v
        left.store[1](Coord(row, j), v)
        left.store[1](Coord(row, half + j), w)
        right.store[1](Coord(row, j), w)
        right.store[1](Coord(row, half + j), v)

    comptime if target == "cpu":
        _parallel(build_row, n, n * (4 * j + 6))
    else:

        @always_inline
        def build[
            w: Int, alignment: Int = 1
        ](coord: Coord) {
            var p,
            var vpad,
            var left,
            var right,
            var red,
            var tau,
            var i,
            var first,
            var j,
            var half,
            var slot,
            var build_row,
        }:
            build_row(coord_to_index_list(coord)[0])

        elementwise[simd_width=1, target=target](build, Coord(n), ctx)


def labrd_column[
    dtype: DType,
    ALayout: TensorLayout,
    LLayout: TensorLayout,
    XLayout: TensorLayout,
    YLayout: TensorLayout,
    RLayout: TensorLayout,
    target: StaticString = "cpu",
](
    a: _View[dtype, ALayout, _],
    left: _View[dtype, LLayout, _],
    x: _View[dtype, XLayout, _],
    y: _View[dtype, YLayout, _],
    right: _View[dtype, RLayout, _],
    k0: Int,
    j: Int,
    m: Int,
    ctx: DeviceContext,
) raises where dtype.is_floating_point():
    """Bring column `k0 + j` up to date with the panel's own reflectors.
    The first of LAPACK's `labrd` four steps.

    A blocked bidiagonal reduction defers the trailing update to the end
    of the panel, so when column `i = k0 + j` is reached the matrix still
    lacks the `j` rank-one pairs before it. This applies exactly those,
    and only to the one column the left reflector is about to be formed
    from:

        A[i:, i] -= V[i:, :j] Y[i, :j]^T + X[i:, :j] U[i, :j]^T

    `V` is the left reflectors as columns of `left` and `U` the right
    reflectors as rows of `right`, both in the layout `Bidiagonal`
    documents; `Y` and `X` are the corrections `labrd_y` and `labrd_x`
    accumulate. Nothing happens at `j == 0`, where the pair
    (`labrd_column`, `gebd2_col`) degenerates to `gebd2_col` alone, which
    is the unblocked step.

    Independent per row, so it is `gemv_sub`'s shape: `_parallel` on
    the host, one `elementwise` on the
    accelerator.
    """
    if j <= 0:
        return
    var i = k0 + j
    var rows = m - i
    if rows <= 0:
        return

    @always_inline
    def update_row(index: Int) {var}:
        var row = i + index
        var total = a[Coord(row, i)]
        for c in range(j):
            total -= left[Coord(row, k0 + c)] * y[Coord(i, c)]
            total -= x[Coord(row, c)] * right[Coord(k0 + c, i)]
        a.store[1](Coord(row, i), total)

    comptime if target == "cpu":
        _parallel(update_row, rows, rows * j * 4)
    else:

        @always_inline
        def update[
            w: Int, alignment: Int = 1
        ](coord: Coord) {
            var a,
            var left,
            var x,
            var y,
            var right,
            var i,
            var j,
            var k0,
            var update_row,
        }:
            update_row(coord_to_index_list(coord)[0])

        elementwise[simd_width=1, target=target](update, Coord(rows), ctx)


def labrd_row[
    dtype: DType,
    ALayout: TensorLayout,
    LLayout: TensorLayout,
    XLayout: TensorLayout,
    YLayout: TensorLayout,
    RLayout: TensorLayout,
    target: StaticString = "cpu",
](
    a: _View[dtype, ALayout, _],
    left: _View[dtype, LLayout, _],
    x: _View[dtype, XLayout, _],
    y: _View[dtype, YLayout, _],
    right: _View[dtype, RLayout, _],
    k0: Int,
    j: Int,
    n: Int,
    ctx: DeviceContext,
) raises where dtype.is_floating_point():
    """Bring row `k0 + j` up to date with the panel's reflectors, the
    left one of this very column included. The third of `labrd`'s steps.

        A[i, i+1:] -= V[i, :j+1] Y[i+1:, :j+1]^T + X[i, :j] U[i+1:, :j]^T

    The `j + 1` rather than `j` is the point: the left reflector formed a
    moment ago is deferred like every other, so the row the right
    reflector is taken from has to carry it. `V[i, j]` is the reflector's
    own unit entry, so the term is `Y[:, j]` unscaled -- which is why this
    step runs at `j == 0` where `labrd_column` does not.

    Independent per column, `gemv_sub`'s shape again.
    """
    var i = k0 + j
    var cols = n - i - 1
    if cols <= 0:
        return

    @always_inline
    def update_col(index: Int) {var}:
        var col = i + 1 + index
        var total = a[Coord(i, col)]
        for c in range(j + 1):
            total -= left[Coord(i, k0 + c)] * y[Coord(col, c)]
        for c in range(j):
            total -= x[Coord(i, c)] * right[Coord(k0 + c, col)]
        a.store[1](Coord(i, col), total)

    comptime if target == "cpu":
        _parallel(update_col, cols, cols * (j + 1) * 4)
    else:

        @always_inline
        def update[
            w: Int, alignment: Int = 1
        ](coord: Coord) {
            var a,
            var left,
            var x,
            var y,
            var right,
            var i,
            var j,
            var k0,
            var update_col,
        }:
            update_col(coord_to_index_list(coord)[0])

        elementwise[simd_width=1, target=target](update, Coord(cols), ctx)


def labrd_y[
    dtype: DType,
    PLayout: TensorLayout,
    LLayout: TensorLayout,
    XLayout: TensorLayout,
    YLayout: TensorLayout,
    RLayout: TensorLayout,
    RedLayout: TensorLayout,
    TauLayout: TensorLayout,
    target: StaticString = "cpu",
](
    t1: _View[dtype, PLayout, _],
    left: _View[dtype, LLayout, _],
    x: _View[dtype, XLayout, _],
    y: _View[dtype, YLayout, _],
    right: _View[dtype, RLayout, _],
    red: _View[dtype, RedLayout, _],
    tau: _View[dtype, TauLayout, _],
    k0: Int,
    j: Int,
    m: Int,
    n: Int,
    ctx: DeviceContext,
) raises where dtype.is_floating_point():
    """Build column `j` of a `labrd` panel's `Y`, the right-hand
    correction the left reflector leaves behind. `labrd`'s second step.

    `t1` is the *raw* product `v^T A` over the matrix as stored, still
    missing the panel's own deferred pairs. Those are applied here instead
    of to the matrix, out of the `j` vectors already in the panel:

        Y[:, j] = tauq * (t1 - Y (V^T v) - U^T (X^T v))

    masked to zero at and below row `i = k0 + j`, which is what confines
    the deferred update to the trailing block -- the unblocked reduction
    spells the same thing as `_zero_prefix` on `v^T A`.

    Two launches, for the reason `latrd_w` gives: the `2j` reductions are
    independent of each other and the build is independent per row, but
    the build needs every reduction. `red` is the `2 * width + 2` scratch
    they share, `V^T v` in `0 .. j-1` and `X^T v` in `j .. 2j-1`.

    `tauq` is read from the device at `tau[i]`, so the per-column
    `taus_left.to_host()[k]` of the unblocked reduction is gone. A zero
    `tauq` needs no branch: it scales the whole column to zero and the
    panel's update then adds nothing.
    """
    var i = k0 + j

    @always_inline
    def reduce_one(r: Int) {var}:
        red.store[1](
            Coord(r),
            _strided_dot(left, i, k0 + r, _second_view(left), i, i, m - i) if r
            < j else _strided_dot(x, i, r - j, left, i, i, m - i),
        )

    if j > 0:
        comptime if target == "cpu":
            var v = _host_vector(left, i, i, m - i, down=True)
            _host_dots(left, i, k0, j, v, red, 0)
            _host_dots(x, i, 0, j, v, red, j)
        else:

            @always_inline
            def reduce_all[
                w: Int, alignment: Int = 1
            ](coord: Coord) {
                var left,
                var x,
                var red,
                var i,
                var j,
                var k0,
                var m,
                var reduce_one,
            }:
                reduce_one(coord_to_index_list(coord)[0])

            elementwise[simd_width=1, target=target](
                reduce_all, Coord(2 * j), ctx
            )

    @always_inline
    def build_col(col: Int) {var}:
        var value = Scalar[dtype](0)
        if col > i:
            var acc = t1[Coord(col)]
            for c in range(j):
                acc -= y[Coord(col, c)] * red[Coord(c)]
                acc -= right[Coord(k0 + c, col)] * red[Coord(j + c)]
            value = tau[Coord(i)] * acc
        y.store[1](Coord(col, j), value)

    comptime if target == "cpu":
        _parallel(build_col, n, n * (4 * j + 4))
    else:

        @always_inline
        def build[
            w: Int, alignment: Int = 1
        ](coord: Coord) {
            var t1,
            var y,
            var right,
            var red,
            var tau,
            var i,
            var j,
            var k0,
            var build_col,
        }:
            build_col(coord_to_index_list(coord)[0])

        elementwise[simd_width=1, target=target](build, Coord(n), ctx)


def labrd_x[
    dtype: DType,
    PLayout: TensorLayout,
    LLayout: TensorLayout,
    XLayout: TensorLayout,
    YLayout: TensorLayout,
    RLayout: TensorLayout,
    RedLayout: TensorLayout,
    TauLayout: TensorLayout,
    target: StaticString = "cpu",
](
    t2: _View[dtype, PLayout, _],
    left: _View[dtype, LLayout, _],
    x: _View[dtype, XLayout, _],
    y: _View[dtype, YLayout, _],
    right: _View[dtype, RLayout, _],
    red: _View[dtype, RedLayout, _],
    tau: _View[dtype, TauLayout, _],
    k0: Int,
    j: Int,
    m: Int,
    n: Int,
    ctx: DeviceContext,
) raises where dtype.is_floating_point():
    """Build column `j` of a `labrd` panel's `X`, the left-hand correction
    the right reflector leaves behind. `labrd`'s fourth step.

    `t2` is the raw product `A u` over the matrix as stored; the panel's
    deferred pairs, this column's left reflector included, are applied
    here:

        X[:, j] = taup * (t2 - V (Y^T u) - X (U u))

    masked to zero at and above row `i = k0 + j`, the mirror of `labrd_y`'s
    mask and of the unblocked reduction's `_zero_prefix` on `A u`. The
    `Y^T u` reduction runs over `j + 1` columns rather than `j` for the
    reason `labrd_row` gives: the left reflector of this very column is
    deferred too.

    Two launches and a shared `red`, `Y^T u` in `0 .. j` and `U u` in
    `j+1 .. 2j`. `taup` is read from the device at `tau[i]`.
    """
    var i = k0 + j

    @always_inline
    def reduce_one(r: Int) {var}:
        var first = i + 1
        var length = n - first
        red.store[1](
            Coord(r),
            _strided_dot(
                y, first, r, right, i, first, length, b_down=False
            ) if r
            <= j else _strided_dot(
                right,
                k0 + r - j - 1,
                first,
                _second_view(right),
                i,
                first,
                length,
                a_down=False,
                b_down=False,
            ),
        )

    comptime if target == "cpu":
        var u = _host_vector(right, i, i + 1, n - i - 1, down=False)
        _host_dots(y, i + 1, 0, j + 1, u, red, 0)
        _host_dots[rows=True](right, k0, i + 1, j, u, red, j + 1)
    else:

        @always_inline
        def reduce_all[
            w: Int, alignment: Int = 1
        ](coord: Coord) {
            var y,
            var right,
            var red,
            var i,
            var j,
            var k0,
            var n,
            var reduce_one,
        }:
            reduce_one(coord_to_index_list(coord)[0])

        elementwise[simd_width=1, target=target](
            reduce_all, Coord(2 * j + 1), ctx
        )

    @always_inline
    def build_row(row: Int) {var}:
        var value = Scalar[dtype](0)
        if row > i:
            var acc = t2[Coord(row)]
            for c in range(j + 1):
                acc -= left[Coord(row, k0 + c)] * red[Coord(c)]
            for c in range(j):
                acc -= x[Coord(row, c)] * red[Coord(j + 1 + c)]
            value = tau[Coord(i)] * acc
        x.store[1](Coord(row, j), value)

    comptime if target == "cpu":
        _parallel(build_row, m, m * (4 * j + 6))
    else:

        @always_inline
        def build[
            w: Int, alignment: Int = 1
        ](coord: Coord) {
            var t2,
            var left,
            var x,
            var red,
            var tau,
            var i,
            var j,
            var k0,
            var build_row,
        }:
            build_row(coord_to_index_list(coord)[0])

        elementwise[simd_width=1, target=target](build, Coord(m), ctx)


def lahr2_column[
    dtype: DType,
    ALayout: TensorLayout,
    VLayout: TensorLayout,
    YLayout: TensorLayout,
    TLayout: TensorLayout,
    RedLayout: TensorLayout,
    target: StaticString = "cpu",
](
    a: _View[dtype, ALayout, _],
    v: _View[dtype, VLayout, _],
    y: _View[dtype, YLayout, _],
    t_block: _View[dtype, TLayout, _],
    red: _View[dtype, RedLayout, _],
    k0: Int,
    j: Int,
    half: Int,
    n: Int,
    ctx: DeviceContext,
) raises where dtype.is_floating_point():
    """Bring column `k0 + j` up to date with the panel's own reflectors,
    both sides. The first half of LAPACK's `lahr2` inner step.

    A blocked Hessenberg reduction defers the trailing update to the end
    of the panel, so when column `i = k0 + j` is reached the matrix still
    lacks the two-sided update of the `j` reflectors before it. The
    similarity is `Q^T A Q` with `Q = I - V T V^T`, so the column owes two
    things, and they are applied in that order:

        b = A[:, i] - Y[:, :j] V[i, :j]^T        (the right factor)
        b = b - V[:, :j] T[:j, :j]^T (V[:, :j]^T b)   (the left factor)

    `Y = A V T` is what `lahr2_y` accumulates. The right factor touches
    every row, because `A Q` is a column operation; the left one touches
    only rows `k0 + 1` onward, because every `v` vanishes above there.
    Nothing happens at `j == 0`, where the pair (`lahr2_column`,
    `sytd2_column`) degenerates to `sytd2_column` alone -- the unblocked
    step.

    Four launches, because the left factor is three dependent phases: the
    `j` dot products `V^T b`, the `j x j` triangular multiply by `T^T`,
    and the axpy back. Each is independent across the axis it is launched
    over, so each takes `gemv_sub`'s shape -- `_parallel` on
    the host, one `elementwise` on the accelerator --
    and none of the `O(n j)` arithmetic sits on a single thread.

    `red` is the `2 * half + 2` scratch the panel shares: `V^T b` in
    `0 .. j-1` and `T^T (V^T b)` in `half .. half+j-1`, written to a
    second range rather than in place so the triangular multiply needs no
    ordering rule.

    `v` is the reduction's packed reflector matrix -- column `c` is the
    full-length `v_c`, zero at and above row `c`, `1` at row `c + 1` --
    so the panel's `V` is its columns `k0 .. k0+j-1` and needs no staging
    to be read here. The trailing GEMMs want it dense and pack it once per
    panel.
    """
    if j <= 0:
        return
    var i = k0 + j

    # Phase one: the deferred right update, over the whole column.
    @always_inline
    def defer_row(row: Int) {var}:
        var total = a[Coord(row, i)]
        for c in range(j):
            total -= y[Coord(row, c)] * v[Coord(i, k0 + c)]
        a.store[1](Coord(row, i), total)

    comptime if target == "cpu":
        _parallel(defer_row, n, n * j * 3)
    else:

        @always_inline
        def defer[
            w: Int, alignment: Int = 1
        ](coord: Coord) {
            var a, var y, var v, var i, var j, var k0, var defer_row
        }:
            defer_row(coord_to_index_list(coord)[0])

        elementwise[simd_width=1, target=target](defer, Coord(n), ctx)

    # Phase two: `w = V^T b`, one dot product per panel column.
    @always_inline
    def reduce_one(c: Int) {var}:
        red.store[1](
            Coord(c),
            _strided_dot(v, k0 + 1, k0 + c, a, k0 + 1, i, n - k0 - 1),
        )

    comptime if target == "cpu":
        var b = _host_vector(a, k0 + 1, i, n - k0 - 1, down=True)
        _host_dots(v, k0 + 1, k0, j, b, red, 0)
    else:

        @always_inline
        def reduce_all[
            w: Int, alignment: Int = 1
        ](coord: Coord) {
            var a, var v, var red, var i, var j, var k0, var n, var reduce_one
        }:
            reduce_one(coord_to_index_list(coord)[0])

        elementwise[simd_width=1, target=target](reduce_all, Coord(j), ctx)

    # Phase two and a half: `w <- T^T w`, `T` upper triangular so entry
    # `c` reads `T[0:c+1, c]`.
    @always_inline
    def fold_one(c: Int) {var}:
        var total = Scalar[dtype](0)
        for r in range(c + 1):
            total += t_block[Coord(r, c)] * red[Coord(r)]
        red.store[1](Coord(half + c), total)

    comptime if target == "cpu":
        for c in range(j):
            fold_one(c)
    else:

        @always_inline
        def fold[
            w: Int, alignment: Int = 1
        ](coord: Coord) {var t_block, var red, var half, var fold_one}:
            fold_one(coord_to_index_list(coord)[0])

        elementwise[simd_width=1, target=target](fold, Coord(j), ctx)

    # Phase three: `b -= V w`, over the rows the reflectors reach.
    var rows = n - k0 - 1
    if rows <= 0:
        return

    @always_inline
    def apply_row(index: Int) {var}:
        var row = k0 + 1 + index
        var total = a[Coord(row, i)]
        for c in range(j):
            total -= v[Coord(row, k0 + c)] * red[Coord(half + c)]
        a.store[1](Coord(row, i), total)

    comptime if target == "cpu":
        _parallel(apply_row, rows, rows * j * 3)
    else:

        @always_inline
        def apply[
            w: Int, alignment: Int = 1
        ](coord: Coord) {
            var a, var v, var red, var i, var j, var k0, var half, var apply_row
        }:
            apply_row(coord_to_index_list(coord)[0])

        elementwise[simd_width=1, target=target](apply, Coord(rows), ctx)


def lahr2_y[
    dtype: DType,
    PLayout: TensorLayout,
    VLayout: TensorLayout,
    YLayout: TensorLayout,
    TLayout: TensorLayout,
    RedLayout: TensorLayout,
    TauLayout: TensorLayout,
    target: StaticString = "cpu",
](
    p: _View[dtype, PLayout, _],
    v: _View[dtype, VLayout, _],
    y: _View[dtype, YLayout, _],
    t_block: _View[dtype, TLayout, _],
    red: _View[dtype, RedLayout, _],
    tau: _View[dtype, TauLayout, _],
    k0: Int,
    j: Int,
    n: Int,
    ctx: DeviceContext,
) raises where dtype.is_floating_point():
    """Build column `j` of a `lahr2` panel's `Y = A V T`, and the matching
    column of `T`. The second half of `lahr2`'s inner step.

    `p` is the *raw* product `A v_j` over the matrix as stored. It needs
    no correction for the panel's deferred update -- `v_j` vanishes at and
    above row `i = k0 + j`, so the product reads only columns `i + 1`
    onward, and those still hold the values the panel started with. What
    it does need is the recurrence that makes `Y` the product `A V T`
    rather than a list of `A v_c`:

        z       = V[:, :j]^T v_j
        Y[:, j] = tauq * (p - Y[:, :j] z)
        T[:j, j] = -tauq * T[:j, :j] z,   T[j, j] = tauq

    which is `larft`'s own recurrence for `T` sharing `z` with `Y`, so the
    panel pays for those `j` dot products once. Building `T` here rather
    than calling `larft_from_gram` at the end of the panel is forced:
    `lahr2_column` needs `T[:j, :j]` at column `j`, and rebuilding it per
    column would be `O(n j^2)` of reductions against this `O(n j)`.

    Three launches, the shape `labrd_y` uses: the `j` reductions are
    independent of each other, the `Y` build is independent per row and
    needs all of them, and the `T` column is independent per entry.
    `red` holds `z` in `0 .. j-1`.

    `tauq` is read from the device at `tau[i]`, so the per-column
    `taus.to_host()[k]` of the unblocked reduction -- a synchronization
    per column -- is gone. A zero `tau` needs no branch: it scales this
    column of `Y` and of `T` to zero, `T`'s row `j` follows by induction,
    and the panel's updates then see a reflector that is the identity.
    """
    var i = k0 + j

    @always_inline
    def reduce_one(c: Int) {var}:
        red.store[1](
            Coord(c),
            _strided_dot(
                v, i + 1, k0 + c, _second_view(v), i + 1, i, n - i - 1
            ),
        )

    if j > 0:
        comptime if target == "cpu":
            var dense = _host_vector(v, i + 1, i, n - i - 1, down=True)
            _host_dots(v, i + 1, k0, j, dense, red, 0)
        else:

            @always_inline
            def reduce_all[
                w: Int, alignment: Int = 1
            ](coord: Coord) {
                var v, var red, var i, var j, var k0, var n, var reduce_one
            }:
                reduce_one(coord_to_index_list(coord)[0])

            elementwise[simd_width=1, target=target](reduce_all, Coord(j), ctx)

    @always_inline
    def build_row(row: Int) {var}:
        var acc = p[Coord(row)]
        for c in range(j):
            acc -= y[Coord(row, c)] * red[Coord(c)]
        y.store[1](Coord(row, j), tau[Coord(i)] * acc)

    comptime if target == "cpu":
        _parallel(build_row, n, n * (2 * j + 3))
    else:

        @always_inline
        def build[
            w: Int, alignment: Int = 1
        ](coord: Coord) {
            var p, var y, var red, var tau, var i, var j, var build_row
        }:
            build_row(coord_to_index_list(coord)[0])

        elementwise[simd_width=1, target=target](build, Coord(n), ctx)

    @always_inline
    def build_t(c: Int) {var}:
        if c == j:
            t_block.store[1](Coord(j, j), tau[Coord(i)])
            return
        var total = Scalar[dtype](0)
        for r in range(c, j):
            total += t_block[Coord(c, r)] * red[Coord(r)]
        t_block.store[1](Coord(c, j), -tau[Coord(i)] * total)

    comptime if target == "cpu":
        for c in range(j + 1):
            build_t(c)
    else:

        @always_inline
        def fill_t[
            w: Int, alignment: Int = 1
        ](coord: Coord) {
            var t_block, var red, var tau, var i, var j, var build_t
        }:
            build_t(coord_to_index_list(coord)[0])

        elementwise[simd_width=1, target=target](fill_t, Coord(j + 1), ctx)


def gebd2_col[
    dtype: DType,
    ALayout: TensorLayout,
    VLayout: TensorLayout,
    TauLayout: TensorLayout,
    SLayout: TensorLayout,
    gpu: Bool = False,
](
    a: _KernelView[dtype, ALayout],
    left: _KernelView[dtype, VLayout],
    tau: _KernelView[dtype, TauLayout],
    scratch: _KernelView[dtype, SLayout],
    k: Int32,
    m: Int32,
) where dtype.is_floating_point():
    """Form the left Householder reflector of a bidiagonal reduction's
    column `k`, and write it as column `k` of the dense `left`.

    The reflector annihilates `a[k+1.., k]` against `a[k, k]`. Unlike
    `sytd2_column` it does not pack the vector into `a`: it writes the
    full-length vector -- zero above `k`, `1` at `k`, `v` below -- into
    `left[:, k]`, then sets `a[k, k]` to the new diagonal entry and zeroes
    the column below it. The caller applies the reflector to the *other*
    columns with two matrix products, so column `k` is finished here.

    Launch on the accelerator with `grid_dim=1`,
    `block_dim=_PANEL_THREADS`; the host path runs it single-threaded.
    """
    var t = _lane[gpu]()
    var nt = _lanes[gpu]()
    var k0 = Int(k)
    var rows = Int(m)

    var partial = Scalar[dtype](0)
    var i = k0 + 1 + t
    while i < rows:
        var value = a[Coord(i, k0)]
        partial += value * value
        i += nt
    var below = _block_sum[dtype, gpu](partial, t, nt)
    var alpha = a[Coord(k0, k0)]

    if below == 0:
        if t == 0:
            tau.store[1](Coord(k0), Scalar[dtype](0))
        i = t
        while i < rows:
            var one_at = Scalar[dtype](1) if i == k0 else Scalar[dtype](0)
            left.store[1](Coord(i, k0), one_at)
            i += nt
        _sync[gpu]()
        return

    var beta = sqrt(alpha * alpha + below)
    if alpha > 0:
        beta = -beta
    var this_tau = (beta - alpha) / beta
    var scale = Scalar[dtype](1) / (alpha - beta)

    i = t
    while i < rows:
        var value = Scalar[dtype](0)
        if i == k0:
            value = Scalar[dtype](1)
        elif i > k0:
            value = a[Coord(i, k0)] * scale
        left.store[1](Coord(i, k0), value)
        i += nt
    _sync[gpu]()

    i = k0 + 1 + t
    while i < rows:
        a.store[1](Coord(i, k0), Scalar[dtype](0))
        i += nt
    if t == 0:
        a.store[1](Coord(k0, k0), beta)
        tau.store[1](Coord(k0), this_tau)
    _sync[gpu]()


def gebd2_row[
    dtype: DType,
    ALayout: TensorLayout,
    ULayout: TensorLayout,
    TauLayout: TensorLayout,
    SLayout: TensorLayout,
    gpu: Bool = False,
](
    a: _KernelView[dtype, ALayout],
    right: _KernelView[dtype, ULayout],
    tau: _KernelView[dtype, TauLayout],
    scratch: _KernelView[dtype, SLayout],
    k: Int32,
    n: Int32,
) where dtype.is_floating_point():
    """Form the right Householder reflector of a bidiagonal reduction's
    row `k`, and write it as row `k` of the dense `right`.

    The mirror of `gebd2_col` along the row: it annihilates
    `a[k, k+2..]` against `a[k, k+1]`, writes the full-length vector --
    zero through `k`, `1` at `k + 1`, `u` beyond -- into `right[k, :]`,
    then sets `a[k, k+1]` to the new superdiagonal entry and zeroes the row
    beyond it. The caller applies it to the other rows with two products.
    """
    var t = _lane[gpu]()
    var nt = _lanes[gpu]()
    var k0 = Int(k)
    var cols = Int(n)
    var first = k0 + 1

    var partial = Scalar[dtype](0)
    var j = first + 1 + t
    while j < cols:
        var value = a[Coord(k0, j)]
        partial += value * value
        j += nt
    var beyond = _block_sum[dtype, gpu](partial, t, nt)
    var alpha = a[Coord(k0, first)]

    if beyond == 0:
        if t == 0:
            tau.store[1](Coord(k0), Scalar[dtype](0))
        j = t
        while j < cols:
            var one_at = Scalar[dtype](1) if j == first else Scalar[dtype](0)
            right.store[1](Coord(k0, j), one_at)
            j += nt
        _sync[gpu]()
        return

    var beta = sqrt(alpha * alpha + beyond)
    if alpha > 0:
        beta = -beta
    var this_tau = (beta - alpha) / beta
    var scale = Scalar[dtype](1) / (alpha - beta)

    j = t
    while j < cols:
        var value = Scalar[dtype](0)
        if j == first:
            value = Scalar[dtype](1)
        elif j > first:
            value = a[Coord(k0, j)] * scale
        right.store[1](Coord(k0, j), value)
        j += nt
    _sync[gpu]()

    j = first + 1 + t
    while j < cols:
        a.store[1](Coord(k0, j), Scalar[dtype](0))
        j += nt
    if t == 0:
        a.store[1](Coord(k0, first), beta)
        tau.store[1](Coord(k0), this_tau)
    _sync[gpu]()


def laswp[
    dtype: DType,
    XLayout: TensorLayout,
    PLayout: TensorLayout,
    gpu: Bool = False,
](
    x: _KernelView[dtype, XLayout],
    pivots: _KernelView[DType.int32, PLayout],
    n: Int32,
) where dtype.is_floating_point():
    """Apply `getrf_panel`'s recorded row interchanges to a vector.

    LAPACK's `laswp`: walk `j` upward swapping `x[j]` with
    `x[pivots[j]]`, which reproduces on the right-hand side the same
    permutation the factorization applied to the matrix. Order matters --
    the interchanges compose -- so this is sequential and one thread does
    all of it. That is `n` swaps against a factorization's `n^3 / 3`
    flops, so there is nothing to parallelize that would matter.

    Launch on the accelerator with `grid_dim=1`, `block_dim=1`.
    """
    if _lane[gpu]() != 0:
        return
    for j in range(Int(n)):
        var other = Int(pivots[Coord(j)])
        if other != j:
            var keep = x[Coord(j)]
            x.store[1](Coord(j), x[Coord(other)])
            x.store[1](Coord(other), keep)


def trsv_diag[
    dtype: DType,
    ALayout: TensorLayout,
    XLayout: TensorLayout,
    upper: Bool,
    unit: Bool,
    trans: Bool = False,
    gpu: Bool = False,
](
    a: _KernelView[dtype, ALayout],
    x: _KernelView[dtype, XLayout],
    k: Int32,
    nb: Int32,
) where dtype.is_floating_point():
    """Solve the `nb x nb` triangular block at `(k, k)` against
    `x[k:k+nb]`, in place.

    The diagonal step of a blocked triangular solve: `upper` picks back
    substitution over forward, and `unit` says the stored diagonal is not
    the triangle's (which is what `getrf_panel` leaves for `L`).

    `trans=True` reads `a[p, i]` where the untransposed form reads
    `a[i, p]`, so `L^T` is solved against without materializing it. That
    is what a Cholesky solve's second half needs, and transposing an
    `n x n` matrix to get it would cost more than the solve.

    One thread, sequentially, because a substitution's row `i` needs row
    `i - 1` and the inner dot is only `nb` long. At the default `block` the
    whole routine is about 2000 scalar operations, run `n / block` times
    per triangle, against the `O(n^2)` of the updates between them -- so
    parallelizing it would be measuring noise. The updates are where the
    work is, and those are `gemv_sub`.

    Launch on the accelerator with `grid_dim=1`, `block_dim=1`.
    """
    if _lane[gpu]() != 0:
        return
    var k0 = Int(k)
    var n_b = Int(nb)

    for step in range(n_b):
        var i = (n_b - 1 - step) if upper else step
        var total = x[Coord(k0 + i)]
        if upper:
            for p in range(i + 1, n_b):
                total = total - _at[trans](a, k0 + i, k0 + p) * x[Coord(k0 + p)]
        else:
            for p in range(i):
                total = total - _at[trans](a, k0 + i, k0 + p) * x[Coord(k0 + p)]
        comptime if unit:
            x.store[1](Coord(k0 + i), total)
        else:
            x.store[1](Coord(k0 + i), total / a[Coord(k0 + i, k0 + i)])


def gemv_sub[
    dtype: DType,
    ALayout: TensorLayout,
    XLayout: TensorLayout,
    trans: Bool = False,
    target: StaticString = "cpu",
](
    a: _View[dtype, ALayout, _],
    x: _View[dtype, XLayout, _],
    row0: Int,
    col0: Int,
    rows: Int,
    cols: Int,
    ctx: DeviceContext,
) raises where dtype.is_floating_point():
    """`x[row0:row0+rows] -= a[row0:, col0:] @ x[col0:col0+cols]`.

    The update between two diagonal steps of a blocked triangular solve,
    and the only `O(n^2)` part of one. Independent per row, so it is one
    `max.algorithm.elementwise`.

    Reads a strided block of `a` directly rather than packing it, which is
    the difference between this and the trailing update of a
    factorization: an elementwise body does its own addressing, so the
    stride is not a problem here the way it is for `matmul`. Writing the
    result into the same vector it reads is safe because the two ranges
    are disjoint by construction -- `x[col0:col0+cols]` is already solved
    and `x[row0:]` is not yet.

    `trans=True` reads the block transposed, matching `trsv_diag`.
    """
    if rows <= 0 or cols <= 0:
        return

    @always_inline
    def update_row(index: Int) {var}:
        var row = row0 + index
        var total = x[Coord(row)]
        for j in range(cols):
            total = total - _at[trans](a, row, col0 + j) * x[Coord(col0 + j)]
        x.store[1](Coord(row), total)

    # `_parallel` on the host, for the reason `trsm_right_lower_t` gives:
    # one element per row is below `elementwise`'s count threshold however
    # much work each row does, and this is the `O(n^2)` of every vector
    # triangular solve.
    comptime if target == "cpu":
        _parallel(update_row, rows, rows * cols)
    else:

        @always_inline
        def update[
            w: Int, alignment: Int = 1
        ](coord: Coord) {
            var a, var x, var row0, var col0, var cols, var update_row
        }:
            update_row(coord_to_index_list(coord)[0])

        elementwise[simd_width=1, target=target](update, Coord(rows), ctx)


@always_inline
def _reflect[
    dtype: DType, Lay: TensorLayout, //, w: Int
](
    a: _View[dtype, Lay, _],
    tau: Scalar[dtype],
    col: Int,
    other: Int,
    rows: Int,
):
    """Apply the reflector stored below `a[col, col]` to the `w` columns from
    `other`: a vector of columns at a time, since in a row-major matrix one
    column at a time loads a cache line per element."""
    comptime scalar = align_of[Scalar[dtype]]()
    var dot = a.load[w, alignment=scalar](Coord(col, other))
    for r in range(col + 1, rows):
        dot += a[Coord(r, col)] * a.load[w, alignment=scalar](Coord(r, other))
    var factor = tau * dot
    a.store[w, alignment=scalar](
        Coord(col, other),
        a.load[w, alignment=scalar](Coord(col, other)) - factor,
    )
    for r in range(col + 1, rows):
        a.store[w, alignment=scalar](
            Coord(r, other),
            a.load[w, alignment=scalar](Coord(r, other))
            - factor * a[Coord(r, col)],
        )


def geqr2_panel[
    dtype: DType,
    ALayout: TensorLayout,
    TauLayout: TensorLayout,
    gpu: Bool = False,
](
    a: _KernelView[dtype, ALayout],
    tau: _KernelView[dtype, TauLayout],
    k: Int32,
    nb: Int32,
    m: Int32,
) where dtype.is_floating_point():
    """Unblocked Householder factorization of the panel at columns
    `k..k+nb`, rows `k..m`. LAPACK's `geqr2`.

    `nb` reflectors, each formed from one column and then applied to the
    columns still inside the panel. What it leaves behind is LAPACK's
    packed form: `a[k+j, k+j]` holds `R`'s diagonal entry, the entries
    below it hold the reflector's `v` with an implicit leading `1`, and
    `tau[k+j]` holds the scale. Nothing above the diagonal is touched.

    The columns to the *right* of the panel are left alone -- they are the
    trailing block's, and `qr`'s block reflector does those with three
    matrix products instead of `nb` rank-one updates. That split is the
    whole reason for blocking a QR.

    Launch on the accelerator with `grid_dim=1`,
    `block_dim=_PANEL_THREADS`; the host path runs it single-threaded.
    """
    var t = _lane[gpu]()
    var nt = _lanes[gpu]()
    var k0 = Int(k)
    var n_b = Int(nb)
    var rows = Int(m)

    for j in range(n_b):
        var col = k0 + j

        # ||x|| over the sub-column strictly below the diagonal, reduced by
        # `_block_sum`'s tree -- the same shape as `getrf_panel`'s pivot
        # scan.
        var partial = Scalar[dtype](0)
        var i = col + 1 + t
        while i < rows:
            var value = a[Coord(i, col)]
            partial += value * value
            i += nt
        var below = _block_sum[dtype, gpu](partial, t, nt)
        var alpha = a[Coord(col, col)]

        # A column already in reflected form has nothing below the
        # diagonal, so its reflector is the identity: `tau = 0`, and the
        # scaling that would divide by zero never runs.
        if below == 0:
            if t == 0:
                tau.store[1](Coord(col), Scalar[dtype](0))
            _sync[gpu]()
            continue

        var beta = sqrt(alpha * alpha + below)
        if alpha > 0:
            beta = -beta
        var this_tau = (beta - alpha) / beta
        var scale = Scalar[dtype](1) / (alpha - beta)

        i = col + 1 + t
        while i < rows:
            a.store[1](Coord(i, col), a[Coord(i, col)] * scale)
            i += nt
        if t == 0:
            a.store[1](Coord(col, col), beta)
            tau.store[1](Coord(col), this_tau)
        _sync[gpu]()

        # `H = I - tau v v^T` on the panel's remaining columns.
        comptime if gpu:
            # 2D warp-coalesced dot + update: 8 warps x 32 consecutive columns.
            var smem = stack_allocation[
                _PANEL_THREADS, Scalar[dtype], address_space=AddressSpace.shared
            ]()
            var tx = t & 31
            var ty = t >> 5
            var c_base = j + 1
            while c_base < n_b:
                var c = c_base + tx
                var other = k0 + c
                var partial_dot = Scalar[dtype](0)
                if c < n_b:
                    var r = col + 1 + ty
                    while r + 8 * (_UNROLL - 1) < rows:
                        var x = _load_batch(a, r, col, 8, 0)
                        var y = _load_batch(a, r, other, 8, 0)
                        partial_dot += (x * y).reduce_add()
                        r += 8 * _UNROLL
                    while r < rows:
                        partial_dot += a[Coord(r, col)] * a[Coord(r, other)]
                        r += 8
                smem[unsafe_offset=ty * 32 + tx] = partial_dot
                _sync[gpu]()
                if ty == 0 and c < n_b:
                    var dot = a[Coord(col, other)]
                    for wy in range(8):
                        dot += smem[unsafe_offset=wy * 32 + tx]
                    var factor = this_tau * dot
                    smem[unsafe_offset=tx] = factor
                    a.store[1](Coord(col, other), a[Coord(col, other)] - factor)
                _sync[gpu]()
                if c < n_b:
                    var factor = smem[unsafe_offset=tx]
                    var r = col + 1 + ty
                    while r + 8 * (_UNROLL - 1) < rows:
                        var x = _load_batch(a, r, col, 8, 0)
                        var y = _load_batch(a, r, other, 8, 0)
                        _store_batch(a, y - factor * x, r, other, 8, 0)
                        r += 8 * _UNROLL
                    while r < rows:
                        a.store[1](
                            Coord(r, other),
                            a[Coord(r, other)] - factor * a[Coord(r, col)],
                        )
                        r += 8
                _sync[gpu]()
                c_base += 32
        else:
            comptime lanes = simd_width_of[dtype]()
            var c = j + 1
            while c + lanes <= n_b:
                _reflect[lanes](a, this_tau, col, k0 + c, rows)
                c += lanes
            while c < n_b:
                _reflect[1](a, this_tau, col, k0 + c, rows)
                c += 1


def larft_from_gram[
    dtype: DType,
    GLayout: TensorLayout,
    TauLayout: TensorLayout,
    TLayout: TensorLayout,
    target: StaticString = "cpu",
    transposed: Bool = False,
](
    gram: _View[dtype, GLayout, _],
    tau: _View[dtype, TauLayout, _],
    t_block: _View[dtype, TLayout, _],
    k: Int,
    nb: Int,
    ctx: DeviceContext,
) raises where dtype.is_floating_point():
    """Build the `nb x nb` triangular factor `T` of the panel's block
    reflector from `gram = V^T V`, so that `I - V T V^T` is the product of
    its `nb` Householder reflections. LAPACK's `larft`, forward and
    columnwise.

    This is what turns `nb` rank-one updates into three matrix products:
    with `T` in hand the trailing block's update is
    `C -= V (T^T (V^T C))`, and every factor of that is a GEMM. `V^T V` is
    one too, which is why it arrives computed: as dot products inside this
    routine it was half of a device QR.

    `T`'s column `i` is `-tau_i T[:i, :i] gram[:i, i]`. Read along a row,
    each entry needs only the entries to its left, so the rows are
    independent: one thread each and no barrier. Both triangles are
    written, since `t_block` is a view at this step's `nb` over a scratch
    sized for the widest one and holds the last step's entries.

    With `transposed` it writes `T^T`, so the caller that applies
    `I - V T^T V^T` reads it as it is.
    """

    @always_inline
    def build_row(q: Int) {var gram, var tau, var t_block, var k, var nb}:
        # `T[row, col]` lives at `(row, col)`, or at `(col, row)` when the
        # transpose is what is being built.
        @always_inline
        def at(col: Int) {var q} -> Coord[Int, Int]:
            comptime if transposed:
                return Coord(col, q)
            else:
                return Coord(q, col)

        for i in range(q):
            t_block.store[1](at(i), Scalar[dtype](0))
        t_block.store[1](at(q), tau[Coord(k + q)])
        for i in range(q + 1, nb):
            var total = Scalar[dtype](0)
            var r = q
            while r + _UNROLL <= i:
                var x = SIMD[dtype, _UNROLL](0)
                var y = SIMD[dtype, _UNROLL](0)
                comptime for u in range(_UNROLL):
                    x[u] = t_block[at(r + u)]
                    y[u] = gram[Coord(r + u, i)]
                total += (x * y).reduce_add()
                r += _UNROLL
            while r < i:
                total += t_block[at(r)] * gram[Coord(r, i)]
                r += 1
            t_block.store[1](at(i), -tau[Coord(k + i)] * total)

    comptime if target == "cpu":
        for q in range(nb):
            build_row(q)
    else:

        @always_inline
        def row[w: Int, alignment: Int = 1](coord: Coord) {var build_row}:
            build_row(coord_to_index_list(coord)[0])

        elementwise[simd_width=1, target=target](row, Coord(nb), ctx)


def pack_reflectors[
    dtype: DType,
    ALayout: TensorLayout,
    DLayout: TensorLayout,
    TLayout: TensorLayout,
    target: StaticString = "cpu",
](
    a: _View[dtype, ALayout, _],
    dst: _View[dtype, DLayout, _],
    dst_t: _View[dtype, TLayout, _],
    k: Int,
    nb: Int,
    rows: Int,
    ctx: DeviceContext,
) raises:
    """Materialize the panel's `V` -- unit lower trapezoidal, `rows x nb`
    -- into the dense `dst`, and its transpose into `dst_t`, in one
    launch.

    `geqr2_panel` stores `V` implicitly: the diagonal is an unwritten `1`,
    everything above it belongs to `R`, and only the strict lower trapezoid
    is really there. `matmul` cannot be told that, so the operand is built
    once per panel step -- and since it transposes `b` and never `a`, the
    step needs `V` for `V Y` and `V^T` for `V^T C` both. One walk over
    `(rows, nb)` writes each entry to both destinations; the transposed
    store is strided, but it was strided as its own launch too, and a
    launch is what this saves.
    """
    if rows <= 0 or nb <= 0:
        return

    @always_inline
    def fill[
        w: Int, alignment: Int = 1
    ](coord: Coord) {var a, var dst, var dst_t, var k, var nb}:
        var at = coord_to_index_list(coord)
        var i = at[0]
        var j = at[1]
        var value = Scalar[dtype](0)
        if i == j:
            value = Scalar[dtype](1)
        elif i > j:
            value = a[Coord(k + i, k + j)]
        dst.store[1](coord, value)
        dst_t.store[1](Coord(j, i), value)

    elementwise[simd_width=1, target=target](fill, Coord(rows, nb), ctx)


def trsm_diag[
    dtype: DType,
    ALayout: TensorLayout,
    BLayout: TensorLayout,
    upper: Bool,
    unit: Bool,
    trans: Bool = False,
    target: StaticString = "cpu",
](
    a: _View[dtype, ALayout, _],
    b: _View[dtype, BLayout, _],
    k: Int,
    nb: Int,
    rhs: Int,
    ctx: DeviceContext,
) raises where dtype.is_floating_point():
    """Solve the `nb x nb` triangular block at `(k, k)` against rows
    `k..k+nb` of `b`, for all `rhs` of its columns, in place.

    `trsv_diag` with a matrix on the right: same substitution, one per
    column of `b`. The columns are independent -- a substitution's
    dependency runs down the rows, not across -- so this is one
    `max.algorithm.elementwise` over `rhs` and needs no barrier, which is
    what makes it the multiple-right-hand-side case worth having rather
    than looping the vector version.

    `b` is the full right-hand side, `n x rhs`, addressed with offsets.
    `upper`, `unit` and `trans` mean what they mean in `trsv_diag`.
    """
    if nb <= 0 or rhs <= 0:
        return

    @always_inline
    def column[
        w: Int, alignment: Int = 1
    ](coord: Coord) {var a, var b, var k, var nb}:
        var c = coord_to_index_list(coord)[0]
        for step in range(nb):
            var i = (nb - 1 - step) if upper else step
            var total = b[Coord(k + i, c)]
            if upper:
                for p in range(i + 1, nb):
                    total = (
                        total - _at[trans](a, k + i, k + p) * b[Coord(k + p, c)]
                    )
            else:
                for p in range(i):
                    total = (
                        total - _at[trans](a, k + i, k + p) * b[Coord(k + p, c)]
                    )
            comptime if unit:
                b.store[1](Coord(k + i, c), total)
            else:
                b.store[1](Coord(k + i, c), total / a[Coord(k + i, k + i)])

    elementwise[simd_width=1, target=target](column, Coord(rhs), ctx)


def laswp_matrix[
    dtype: DType,
    BLayout: TensorLayout,
    PLayout: TensorLayout,
    target: StaticString = "cpu",
](
    b: _View[dtype, BLayout, _],
    pivots: _View[DType.int32, PLayout, _],
    n: Int,
    rhs: Int,
    ctx: DeviceContext,
) raises where dtype.is_floating_point():
    """`laswp` with a matrix on the right: apply the recorded row
    interchanges to every column of an `n x rhs` `b`.

    The interchanges compose, so the walk up `j` stays sequential; the
    columns do not, so each one gets its own lane. One
    `max.algorithm.elementwise` over `rhs`, `n` swaps each.
    """
    if rhs <= 0:
        return

    @always_inline
    def column[
        w: Int, alignment: Int = 1
    ](coord: Coord) {var b, var pivots, var n}:
        var c = coord_to_index_list(coord)[0]
        for j in range(n):
            var other = Int(pivots[Coord(j)])
            if other != j:
                var keep = b[Coord(j, c)]
                b.store[1](Coord(j, c), b[Coord(other, c)])
                b.store[1](Coord(other, c), keep)

    elementwise[simd_width=1, target=target](column, Coord(rhs), ctx)


def _trsm_right_staged[
    dtype: DType, ALayout: TensorLayout
](
    a: _KernelView[dtype, ALayout], k: Int32, nb: Int32, rows: Int32
) where dtype.is_floating_point():
    """`trsm_right_lower_t` with `L` in threadgroup memory and each thread's
    row in its own: one row a thread, `_PANEL_THREADS` rows a block."""
    var t = Int(thread_idx.x)
    var nt = Int(block_dim.x)
    var k0 = Int(k)
    var n_b = Int(nb)
    var l = stack_allocation[
        _STAGE * _STAGE, Scalar[dtype], address_space=AddressSpace.shared
    ]()
    var e = t
    while e < n_b * n_b:
        l[unsafe_offset=e] = a[Coord(k0 + e // n_b, k0 + e % n_b)]
        e += nt
    barrier()

    var row = k0 + n_b + Int(block_idx.x) * nt + t
    if row >= Int(rows):
        return
    var x = stack_allocation[_STAGE, Scalar[dtype]]()
    for j in range(n_b):
        x[unsafe_offset=j] = a[Coord(row, k0 + j)]
    for j in range(n_b):
        var total = x[unsafe_offset=j]
        for p in range(j):
            total -= x[unsafe_offset=p] * l[unsafe_offset=j * n_b + p]
        x[unsafe_offset=j] = total / l[unsafe_offset=j * n_b + j]
    for j in range(n_b):
        a.store[1](Coord(row, k0 + j), x[unsafe_offset=j])


def trsm_right_lower_t[
    dtype: DType, ALayout: TensorLayout, target: StaticString = "cpu"
](
    a: _View[dtype, ALayout, _],
    k: Int,
    nb: Int,
    rows: Int,
    ctx: DeviceContext,
) raises where dtype.is_floating_point():
    """`X := X @ L^-T` in place, for `X = a[k+nb:rows, k:k+nb]` and `L` the
    lower-triangular block at `(k, k)`.

    BLAS `trsm` at `side=Right, uplo=Lower, transa=T, diag=N`, which is the
    panel solve a right-looking Cholesky does after factoring its diagonal
    block. Every row of `X` solves against the same `L` and none of them
    depend on each other, so this is one `max.algorithm.elementwise` over
    `rows - k - nb` elements whose body forward-substitutes a row -- MAX
    picks the launch, numax writes no kernel, and the same call runs on
    either device.

    Does nothing when the panel is empty, which is the last block step.
    """
    var height = rows - k - nb
    if height <= 0:
        return

    comptime lanes = simd_width_of[dtype]()

    comptime element_bytes = align_of[Scalar[dtype]]()
    comptime vector_bytes = align_of[SIMD[dtype, lanes]]()

    var base = Int(a.unsafe_ptr())
    var stride = Int(a.layout.stride[0]().value())

    @always_inline
    def solve_row(index: Int) {var}:
        var row = k + nb + index
        # A wide access is only as aligned as the block's corner and its row
        # stride make it, and NVIDIA faults on one that is not, so the
        # vector-aligned loop runs only when every address it forms is.
        var wide = (
            stride % lanes == 0
            and _vector_aligned[dtype, lanes](base, stride, Coord(row, k))
            and _vector_aligned[dtype, lanes](base, stride, Coord(k, k))
        )
        for j in range(nb):
            # The dot product of this row's finished prefix against row
            # `k + j` of `L`. Both walk `p` along a row, so both are
            # contiguous and the whole thing vectorizes; only the `j` loop
            # around it carries a dependence.
            var acc = SIMD[dtype, lanes](0)
            var p = 0
            if wide:
                while p + lanes <= j:
                    acc += a.load[lanes, alignment=vector_bytes](
                        Coord(row, k + p)
                    ) * a.load[lanes, alignment=vector_bytes](
                        Coord(k + j, k + p)
                    )
                    p += lanes
            else:
                while p + lanes <= j:
                    acc += a.load[lanes, alignment=element_bytes](
                        Coord(row, k + p)
                    ) * a.load[lanes, alignment=element_bytes](
                        Coord(k + j, k + p)
                    )
                    p += lanes
            var total = a[Coord(row, k + j)] - acc.reduce_add()
            while p < j:
                total = total - a[Coord(row, k + p)] * a[Coord(k + j, k + p)]
                p += 1
            a.store[1](Coord(row, k + j), total / a[Coord(k + j, k + j)])

    # Not `elementwise` on the host: its CPU heuristic reads the element
    # *count*, and one element per row carrying `nb^2 / 2` flops measured
    # 1.99 GFLOP/s against `parallelize`'s 10.59. The device keeps
    # `elementwise`, which wants one thread per row and has no threshold.
    comptime if target == "cpu":
        _parallel(solve_row, height, height * nb * nb)
    else:

        @always_inline
        def solve[
            w: Int, alignment: Int = 1
        ](coord: Coord) {var a, var k, var nb, var solve_row}:
            solve_row(coord_to_index_list(coord)[0])

        if nb <= _STAGE:
            rebind_var[DeviceContext[]](ctx).enqueue_function[
                _trsm_right_staged[dtype, ALayout]
            ](
                a,
                Int32(k),
                Int32(nb),
                Int32(rows),
                grid_dim=ceildiv(height, _PANEL_THREADS),
                block_dim=_PANEL_THREADS,
            )
        else:
            elementwise[simd_width=1, target=target](solve, Coord(height), ctx)


def trsm_left_lower_unit[
    dtype: DType, ALayout: TensorLayout, target: StaticString = "cpu"
](
    a: _View[dtype, ALayout, _],
    k: Int,
    nb: Int,
    cols: Int,
    ctx: DeviceContext,
) raises where dtype.is_floating_point():
    """`Y := L^-1 @ Y` in place, for `Y = a[k:k+nb, k+nb:cols]` and `L` the
    unit-diagonal lower-triangular block at `(k, k)`.

    BLAS `trsm` at `side=Left, uplo=Lower, transa=N, diag=U`: the `U12`
    block-row solve an LU does once its panel is factored. Unit diagonal
    because that is what `getrf_panel` leaves behind -- `L`'s diagonal is
    implicit and the stored diagonal belongs to `U`.

    Independent per *column* of `Y` rather than per row, so the
    `elementwise` runs over `cols - k - nb` and each body walks down one
    column. Does nothing when the block row is empty.
    """
    var width = cols - k - nb
    if width <= 0:
        return

    @always_inline
    def solve_col(index: Int) {var}:
        var col = k + nb + index
        for i in range(nb):
            var total = a[Coord(k + i, col)]
            for p in range(i):
                total = total - a[Coord(k + i, k + p)] * a[Coord(k + p, col)]
            a.store[1](Coord(k + i, col), total)

    # `_parallel` rather than `elementwise` on the host, as
    # `trsm_right_lower_t` above. The inner `p` loop is not vectorized:
    # `a[k + p, col]` walks down a column, so consecutive `p` are a row
    # apart.
    comptime if target == "cpu":
        _parallel(solve_col, width, width * nb * nb)
    else:

        @always_inline
        def solve[
            w: Int, alignment: Int = 1
        ](coord: Coord) {var a, var k, var nb, var solve_col}:
            solve_col(coord_to_index_list(coord)[0])

        elementwise[simd_width=1, target=target](solve, Coord(width), ctx)


def pack_block[
    dtype: DType,
    ALayout: TensorLayout,
    DLayout: TensorLayout,
    trans: Bool = False,
    target: StaticString = "cpu",
](
    a: _View[dtype, ALayout, _],
    dst: _View[dtype, DLayout, _],
    row0: Int,
    col0: Int,
    rows: Int,
    cols: Int,
    ctx: DeviceContext,
) raises:
    """Copy `a[row0:row0+rows, col0:col0+cols]` into the dense `dst`.

    The reason this exists is `matmul`'s stride blindness: MAX accepts a
    strided sub-view and then reads it as if it were contiguous, so an
    operand has to be made dense before it can be multiplied. The
    destination is a separately allocated block, so this is a device-to-
    device copy on the accelerator -- no host round trip -- and one
    `elementwise` launch on either target.

    Only the operands need it. The *result* of the product goes back into
    the strided matrix through `matmul`'s epilogue, which owns its own
    store, so nothing is ever unpacked.

    `trans=True` packs the transpose, `dst[i, j] = a[col0+j, row0+i]`,
    which is how a solve against `A^T` gets a dense operand without
    transposing `A` first. `rows` and `cols` describe `dst` either way.
    """

    comptime element = align_of[Scalar[dtype]]()
    var src_base = Int(a.unsafe_ptr())
    var dst_base = Int(dst.unsafe_ptr())
    var src_stride = Int(a.layout.stride[0]().value())
    var dst_stride = Int(dst.layout.stride[0]().value())

    @always_inline
    def copy[
        w: Int, alignment: Int = 1
    ](coord: Coord) {
        var a,
        var dst,
        var row0,
        var col0,
        var src_base,
        var dst_base,
        var src_stride,
        var dst_stride,
    }:
        var at = coord_to_index_list(coord)
        var i = at[0]
        var j = at[1]
        comptime if trans:
            dst.store[1](coord, a[Coord(col0 + j, row0 + i)])
        else:
            # Not the `alignment` elementwise passes: that is a count of
            # lanes, and says nothing about `a`'s corner or either row
            # stride. NVIDIA faults on a wide access that claims more than
            # the addresses give, so check them; Metal and the host tolerate
            # it.
            comptime vector = align_of[SIMD[dtype, w]]()
            var at_src = Coord(row0 + i, col0 + j)
            if _vector_aligned[dtype, w](
                src_base, src_stride, at_src
            ) and _vector_aligned[dtype, w](dst_base, dst_stride, coord):
                dst.store[w, alignment=vector](
                    coord, a.load[w, alignment=vector](at_src)
                )
            else:
                dst.store[w, alignment=element](
                    coord, a.load[w, alignment=element](at_src)
                )

    # The untransposed copy walks `j` contiguously in both source and
    # destination, so it takes the native width; the body was already
    # written for it and only the launch was scalar. The transposed one
    # cannot: consecutive `j` there reads down a column of `a`, a strided
    # gather, so it stays one element at a time.
    comptime if trans:
        elementwise[simd_width=1, target=target](copy, Coord(rows, cols), ctx)
    else:
        elementwise[simd_width=simd_width_of[dtype](), target=target](
            copy, Coord(rows, cols), ctx
        )


def pack_vector[
    dtype: DType,
    ALayout: TensorLayout,
    DLayout: TensorLayout,
    target: StaticString = "cpu",
](
    a: _View[dtype, ALayout, _],
    dst: _View[dtype, DLayout, _],
    offset: Int,
    count: Int,
    ctx: DeviceContext,
) raises:
    """`pack_block` for a rank-1 view: `dst[i] = a[offset + i]`.

    A separate name rather than a rank parameter because the body indexes
    with a `Coord` of the tensor's own rank, and a rank-1 view cannot be
    given a two-coordinate index. Used to bring a right-hand side onto the
    device beside a factorization, and to copy one there so a solve does
    not overwrite its caller's vector.
    """

    @always_inline
    def copy[
        w: Int, alignment: Int = 1
    ](coord: Coord) {var a, var dst, var offset}:
        var i = coord_to_index_list(coord)[0]
        dst.store[1](Coord(i), a[Coord(offset + i)])

    elementwise[simd_width=1, target=target](copy, Coord(count), ctx)


@always_inline
def _small_solve[
    dtype: DType
](m: SIMD[dtype, 16], b: SIMD[dtype, 4], d: Int) -> SIMD[
    dtype, 4
] where dtype.is_floating_point():
    """Solve the `d x d` system (`d <= 4`) held row-major with stride 4 in
    `m`, by Gaussian elimination with partial pivoting, in registers. A
    zero pivot is floored as `getrf_panel` floors one, so a singular
    Sylvester operator gives large finite entries rather than a fault."""
    var a = m
    var x = b
    for col in range(d):
        var best = col
        var best_mag = abs(a[col * 4 + col])
        for r in range(col + 1, d):
            var mag = abs(a[r * 4 + col])
            if mag > best_mag:
                best_mag = mag
                best = r
        if best != col:
            for c in range(4):
                var held = a[col * 4 + c]
                a[col * 4 + c] = a[best * 4 + c]
                a[best * 4 + c] = held
            var hb = x[col]
            x[col] = x[best]
            x[best] = hb
        var pivot = a[col * 4 + col]
        if pivot == 0:
            pivot = Scalar[dtype](1e-30)
            a[col * 4 + col] = pivot
        for r in range(col + 1, d):
            var f = a[r * 4 + col] / pivot
            for c in range(col, d):
                a[r * 4 + c] = a[r * 4 + c] - f * a[col * 4 + c]
            x[r] = x[r] - f * x[col]
    var r = d - 1
    while r >= 0:
        var acc = x[r]
        for c in range(r + 1, d):
            acc -= a[r * 4 + c] * x[c]
        x[r] = acc / a[r * 4 + r]
        r -= 1
    return x


def trsyl_column[
    dtype: DType,
    RLayout: TensorLayout,
    SLayout: TensorLayout,
    YLayout: TensorLayout,
    gpu: Bool = False,
](
    r: _KernelView[dtype, RLayout],
    s: _KernelView[dtype, SLayout],
    y: _KernelView[dtype, YLayout],
    k: Int32,
    n: Int32,
    m: Int32,
) where dtype.is_floating_point():
    """Column block `k` of the quasi-triangular Sylvester equation
    `R Y + Y S = F`, in place. LAPACK's `trsyl`, one column block at a
    time.

    `R` (`n x n`) and `S` (`m x m`) are real Schur forms: upper triangular
    but for `2 x 2` diagonal blocks. `y` holds `F` on entry; columns
    before `k` are already solved and read as `Y`. The launch reads its
    own role off `S`'s subdiagonal: the second column of a `2 x 2` block
    of `S` returns at once, since the first solved it, so the host drives
    `k = 0 .. m-1` without reading `S`.

    Two phases. The right-hand side is `F[:, k:k+w] - Y[:, :k] S[:k,
    k:k+w]`, parallel over rows. Then `R`'s blocks are walked from the
    bottom: each is a strided dot product over the rows already solved,
    reduced four lanes at a time through `_block_sum`'s threadgroup tree,
    and thread 0 then solves the block's `h w`-unknown system
    (`(I (x) R_ii + S_kk^T (x) I) vec(Y) = vec(B)`, at most `4 x 4`) with
    `_small_solve`. `O(n^2)` per column on one block; `O(n^2 m)` over the
    whole solve.

    Launch on the accelerator with `grid_dim=1`, `block_dim=_PANEL_THREADS`; the
    host path runs it single-threaded.
    """
    var t = _lane[gpu]()
    var nt = _lanes[gpu]()
    var k0 = Int(k)
    var rows = Int(n)
    var cols = Int(m)
    var zero = Scalar[dtype](0)

    if k0 > 0 and s[Coord(k0, k0 - 1)] != zero:
        return
    var w = 2 if (k0 + 1 < cols and s[Coord(k0 + 1, k0)] != zero) else 1

    var i = t
    while i < rows:
        for c in range(w):
            var acc = y[Coord(i, k0 + c)]
            for j in range(k0):
                acc -= y[Coord(i, j)] * s[Coord(j, k0 + c)]
            y.store[1](Coord(i, k0 + c), acc)
        i += nt
    _sync[gpu]()

    var row = rows - 1
    while row >= 0:
        var h = 2 if (row > 0 and r[Coord(row, row - 1)] != zero) else 1
        var top = row - h + 1

        var p = SIMD[dtype, 4](0)
        var j = row + 1 + t
        while j < rows:
            for a in range(h):
                for c in range(w):
                    p[a * 2 + c] += r[Coord(top + a, j)] * y[Coord(j, k0 + c)]
            j += nt
        var total = _block_sum[dtype, gpu, 4](p, t, nt)

        if t == 0:
            # Unknowns in column-major order over the `h x w` block:
            # index `c * h + a` is `Y[top + a, k0 + c]`.
            var d = h * w
            var mat = SIMD[dtype, 16](0)
            var rhs = SIMD[dtype, 4](0)
            for c in range(w):
                for a in range(h):
                    var e = c * h + a
                    rhs[e] = y[Coord(top + a, k0 + c)] - total[a * 2 + c]
                    for c2 in range(w):
                        for a2 in range(h):
                            var f = c2 * h + a2
                            var coef = zero
                            if c2 == c:
                                coef += r[Coord(top + a, top + a2)]
                            if a2 == a:
                                coef += s[Coord(k0 + c2, k0 + c)]
                            mat[e * 4 + f] = coef
            var sol = _small_solve(mat, rhs, d)
            for c in range(w):
                for a in range(h):
                    y.store[1](Coord(top + a, k0 + c), sol[c * h + a])
        _sync[gpu]()
        row = top - 1


comptime _BUNCH_KAUFMAN_ALPHA = 0.6403882032022076
"""`(1 + sqrt(17)) / 8`, the Bunch-Kaufman threshold that bounds element
growth by `2.57^(n-1)`; LAPACK's `sytf2` uses the same."""


def sytf2_lower[
    dtype: DType,
    ALayout: TensorLayout,
    PLayout: TensorLayout,
    CLayout: TensorLayout,
    gpu: Bool = False,
](
    a: _KernelView[dtype, ALayout],
    ipiv: _KernelView[DType.int32, PLayout],
    control: _KernelView[DType.int32, CLayout],
    n: Int32,
) where dtype.is_floating_point():
    """Bunch-Kaufman `L D L^T` of the symmetric `a`, lower triangle, in
    place: LAPACK's `sytf2` with `uplo = 'L'`, the whole factorization in
    one launch.

    At each step thread 0 makes the pivot choice -- the column's largest
    off-diagonal entry, and when that is not dominated the row's, against
    the threshold `_BUNCH_KAUFMAN_ALPHA` -- an `O(n)` serial scan, and
    parks `(kp, kstep)` in `control`. Every thread then takes part in the
    interchange and in the rank-1 (`1 x 1` pivot) or rank-2 (`2 x 2`)
    update of the trailing lower triangle, one column per thread. `ipiv`
    gets LAPACK's convention, 1-based: `ipiv[k] = kp` for a `1 x 1` block
    interchanged with row `kp`, `ipiv[k] = ipiv[k+1] = -kp` for a `2 x 2`.
    Ties in the scans go to the first index, as `idamax` breaks them.

    `O(n^3 / 3)` of parallel update and `O(n^2)` of serial scan on one
    block, the single-SM ceiling `getrf_panel` states. Launch on the
    accelerator with `grid_dim=1`, `block_dim=_PANEL_THREADS`; the host
    path runs it single-threaded.
    """
    var t = _lane[gpu]()
    var nt = _lanes[gpu]()
    var size = Int(n)
    var alpha = Scalar[dtype](_BUNCH_KAUFMAN_ALPHA)
    var k = 0
    while k < size:
        if t == 0:
            var kstep = 1
            var kp = k
            var absakk = abs(a[Coord(k, k)])
            var imax = k
            var colmax = Scalar[dtype](0)
            for i in range(k + 1, size):
                var v = abs(a[Coord(i, k)])
                if v > colmax:
                    colmax = v
                    imax = i
            if absakk == 0 and colmax == 0:
                kp = k
            elif absakk >= alpha * colmax:
                kp = k
            else:
                var rowmax = Scalar[dtype](0)
                for j in range(k, imax):
                    var v = abs(a[Coord(imax, j)])
                    if v > rowmax:
                        rowmax = v
                for i in range(imax + 1, size):
                    var v = abs(a[Coord(i, imax)])
                    if v > rowmax:
                        rowmax = v
                if absakk >= alpha * colmax * (colmax / rowmax):
                    kp = k
                elif abs(a[Coord(imax, imax)]) >= alpha * rowmax:
                    kp = imax
                else:
                    kp = imax
                    kstep = 2
            control.store[1](Coord(0), Int32(kp))
            control.store[1](Coord(1), Int32(kstep))
            if kstep == 1:
                ipiv.store[1](Coord(k), Int32(kp + 1))
            else:
                ipiv.store[1](Coord(k), Int32(-(kp + 1)))
                ipiv.store[1](Coord(k + 1), Int32(-(kp + 1)))
        _sync[gpu]()

        var kp = Int(control[Coord(0)])
        var kstep = Int(control[Coord(1)])
        var kk = k + kstep - 1
        if kp != kk:
            # Rows and columns `kk` and `kp` of the trailing lower triangle.
            var i = kp + 1 + t
            while i < size:
                var held = a[Coord(i, kk)]
                a.store[1](Coord(i, kk), a[Coord(i, kp)])
                a.store[1](Coord(i, kp), held)
                i += nt
            var j = kk + 1 + t
            while j < kp:
                var held = a[Coord(j, kk)]
                a.store[1](Coord(j, kk), a[Coord(kp, j)])
                a.store[1](Coord(kp, j), held)
                j += nt
            if t == 0:
                var held = a[Coord(kk, kk)]
                a.store[1](Coord(kk, kk), a[Coord(kp, kp)])
                a.store[1](Coord(kp, kp), held)
                if kstep == 2:
                    var h2 = a[Coord(k + 1, k)]
                    a.store[1](Coord(k + 1, k), a[Coord(kp, k)])
                    a.store[1](Coord(kp, k), h2)
        _sync[gpu]()

        if kstep == 1:
            if k < size - 1:
                var d11 = Scalar[dtype](1) / a[Coord(k, k)]
                # The rank-1 update of the lower triangle, one column per
                # thread; the column itself is scaled after every thread
                # has read it.
                var j = k + 1 + t
                while j < size:
                    var xj = a[Coord(j, k)]
                    for i in range(j, size):
                        a.store[1](
                            Coord(i, j),
                            a[Coord(i, j)] - d11 * a[Coord(i, k)] * xj,
                        )
                    j += nt
                _sync[gpu]()
                var i = k + 1 + t
                while i < size:
                    a.store[1](Coord(i, k), a[Coord(i, k)] * d11)
                    i += nt
        else:
            if k < size - 2:
                var d21 = a[Coord(k + 1, k)]
                var d11 = a[Coord(k + 1, k + 1)] / d21
                var d22 = a[Coord(k, k)] / d21
                var tt = Scalar[dtype](1) / (d11 * d22 - Scalar[dtype](1))
                d21 = tt / d21
                # Column `j` of the update reads rows `j..n` of the two
                # pivot columns and writes rows `j..n` of column `j`, so
                # the columns are independent; the pivot columns take
                # their multipliers only after every thread is done.
                var j = k + 2 + t
                while j < size:
                    var wk = d21 * (d11 * a[Coord(j, k)] - a[Coord(j, k + 1)])
                    var wkp1 = d21 * (d22 * a[Coord(j, k + 1)] - a[Coord(j, k)])
                    for i in range(j, size):
                        a.store[1](
                            Coord(i, j),
                            a[Coord(i, j)]
                            - a[Coord(i, k)] * wk
                            - a[Coord(i, k + 1)] * wkp1,
                        )
                    j += nt
                _sync[gpu]()
                j = k + 2 + t
                while j < size:
                    var wk = d21 * (d11 * a[Coord(j, k)] - a[Coord(j, k + 1)])
                    var wkp1 = d21 * (d22 * a[Coord(j, k + 1)] - a[Coord(j, k)])
                    a.store[1](Coord(j, k), wk)
                    a.store[1](Coord(j, k + 1), wkp1)
                    j += nt
        _sync[gpu]()
        k += kstep


def ldl_unpack_lower[
    dtype: DType,
    ALayout: TensorLayout,
    PLayout: TensorLayout,
    LLayout: TensorLayout,
    DLayout: TensorLayout,
    OLayout: TensorLayout,
    SLayout: TensorLayout,
    gpu: Bool = False,
](
    ldu: _KernelView[dtype, ALayout],
    ipiv: _KernelView[DType.int32, PLayout],
    lu: _KernelView[dtype, LLayout],
    d: _KernelView[dtype, DLayout],
    perm_out: _KernelView[DType.int64, OLayout],
    scratch: _KernelView[DType.int32, SLayout],
    n: Int32,
) where dtype.is_floating_point():
    """`sytf2_lower`'s packed factor and pivots as SciPy's `ldl` returns
    them: `(lu, d, perm)` with `a = lu d lu^T` and `lu[perm]` lower
    triangular. SciPy's own post-processing transcribed --
    `_ldl_sanitize_ipiv`, `_ldl_get_d_and_l`, `_ldl_construct_tri_factor`
    -- in one launch.

    The pivot bookkeeping and the `2 x 2` blocks of `d` are `O(n)` serial
    on thread 0; the split into `lu` and `d` is parallel over entries; the
    row interchanges that make `lu` a permuted triangle are sequential
    over pivots and parallel over columns. `scratch` needs `3 n` entries.
    Launch with `grid_dim=1`, `block_dim=_PANEL_THREADS`; the host path
    runs it single-threaded.
    """
    var t = _lane[gpu]()
    var nt = _lanes[gpu]()
    var size = Int(n)
    var zero = Scalar[dtype](0)
    var one = Scalar[dtype](1)
    # scratch[0, n) is SciPy's `swap_`, [n, 2n) its `pivots`, [2n, 3n)
    # its `perm` before the final argsort.
    if t == 0:
        for i in range(size):
            scratch.store[1](Coord(i), Int32(i))
            scratch.store[1](Coord(size + i), Int32(0))
            scratch.store[1](Coord(2 * size + i), Int32(i))
        var ind = 0
        while ind < size:
            var cur = Int(ipiv[Coord(ind)])
            if cur > 0:
                if cur != ind + 1:
                    scratch.store[1](Coord(ind), scratch[Coord(cur - 1)])
                scratch.store[1](Coord(size + ind), Int32(1))
                ind += 1
            else:
                if -cur != ind + 2:
                    scratch.store[1](Coord(ind + 1), scratch[Coord(-cur - 1)])
                scratch.store[1](Coord(size + ind), Int32(2))
                ind += 2
    _sync[gpu]()

    var e = t
    while e < size * size:
        var i = e // size
        var j = e % size
        d.store[1](Coord(i, j), ldu[Coord(i, i)] if i == j else zero)
        var below = ldu[Coord(i, j)] if i > j else zero
        lu.store[1](Coord(i, j), one if i == j else below)
        e += nt
    _sync[gpu]()

    if t == 0:
        var blk = 0
        while blk < size:
            if Int(scratch[Coord(size + blk)]) == 2:
                var v = ldu[Coord(blk + 1, blk)]
                d.store[1](Coord(blk + 1, blk), v)
                d.store[1](Coord(blk, blk + 1), v)
                lu.store[1](Coord(blk + 1, blk), zero)
                blk += 2
            else:
                blk += 1
    _sync[gpu]()

    var ind = size - 1
    while ind >= 0:
        var s_ind = Int(scratch[Coord(ind)])
        if s_ind != ind:
            var col_s = ind
            if Int(scratch[Coord(size + ind)]) == 0:
                col_s -= 1
            var c = col_s + t
            while c < size:
                var held = lu[Coord(s_ind, c)]
                lu.store[1](Coord(s_ind, c), lu[Coord(ind, c)])
                lu.store[1](Coord(ind, c), held)
                c += nt
            if t == 0:
                var ps = scratch[Coord(2 * size + s_ind)]
                scratch.store[1](
                    Coord(2 * size + s_ind), scratch[Coord(2 * size + ind)]
                )
                scratch.store[1](Coord(2 * size + ind), ps)
        _sync[gpu]()
        ind -= 1

    var i = t
    while i < size:
        perm_out.store[1](Coord(Int(scratch[Coord(2 * size + i)])), Int64(i))
        i += nt
