"""Householder QR and the least-squares solve built from it.
`scipy.linalg`'s `qr` and `lstsq`.

**The `Tensor` tier**, and **tier 2**: `qr_factor` is blocked, so its
panel is a `panel.mojo` kernel and its trailing update is three products
through `linalg.matmul`. `numax.linalg.qr` is the tier-1 tier, where
a QR differentiates and `qr` returns `(R, Q)` outright.

**MAX's counterpart is denied**, and it is MAX's only factorization.
`linalg.qr_factorization` is a LAPACK-style in-place Householder
factorization over the older `LayoutTensor`, and numax's interop is
`TileTensor` only, so that the library has exactly one owning tensor type
and one view type. Three other things would argue against it regardless:
it is monomorphic in `dtype`, it is a CPU-only scalar-loop reference
rather than a tuned kernel, and its `apply_q`/`form_q` companions are
`LayoutTensor` too.

The least-squares solve lives here rather than in `basic` (where SciPy
puts `lstsq`) because it *is* this algorithm: `QR.solve` applies the
reflectors to `b` and back-substitutes, never forming `Q`, which is both
cheaper and better conditioned than the normal equations
`A^T A x = A^T b`. Keeping them together means the Householder code is in
one file.
"""

from numax.core._repr import write_struct
from layout import Coord, TileTensor, coord_to_index_list
from layout.layout import TensorLayout, row_major
from numax.core._drive import _max_matmul
from std.sys.info import align_of
from std.utils import IndexList

from numax.core._drive import elementwise
from max.gpu.host import DeviceContext

from ..core.tensorlike import TensorLike, TensorView, dim, is_row_major
from ..core.tensor import (
    _canonical,
    Dynamic,
    Static,
    _dyn_shape,
    _same_order,
    transpose,
    zeros,
    zeros_dyn,
    _axis_gather,
)

from .basic import pinv
from .blas import _target, matvec
from .common import _mut_view, _mut_view_as, _Dense, _vector_aligned
from .panel import (
    _PANEL_THREADS,
    _View,
    geqr2_panel,
    larft_panel,
    pack_block,
    pack_reflectors,
)
from .triangular import _solve_triangular_vector, _trsv, solve_triangular
from std.collections import Array
from ..core.numeric import FloatLike
from ._array.qr import lstsq as _array_lstsq
from ._array.qr import qr as _array_qr


comptime _MIN_GEMM_COLS = 2
"""The narrowest right-hand side a block reflector's products are allowed
to have, and the reason a one-column update is padded to two.

Working around a MAX defect:
`linalg.matmul` at `float64` with a single output column takes its GEMV
path, which reads past the end of the vector when the inner dimension is
not a multiple of four and segfaults. A blocked QR hits it constantly --
the last panel of a matrix whose width is one past a block boundary
updates exactly one column, and `apply_q_transpose` of a single vector is
one column by definition.

Two columns instead of one keeps every product off that path, at the cost
of one column of zeros through three GEMMs. Drop this to 1 when the
upstream fix lands; nothing else changes.
"""


struct _ReflectorWork[dtype: DType](Movable):
    """The dense scratch a block reflector needs, allocated once for a
    whole factorization rather than per panel step.

    Every block here is forced by one MAX constraint or another.
    `linalg.matmul` ignores its arguments' row stride, so an operand that
    is a sub-block of a larger matrix has to be copied dense before it can
    be multiplied -- that is `staged`, and it is also why `V` is
    materialized into `v`/`v_t` rather than read where `geqr2_panel` left
    it (both orientations from one launch; `T` or `T^T` is built directly
    by `larft_panel`, so there is no transposed copy of it here). `matmul`
    will not read and write one buffer, so `w` and `y` are separate. And it
    stores to `c` whether an epilogue is supplied or not, so `product`
    exists to be thrown away.

    Sized for the widest step of a whole factorization, so later steps use
    a prefix.
    """

    var v: Dynamic[Self.dtype, 2]
    var v_t: Dynamic[Self.dtype, 2]
    var t_block: Dynamic[Self.dtype, 2]
    var w: Dynamic[Self.dtype, 2]
    var y: Dynamic[Self.dtype, 2]
    var product: Dynamic[Self.dtype, 2]
    var staged: Dynamic[Self.dtype, 2]

    def __init__(
        out self, rows: Int, cols: Int, block: Int, ctx: DeviceContext
    ) raises:
        var wide = max(cols, _MIN_GEMM_COLS)
        self.v = zeros_dyn[Self.dtype, 2](rows, block, ctx=ctx)
        self.v_t = zeros_dyn[Self.dtype, 2](block, rows, ctx=ctx)
        self.t_block = zeros_dyn[Self.dtype, 2](block, block, ctx=ctx)
        self.w = zeros_dyn[Self.dtype, 2](block, wide, ctx=ctx)
        self.y = zeros_dyn[Self.dtype, 2](block, wide, ctx=ctx)
        self.product = zeros_dyn[Self.dtype, 2](rows, wide, ctx=ctx)
        self.staged = zeros_dyn[Self.dtype, 2](rows, wide, ctx=ctx)


def _apply_block_reflector[
    dtype: DType,
    ALayout: TensorLayout,
    TauLayout: TensorLayout,
    CLayout: TensorLayout,
    transposed: Bool,
    gpu: Bool = False,
](
    a: _View[dtype, ALayout],
    taus: _View[dtype, TauLayout],
    c: _View[dtype, CLayout],
    k: Int,
    nb: Int,
    m: Int,
    rows: Int,
    width: Int,
    row0: Int,
    col0: Int,
    mut work: _ReflectorWork[dtype],
    ctx: DeviceContext,
    full_rows: Bool = False,
) raises where (
    dtype.is_floating_point() and _View[dtype, CLayout].flat_rank == 2
):
    """`C := (I - V T V^T) C` for the panel at `k`, or with `T^T` at
    `transposed=True`, where `C` is the `rows x width` block of `c` at
    `(row0, col0)`. LAPACK's `larfb`, side left. `full_rows` says the block
    spans `c`'s whole width from column `0`, which makes it contiguous in
    memory and lets it be read in place rather than staged.

    Three matrix products and nothing else: `W = V^T C`, `Y = T W`,
    `C -= V Y`. Every one is `linalg.matmul`, and that is what makes a
    blocked QR's `O(n^3)` -- the factorization's trailing update and the
    formation of `Q` alike -- MAX's GEMM rather than numax's loop. The
    `nb` rank-one updates this replaces are the difference between a QR
    that reaches GEMM throughput and one that does not.

    Launches per step, after the fusions `docs/performance.md` filed as
    the QR backlog: `larft_panel` builds `T` or `T^T` directly (no
    transposing pack), one `pack_reflectors` writes `V` and `V^T` together
    (not two), `C` is staged only when it is a strided sub-block (a block
    spanning full rows is read in place), and the last product subtracts
    into `c` through `matmul`'s epilogue. Six launches on the solve path
    and seven in the factorization, from nine.

    `C` is staged dense on the way in because `matmul` reads a strided
    operand as if it were contiguous, and comes back through `matmul`'s
    epilogue on the way out because the epilogue does its own addressing
    and so can scatter into a strided block. That asymmetry is why the
    block being updated is named by view and offsets rather than passed as
    a dense operand.

    `transposed` picks which side of the identity the block reflector sits
    on. The factorization applies `Q_block^T` to the trailing columns; the
    walk that forms `Q` applies `Q_block`, panels in reverse.

    `T` is rebuilt per call rather than cached. It costs `nb^3 / 3`
    against the `O(rows * nb * width)` of the products it enables, and
    caching it would mean carrying an `n x nb` band on the factorization
    for a term no measurement shows.
    """
    if rows <= 0 or width <= 0 or nb <= 0:
        return

    # See `_MIN_GEMM_COLS`: a one-column update would segfault inside MAX.
    var padded = max(width, _MIN_GEMM_COLS)

    # Built at the shape this step needs, not the widest: a buffer sized
    # for the widest step carries that stride, so a wide write and a narrow
    # read disagree about where row `i` starts -- silent, and wrong only on
    # the ragged last panel.
    var t_block: _Dense[dtype] = TileTensor(
        work.t_block.tile().ptr_at_offset(Coord(0, 0)),
        row_major(Coord(nb, nb)),
    )
    comptime if gpu:
        rebind_var[DeviceContext[]](ctx).enqueue_function[
            larft_panel[
                dtype,
                ALayout=ALayout,
                TauLayout=TauLayout,
                TLayout=type_of(t_block).LayoutType,
                gpu=True,
                transposed=transposed,
            ]
        ](
            a,
            taus,
            t_block,
            Int32(k),
            Int32(nb),
            Int32(m),
            grid_dim=1,
            block_dim=_PANEL_THREADS,
        )
    else:
        larft_panel[transposed=transposed](
            a, taus, t_block, Int32(k), Int32(nb), Int32(m)
        )

    var v: _Dense[dtype] = TileTensor(
        work.v.tile().ptr_at_offset(Coord(0, 0)), row_major(Coord(rows, nb))
    )
    var v_t: _Dense[dtype] = TileTensor(
        work.v_t.tile().ptr_at_offset(Coord(0, 0)), row_major(Coord(nb, rows))
    )
    pack_reflectors[target=_target[gpu]()](a, v, v_t, k, nb, rows, ctx)

    var staged: _Dense[dtype] = TileTensor(
        work.staged.tile().ptr_at_offset(Coord(0, 0)),
        row_major(Coord(rows, padded)),
    )

    @always_inline
    def stage[
        w: Int, alignment: Int = 1
    ](coord: Coord) {var c, var staged, var row0, var col0, var width}:
        var at = coord_to_index_list(coord)
        var value = Scalar[dtype](0)
        if at[1] < width:
            value = c[Coord(row0 + at[0], col0 + at[1])]
        staged.store[1](coord, value)

    # With no pad column this is `pack_block`, whose copy walks `j`
    # contiguously and takes the native SIMD width. A block spanning `c`'s
    # full rows is already dense, so it is read in place and not copied.
    if full_rows and padded == width:
        staged = TileTensor(
            c.ptr_at_offset(Coord(row0, 0)), row_major(Coord(rows, width))
        )
    elif padded == width:
        pack_block[target=_target[gpu]()](
            c, staged, row0, col0, rows, width, ctx
        )
    else:
        elementwise[simd_width=1, target=_target[gpu]()](
            stage, Coord(rows, padded), ctx
        )

    # `W = V^T C`.
    var w: _Dense[dtype] = TileTensor(
        work.w.tile().ptr_at_offset(Coord(0, 0)), row_major(Coord(nb, padded))
    )
    _max_matmul[target=_target[gpu]()](w, v_t, staged, ctx)

    # `Y = T W`, or `T^T W`: `larft_panel` built whichever was asked for,
    # since `matmul` transposes `b` and never `a`.
    var y: _Dense[dtype] = TileTensor(
        work.y.tile().ptr_at_offset(Coord(0, 0)), row_major(Coord(nb, padded))
    )
    _max_matmul[target=_target[gpu]()](y, t_block, w, ctx)

    var product: _Dense[dtype] = TileTensor(
        work.product.tile().ptr_at_offset(Coord(0, 0)),
        row_major(Coord(rows, padded)),
    )

    if padded == width:
        # `C -= V Y`, scattered into `c` by the epilogue: one kernel, and
        # `product`'s store is the wasted half of it.
        @always_inline
        def subtract[
            _dtype: DType,
            lanes: SIMDLength,
            *,
            alignment: Int = align_of[SIMD[_dtype, lanes]](),
        ](idx: Coord, value: SIMD[_dtype, lanes]) {
            var c, var row0, var col0
        } -> None:
            var at = Coord(row0 + Int(idx[0]), col0 + Int(idx[1]))
            if _vector_aligned[_dtype, lanes](
                Int(c.unsafe_ptr()), Int(c.layout.stride[0]().value()), at
            ):
                c.store[lanes](
                    at, c.load[lanes](at) - rebind[SIMD[dtype, lanes]](value)
                )
            else:
                c.store[lanes, alignment=align_of[Scalar[_dtype]]()](
                    at,
                    c.load[lanes, alignment=align_of[Scalar[_dtype]]()](at)
                    - rebind[SIMD[dtype, lanes]](value),
                )

        _max_matmul[target=_target[gpu]()](product, v, y, subtract, ctx)
    else:
        # The padded case cannot fuse: an epilogue store is as wide as the
        # SIMD lane it is given, so a two-column product would write the
        # pad column into whatever sits beside `C`. Subtract the real
        # columns afterwards instead -- one extra kernel, still no host
        # round trip.
        _max_matmul[target=_target[gpu]()](product, v, y, ctx)

        @always_inline
        def apply[
            w: Int, alignment: Int = 1
        ](coord: Coord) {var c, var product, var row0, var col0}:
            var at = coord_to_index_list(coord)
            var target = Coord(row0 + at[0], col0 + at[1])
            c.store[1](target, c[target] - product[coord])

        elementwise[simd_width=1, target=_target[gpu]()](
            apply, Coord(rows, width), ctx
        )


struct QR[dtype: DType, m: Int, n: Int, gpu: Bool = False](
    Movable, Writable where dtype.is_floating_point() and m >= n
):
    """A blocked Householder QR of an `m x n` matrix, held on its device.

    **Tier 2.** What `qr_factor` returns, and the reason it returns
    something rather than a pair of matrices: `Q` costs about as much to
    write down as the factorization did, and the three things a caller
    usually wants from a QR -- `R`, `Q^T b`, a least-squares solution --
    need only the reflectors. LAPACK splits `geqrf` from `orgqr` for the
    same reason, and `numpy.linalg.qr` is the outlier in always forming
    `Q`.

    `factored` holds `R` in its upper triangle and the reflectors' `V`
    below it, unit diagonal implicit, as `geqr2_panel` left it. `taus`
    holds one scale per column. Both stay in device memory, and `gpu` is
    part of the type, so a factorization built on the accelerator cannot
    be read by host code.
    """

    var factored: Static[Self.dtype, Self.m, Self.n]
    var taus: Static[Self.dtype, Self.n]
    var block: Int

    def __init__(
        out self,
        var factored: Static[Self.dtype, Self.m, Self.n],
        var taus: Static[Self.dtype, Self.n],
        block: Int,
    ):
        """Wraps a finished factorization; `qr_factor` is what builds one.

        Args:
            factored: `R` above the diagonal and the reflectors below it.
            taus: The `n` reflector scales.
            block: The panel width the factorization ran at.
        """
        self.factored = factored^
        self.taus = taus^
        self.block = block

    def unpack(
        mut self,
    ) raises -> Tuple[
        Static[Self.dtype, Self.m, Self.n],
        Static[Self.dtype, Self.n, Self.n],
    ] where Self.dtype.is_floating_point():
        """Materialize `(Q, R)` as a move-only tuple (`var q, r = f.unpack()`).
        """
        var q_mat = self.q()
        var r_mat = self.r()
        return (q_mat^, r_mat^)

    def r(
        mut self,
    ) raises -> Static[
        Self.dtype, Self.n, Self.n
    ] where Self.dtype.is_floating_point():
        """`R`: the leading `n x n` upper triangle, zeros below it.

        A copy rather than a view, because the storage it comes from also
        holds the reflectors and handing out a view would let a caller
        destroy them.

        Returns:
            The `n x n` upper-triangular `R`, on the factorization's device.

        Raises:
            If the allocation or the `elementwise` launch fails.
        """
        var ctx = self.factored.context()
        var out = zeros[Self.dtype, Self.n, Self.n](ctx)
        var fv = self.factored.tile()
        var ov = out.tile()

        @always_inline
        def upper[w: Int, alignment: Int = 1](coord: Coord) {var fv, var ov}:
            var at = coord_to_index_list(coord)
            if at[0] <= at[1]:
                ov.store[1](coord, fv[Coord(at[0], at[1])])

        elementwise[simd_width=1, target=_target[Self.gpu]()](
            upper, Coord(Self.n, Self.n), ctx
        )
        ctx.synchronize()
        return out^

    def q(
        mut self,
    ) raises -> Static[
        Self.dtype, Self.m, Self.n
    ] where Self.dtype.is_floating_point():
        """The thin `Q`: `m x n` with orthonormal columns, formed
        explicitly. LAPACK's `orgqr`.

        The reflectors are applied to the first `n` columns of the
        identity, last panel first, through the same block reflector the
        factorization's trailing update uses -- so this is three matrix
        products per panel rather than `n` rank-one updates.

        Columns to the left of the panel being applied are skipped, which
        is not just an optimization: `V^T e_j` is zero for `j < k`, so
        they would not change anyway.

        Costs roughly what the factorization did. `apply_q_transpose` is
        the answer when `Q` is wanted only for its action, and `solve`
        never forms it at all.

        Returns:
            The thin `m x n` `Q` with orthonormal columns, on the
            factorization's device.

        Raises:
            If an allocation or a kernel launch fails.
        """
        var ctx = self.factored.context()
        var out = zeros[Self.dtype, Self.m, Self.n](ctx)
        var ov = out.tile()

        @always_inline
        def identity[w: Int, alignment: Int = 1](coord: Coord) {var ov}:
            var at = coord_to_index_list(coord)
            if at[0] == at[1]:
                ov.store[1](coord, Scalar[Self.dtype](1))

        elementwise[simd_width=1, target=_target[Self.gpu]()](
            identity, Coord(Self.m, Self.n), ctx
        )

        var work = _ReflectorWork[Self.dtype](Self.m, Self.n, self.block, ctx)
        var steps = (Self.n + self.block - 1) // self.block
        for step in range(steps):
            var k = (steps - 1 - step) * self.block
            var nb = min(self.block, Self.n - k)
            _apply_block_reflector[transposed=False, gpu=Self.gpu](
                self.factored.tile(),
                self.taus.tile(),
                ov,
                k,
                nb,
                Self.m,
                Self.m - k,
                Self.n - k,
                k,
                k,
                work,
                ctx,
            )

        ctx.synchronize()
        return out^

    def apply_q_transpose[
        T: TensorLike,
    ](mut self, b: T) raises -> Static[Self.dtype, Self.m, dim[T, 1]] where (
        Self.dtype.is_floating_point()
        and T.dtype == Self.dtype
        and T.LayoutType.rank == 2
        and T.LayoutType.all_dims_known
        and dim[T, 0] == Self.m
    ):
        """`Q^T @ B`, without forming `Q`.

        The reflectors in factorization order, each panel through the
        block reflector. `O(m n rhs)` against the `O(m n^2)` that writing
        `Q` down would cost before the product even started, which is why
        a least-squares solve goes through here.

        The result is `m x rhs`, of which the leading `n` rows are what a
        thin `Q^T B` means; the rows below them are the part of `B` that
        the discarded columns of the full `Q` see.

        Parameters:
            T: The `TensorLike` type of `b`, an `m x k` matrix with the
                factorization's dtype.

        Args:
            b: The `m x k` matrix to multiply, on the factorization's device.

        Returns:
            The `m x k` product `Q^T @ b` against the full `Q`, on the
            factorization's device; its leading `n` rows are the thin product.

        Raises:
            If an allocation or a kernel launch fails.
        """
        comptime rhs = dim[T, 1]
        var ctx = self.factored.context()
        var out = Static[Self.dtype, Self.m, rhs](ctx)
        var ov = out.tile()
        pack_block[target=_target[Self.gpu]()](
            _mut_view_as[Self.dtype](b), ov, 0, 0, Self.m, rhs, ctx
        )

        var work = _ReflectorWork[Self.dtype](Self.m, rhs, self.block, ctx)
        var steps = (Self.n + self.block - 1) // self.block
        for step in range(steps):
            var k = step * self.block
            var nb = min(self.block, Self.n - k)
            _apply_block_reflector[transposed=True, gpu=Self.gpu](
                self.factored.tile(),
                self.taus.tile(),
                ov,
                k,
                nb,
                Self.m,
                Self.m - k,
                rhs,
                k,
                0,
                work,
                ctx,
                full_rows=True,
            )

        ctx.synchronize()
        return out^

    def solve[
        T: TensorLike,
        block: Int = 16,
    ](mut self, b: T) raises -> Static[Self.dtype, Self.n] where (
        Self.dtype.is_floating_point()
        and T.dtype == Self.dtype
        and T.LayoutType.rank == 1
        and T.LayoutType.all_dims_known
        and dim[T, 0] == Self.m
    ):
        """The least-squares solution of `A @ x ~= b`, reusing this
        factorization. `scipy.linalg.lstsq`'s first return value.

        `Q^T b` and then a back substitution against `R`, so `Q` is never
        formed -- the same algorithm the `Array` overload of `lstsq` runs,
        with the reflectors applied a panel at a time through MAX's GEMM
        instead of one at a time by hand.

        Rank deficiency is not detected, the same limit `lstsq` documents:
        a dependent column leaves a near-zero diagonal in `R`, and the
        substitution's floor keeps the answer finite rather than correct.

        Parameters:
            T: The `TensorLike` type of `b`, a length-`m` vector with the
                factorization's dtype.
            block: Width of the diagonal blocks the back substitution steps by.

        Args:
            b: The right-hand side, length `m`, on the factorization's device.

        Returns:
            The length-`n` `x` minimizing `||A x - b||`, on the factorization's
            device.

        Raises:
            If an allocation or a kernel launch fails; rank deficiency is not
            reported.
        """
        var ctx = self.factored.context()
        var wide = zeros[Self.dtype, Self.m, 1](ctx)
        var wv = wide.tile()
        var bv = _mut_view_as[Self.dtype](b)

        @always_inline
        def widen[w: Int, alignment: Int = 1](coord: Coord) {var bv, var wv}:
            var i = coord_to_index_list(coord)[0]
            wv.store[1](Coord(i, 0), bv[Coord(i)])

        elementwise[simd_width=1, target=_target[Self.gpu]()](
            widen, Coord(Self.m), ctx
        )

        var projected = self.apply_q_transpose(wide)
        var head = zeros[Self.dtype, Self.n](ctx)
        var hv = head.tile()
        var pv = projected.tile()

        @always_inline
        def narrow[w: Int, alignment: Int = 1](coord: Coord) {var hv, var pv}:
            var i = coord_to_index_list(coord)[0]
            hv.store[1](Coord(i), pv[Coord(i, 0)])

        elementwise[simd_width=1, target=_target[Self.gpu]()](
            narrow, Coord(Self.n), ctx
        )
        ctx.synchronize()

        # `tile()` erases the origin, so `projected` is not kept alive by
        # `pv` and destruction is ASAP: without this, its buffer is freed
        # while `narrow` still reads through `pv`, and the allocator's
        # free-list pointer lands in element zero.
        _ = projected^

        var upper = self.r()
        return _solve_triangular_vector[
            upper=True, unit=False, trans=False, gpu=Self.gpu, block=block
        ](upper, head)

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


def qr_factor[
    T: TensorLike,
    gpu: Bool = False,
    block: Int = 32 if gpu else 16,
](a: T) raises -> QR[T.dtype, dim[T, 0], dim[T, 1], gpu] where (
    (T.dtype.is_floating_point() and dim[T, 0] >= dim[T, 1])
    and T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
):
    """**Tier 2.** Blocked Householder QR of an `m x n` matrix with
    `m >= n`, device-resident. LAPACK's `geqrf`.

    Right-looking and blocked, the shape `cholesky` and `lu_factor`
    already have: `geqr2_panel` factors a `block`-wide panel of reflectors
    in place, then the panel's whole block reflector is applied to
    everything to its right at once as `C -= V (T^T (V^T C))`. That is
    three matrix products, so the `O(m n^2)` is MAX's `matmul` and the
    only thing numax runs by hand is the `O(m * block^2)` panel.

    Returns a factorization rather than `(R, Q)`, which is what
    `QR` is for: `.r()` and `.q()` materialize either factor, and
    `.solve` and `.apply_q_transpose` skip forming `Q` altogether. There
    is no `Tensor` overload of `qr` returning both factors as a tuple, and
    that is a Mojo limit rather than a choice -- a `Tuple` of two
    `Tensor`s cannot be destructured, because `Tensor` is `Movable` and
    not `Copyable` while tuple unpacking demands `ImplicitlyCopyable`, so
    a caller would receive a pair it could not take apart. The `Array`
    overload of `qr` returns a tuple because `Array` copies.

    **MAX's own QR is denied, and it is the only factorization MAX has.**
    `linalg.qr_factorization` is `LayoutTensor`-only, and numax's interop
    is `TileTensor`-only so that the library has one owning tensor type
    and one view type. Three other things would argue against it anyway:
    it is monomorphic in `T.dtype`, it is a CPU-only scalar-loop reference
    rather than a tuned kernel, and its `apply_q`/`form_q` companions are
    `LayoutTensor` too.

    **Ceiling.** The panel is one thread block, as in `lu_factor`, and
    here it bites harder: a QR panel is `O(m * block^2)` because every
    reflector touches every row below it, so `block` wants to be small
    while the trailing update wants it large. The upgrade is the same one
    -- a recursive panel -- and nothing above it changes when it lands.

    Rank deficiency is not detected. A dependent column gives a zero
    reflector (`tau = 0`, correctly the identity) and a zero on `R`'s
    diagonal; `cond` on the original matrix is the check for it.

    Parameters:
        T: The `TensorLike` type of `a`, an `m x n` floating-point matrix with
            `m >= n`.
        gpu: Whether the panels and the block-reflector updates run as
            kernels on `a`'s accelerator; carried into the returned `QR`.
        block: Width of each panel of reflectors.

    Args:
        a: The `m x n` matrix to factor.

    Returns:
        The `QR` holding `R`, the reflectors and their scales, on `a`'s
        device.

    Raises:
        If an allocation or a kernel launch fails; rank deficiency is not
        reported.
    """
    comptime m = dim[T, 0]
    comptime n = dim[T, 1]
    var ctx = a.context()
    var factored = Static[T.dtype, m, n](ctx)
    var taus = zeros[T.dtype, n](ctx)
    var scratch = zeros[T.dtype, _PANEL_THREADS + 1](ctx)

    var fv = factored.tile()
    var tv = taus.tile()
    var sv = scratch.tile()

    pack_block[target=_target[gpu]()](_mut_view(a), fv, 0, 0, m, n, ctx)

    var work = _ReflectorWork[T.dtype](m, n, block, ctx)
    var k = 0
    while k < n:
        var nb = min(block, n - k)

        comptime if gpu:
            rebind_var[DeviceContext[]](ctx).enqueue_function[
                geqr2_panel[
                    T.dtype,
                    ALayout=type_of(fv).LayoutType,
                    TauLayout=type_of(tv).LayoutType,
                    SLayout=type_of(sv).LayoutType,
                    gpu=True,
                ]
            ](
                fv,
                tv,
                sv,
                Int32(k),
                Int32(nb),
                Int32(m),
                grid_dim=1,
                block_dim=_PANEL_THREADS,
            )
        else:
            geqr2_panel(fv, tv, sv, Int32(k), Int32(nb), Int32(m))

        _apply_block_reflector[transposed=True, gpu=gpu](
            fv,
            tv,
            fv,
            k,
            nb,
            m,
            m - k,
            n - k - nb,
            k,
            k + nb,
            work,
            ctx,
        )

        k += nb

    ctx.synchronize()

    # `tile()` erases the origin, so `scratch` is not kept alive by `sv`
    # and destruction is ASAP, the same hazard `QR.solve` names.
    _ = scratch^

    return QR[T.dtype, m, n, gpu](factored^, taus^, block)


def lstsq[
    A: TensorLike,
    B: TensorLike,
    gpu: Bool = False,
    block: Int = 16,
    method: StaticString = "qr",
](a: A, b: B) raises -> Static[A.dtype, dim[A, 1]] where (
    (A.dtype.is_floating_point() and dim[A, 0] >= dim[A, 1] and dim[A, 1] >= 1)
    and A.LayoutType.rank == 2
    and A.LayoutType.all_dims_known
    and B.dtype == A.dtype
    and B.LayoutType.rank == 1
    and B.LayoutType.all_dims_known
    and dim[B, 0] == dim[A, 0]
):
    """The least-squares solution of the overdetermined `A x = b`: the `x`
    minimizing `||A x - b||`. `numpy.linalg.lstsq`, first return value, and
    the name `scipy.linalg` puts on this algorithm.

    `A` is `m x n` with `m >= n`, the overdetermined shape a fit has; an
    underdetermined system has a solution space rather than a solution.

    This is `qr_factor` followed by `QR.solve`, and it exists because
    a caller fitting once should not have to know that the route goes
    through a factorization object. Hold the `QR` instead when several
    right-hand sides share one `A` -- the factorization is the expensive
    half and `solve` is the cheap one, so this convenience is exactly the
    wrong shape for a loop.

    | `method` | Route | Reach for it when |
    | --- | --- | --- |
    | `"qr"` (default) | `qr_factor` then `QR.solve` | `A` has full column rank, which is the fit's usual case |
    | `"svd"` | `pinv(A) @ b` | `A` may be rank deficient: the answer is the minimum-norm solution, as `scipy.linalg.lstsq`'s default driver returns |

    At `"qr"` rank deficiency is not detected, the same limit the `Array`
    tier's `lstsq` documents: a dependent column leaves a near-zero
    diagonal in `R`, and the substitution's floor keeps the answer finite
    rather than correct. `"svd"` is the route that is correct there, at the
    price of a singular value decomposition instead of a QR. An
    unrecognized `method` raises rather than failing to compile; see
    `numax.optimize.minimize` for why.

    Parameters:
        A: The `TensorLike` type of `a`, an `m x n` floating-point matrix with
            `m >= n >= 1`.
        B: The `TensorLike` type of `b`, a length-`m` vector with `a`'s dtype.
        gpu: Whether the factorization and solve run as kernels on `a`'s
            accelerator rather than on the host.
        block: Panel width of `qr_factor` and block width of the back
            substitution; unused at `"svd"`.
        method: The route, `"qr"` or `"svd"`.

    Args:
        a: The `m x n` design matrix.
        b: The right-hand side, length `m`.

    Returns:
        The length-`n` `x` minimizing `||a x - b||`; at `"svd"`, the
        minimum-norm one.

    Raises:
        If `method` is neither `"qr"` nor `"svd"`, if the SVD iteration does
        not converge, or if a device operation fails.
    """
    comptime m = dim[A, 0]
    comptime n = dim[A, 1]
    comptime if method == "qr":
        var factored = qr_factor[gpu=gpu, block=block](a)
        return factored.solve[block=block](b)
    elif method == "svd":
        var pseudo = pinv[gpu=gpu](a)
        return matvec[gpu=gpu](pseudo, _canonical[m](b))
    else:
        raise Error(
            "lstsq: unknown method '", method, "'; expected 'qr' or 'svd'"
        )


struct RQ[dtype: DType, n: Int](
    Movable, Writable where dtype.is_floating_point() and n >= 1
):
    """`rq`'s result: `A = R Q` with `R` upper triangular and `Q`
    orthogonal.

    Both factors are formed, unlike `QR`, which holds reflectors and
    forms `Q` on request. The reason is that the reflectors here belong to
    a *different* matrix -- the reversed transpose `rq` factors -- so they
    say nothing directly about this `A`, and keeping them would hand a
    caller something whose meaning needs a paragraph. Two matrices is the
    honest shape.
    """

    var r: Static[Self.dtype, Self.n, Self.n]
    """The upper triangular factor."""

    var q: Static[Self.dtype, Self.n, Self.n]
    """The orthogonal factor."""

    def __init__(
        out self,
        var r: Static[Self.dtype, Self.n, Self.n],
        var q: Static[Self.dtype, Self.n, Self.n],
    ):
        """Holds the two factors; `rq` is what builds them.

        Args:
            r: The `n x n` upper-triangular factor.
            q: The `n x n` orthogonal factor.
        """
        self.r = r^
        self.q = q^

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


def _reverse_rows[
    T: TensorLike,
    gpu: Bool = False,
](a: T) raises -> Static[T.dtype, dim[T, 0], dim[T, 0]] where (
    T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
    and dim[T, 1] == dim[T, 0]
):
    """`J A`, with `J` the reversal permutation: row `i` becomes row
    `n - 1 - i`. On a device, a flip along axis 0; on the host, `n` row
    copies."""
    comptime n = dim[T, 0]
    comptime if gpu:
        if not a.on_host():
            return _axis_gather["flip"](
                a, Static[T.dtype, n, n]._static_layout(), 0, 0
            )
    var source = a.to_host()
    var values = List[Scalar[T.dtype]](length=n * n, fill=0)
    for i in range(n):
        for j in range(n):
            values[(n - 1 - i) * n + j] = source[i * n + j]
    return Static[T.dtype, n, n](values^, a.context())


def _reverse_both[
    T: TensorLike,
    gpu: Bool = False,
](a: T) raises -> Static[T.dtype, dim[T, 0], dim[T, 0]] where (
    T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
    and dim[T, 1] == dim[T, 0]
):
    """`J A J`: both index orders reversed, so `(i, j)` becomes
    `(n - 1 - i, n - 1 - j)`.

    This is the step that turns a lower triangular matrix into an upper
    triangular one, which is what makes the reversal trick below produce
    an `R` rather than an `L`. On a device, flips along both axes.
    """
    comptime n = dim[T, 0]
    comptime if gpu:
        if not a.on_host():
            var rows = _axis_gather["flip"](
                a, Static[T.dtype, n, n]._static_layout(), 0, 0
            )
            return _axis_gather["flip"](
                rows, Static[T.dtype, n, n]._static_layout(), 1, 0
            )
    var source = a.to_host()
    var values = List[Scalar[T.dtype]](length=n * n, fill=0)
    for i in range(n):
        for j in range(n):
            values[(n - 1 - i) * n + (n - 1 - j)] = source[i * n + j]
    return Static[T.dtype, n, n](values^, a.context())


def rq[
    T: TensorLike,
    gpu: Bool = False,
    block: Int = 16,
](a: T) raises -> RQ[T.dtype, dim[T, 0]] where (
    (T.dtype.is_floating_point() and dim[T, 0] >= dim[T, 0] and dim[T, 0] >= 1)
    and T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
    and dim[T, 1] == dim[T, 0]
):
    """The RQ factorization of a square `a`: `a = R Q` with `R` upper
    triangular and `Q` orthogonal. `scipy.linalg.rq`.

    The `n >= n` in the `where` clause is not a typo: `qr_factor` requires
    `m >= n`, and the prover does no arithmetic on evidence, so a square
    call restates that clause with both sides spelled `n` (`findings.mdc`).

    LAPACK has `gerqf` for this; numax does not, and does not need one.
    With `J` the reversal permutation (`J J == I`), take the QR of
    `(J a)^T`:

        (J a)^T = Qb Rb   so   J a = Rb^T Qb^T

    and therefore `a = (J Rb^T J)(J Qb^T)`. The right factor is a product
    of orthogonal matrices and so orthogonal; the left one is `Rb^T`
    conjugated by `J`, and conjugating a *lower* triangular matrix by the
    reversal gives an *upper* triangular one, which is the whole trick.
    So `R = J Rb^T J` and `Q = J Qb^T`, and the actual factorization work
    is `qr_factor`'s -- blocked, device-resident, trailing update in MAX.

    Square only. SciPy takes a rectangular `a`, but the reversal identity
    above needs `J` on both sides of `R`, so a non-square case wants two
    different reversals and a shape argument that changes the return type;
    deferred rather than guessed at.

    **Tier 2**, like `qr_factor`. The three permutations and the two
    transposes are `O(n^2)` on the host, against the factorization's
    `O(n^3)` on the device.

    Parameters:
        T: The `TensorLike` type of `a`, a square floating-point matrix.
        gpu: Whether the QR, transposes and reversals run as kernels on `a`'s
            accelerator rather than on the host.
        block: Panel width of the underlying `qr_factor`.

    Args:
        a: The `n x n` matrix to factor.

    Returns:
        The `RQ` holding the `n x n` upper-triangular `r` and orthogonal `q`
        with `a == r @ q`, on `a`'s device.

    Raises:
        If an allocation, copy or kernel launch fails.
    """
    comptime n = dim[T, 0]
    var reversed = _reverse_rows[gpu=gpu](a)
    var transposed = transpose[gpu=gpu](reversed)
    var factored = qr_factor[gpu=gpu, block=block](transposed)

    var rb = factored.r()
    var qb = factored.q()

    var rb_t = transpose[gpu=gpu](rb)
    var qb_t = transpose[gpu=gpu](qb)

    return RQ[T.dtype, n](
        _reverse_both[gpu=gpu](rb_t), _reverse_rows[gpu=gpu](qb_t)
    )


def lstsq[
    T: FloatLike, m: Int, n: Int
](a: Array[T, m * n], b: Array[T, m]) -> Array[T, n] where m >= n:
    """The `Array`-tier overload: one problem in registers, generic over
    the `FloatLike` conformer. The algorithm and its bound are documented
    at `numax.linalg._array.qr.lstsq`.

    Parameters:
        T: The `FloatLike` conformer of the entries.
        m: The number of rows, at least `n`.
        n: The number of columns.

    Args:
        a: The `m x n` design matrix, row-major.
        b: The right-hand side, length `m`.

    Returns:
        The length-`n` `x` minimizing `||a x - b||`.
    """
    return _array_lstsq[T=T, m=m, n=n](a, b)


struct DynamicQR[dtype: DType, gpu: Bool = False](
    Movable, Writable where dtype.is_floating_point()
):
    """A blocked Householder QR of an `m x n` matrix whose extents are
    run-time values: `QR`'s storage and operations without `m` and `n` in
    the type. What `qr_factor` returns for a run-time-shaped matrix, and
    what `lstsq` solves through for one.

    The same `geqr2_panel` and block-reflector updates as `QR`, whose
    kernels already take their extents at run time.
    """

    var factored: Dynamic[Self.dtype, 2]
    """`R` above the diagonal and the reflectors below it, `m x n`."""
    var taus: Dynamic[Self.dtype, 1]
    """The `n` reflector scales."""
    var m: Int
    """Rows."""
    var n: Int
    """Columns."""
    var block: Int
    """The panel width the factorization ran at."""

    def __init__(
        out self,
        var factored: Dynamic[Self.dtype, 2],
        var taus: Dynamic[Self.dtype, 1],
        m: Int,
        n: Int,
        block: Int,
    ):
        """Wraps a finished factorization; `qr_factor` is what builds one.

        Args:
            factored: The packed factor.
            taus: The reflector scales.
            m: Rows.
            n: Columns.
            block: The panel width.
        """
        self.factored = factored^
        self.taus = taus^
        self.m = m
        self.n = n
        self.block = block

    def r(
        mut self,
    ) raises -> Dynamic[Self.dtype, 2] where Self.dtype.is_floating_point():
        """`R`, `n x n` upper triangular, as `QR.r`.

        Returns:
            A copy of `R` on the factorization's device.

        Raises:
            If the allocation or the launch fails.
        """
        var ctx = self.factored.context()
        var out = zeros_dyn[Self.dtype, 2](self.n, self.n, ctx=ctx)
        var fp = (
            self.factored.tile().unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        )
        var op = out.tile().unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var n = self.n

        @always_inline
        def upper[
            w: Int, alignment: Int = 1
        ](coord: Coord) {var fp, var op, var n}:
            var e = coord_to_index_list(coord)[0]
            if e // n <= e % n:
                op[unsafe_offset=e] = fp[unsafe_offset=e]

        elementwise[simd_width=1, target=_target[Self.gpu]()](
            upper, Coord(self.n * self.n), ctx
        )
        ctx.synchronize()
        return out^

    def q(
        mut self,
    ) raises -> Dynamic[Self.dtype, 2] where Self.dtype.is_floating_point():
        """The thin `Q`, `m x n` with orthonormal columns, as `QR.q`.

        Returns:
            `Q` on the factorization's device.

        Raises:
            If an allocation or a launch fails.
        """
        var ctx = self.factored.context()
        var out = zeros_dyn[Self.dtype, 2](self.m, self.n, ctx=ctx)
        var op = out.tile().unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var n = self.n

        @always_inline
        def identity[w: Int, alignment: Int = 1](coord: Coord) {var op, var n}:
            var i = coord_to_index_list(coord)[0]
            op[unsafe_offset=i * n + i] = 1

        elementwise[simd_width=1, target=_target[Self.gpu]()](
            identity, Coord(self.n), ctx
        )
        var ov = out.tile()
        var work = _ReflectorWork[Self.dtype](self.m, self.n, self.block, ctx)
        var steps = (self.n + self.block - 1) // self.block
        for step in range(steps):
            var k = (steps - 1 - step) * self.block
            var nb = min(self.block, self.n - k)
            _apply_block_reflector[transposed=False, gpu=Self.gpu](
                self.factored.tile(),
                self.taus.tile(),
                ov,
                k,
                nb,
                self.m,
                self.m - k,
                self.n - k,
                k,
                k,
                work,
                ctx,
            )
        ctx.synchronize()
        return out^

    def solve[
        B: TensorLike
    ](mut self, b: B, block: Int = 16) raises -> Dynamic[Self.dtype, 1] where (
        Self.dtype.is_floating_point()
        and B.dtype == Self.dtype
        and B.LayoutType.rank == 1
    ):
        """The least-squares solution of `A x ~= b`, as `QR.solve`: `Q^T b`
        through the reflectors, then a back substitution against the
        packed `R`, which is read in place.

        Parameters:
            B: The tensor type of `b`.

        Args:
            b: The length-`m` right-hand side.
            block: The substitution's panel width.

        Returns:
            The length-`n` `x` minimizing `||A x - b||`.

        Raises:
            If `b` is not `m` long, or a device operation fails.
        """
        if b.size() != self.m:
            raise Error(
                "lstsq: b has ", b.size(), " entries for ", self.m, " rows"
            )
        var ctx = self.factored.context()
        var wide = rebind_var[Dynamic[Self.dtype, 2]](
            _same_order(b, row_major(_dyn_shape[2](self.m, 1)))
        )
        var wv = wide.tile()
        var work = _ReflectorWork[Self.dtype](self.m, 1, self.block, ctx)
        var steps = (self.n + self.block - 1) // self.block
        for step in range(steps):
            var k = step * self.block
            var nb = min(self.block, self.n - k)
            _apply_block_reflector[transposed=True, gpu=Self.gpu](
                self.factored.tile(),
                self.taus.tile(),
                wv,
                k,
                nb,
                self.m,
                self.m - k,
                1,
                k,
                0,
                work,
                ctx,
                full_rows=True,
            )
        ctx.synchronize()
        var head = zeros_dyn[Self.dtype, 1](self.n, ctx=ctx)
        var wp = wide.tile().unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var hp = head.tile().unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

        @always_inline
        def narrow[w: Int, alignment: Int = 1](coord: Coord) {var wp, var hp}:
            var i = coord_to_index_list(coord)[0]
            hp[unsafe_offset=i] = wp[unsafe_offset=i]

        elementwise[simd_width=1, target=_target[Self.gpu]()](
            narrow, Coord(self.n), ctx
        )
        ctx.synchronize()
        _ = wide^
        var fv = self.factored.tile()
        var hv = head.tile()
        _trsv[
            Self.dtype,
            type_of(fv).LayoutType,
            type_of(hv).LayoutType,
            upper=True,
            unit=False,
            gpu=Self.gpu,
        ](fv, hv, self.n, block, ctx)
        ctx.synchronize()
        return head^

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


def qr_factor[
    T: TensorLike,
    gpu: Bool = False,
    block: Int = 32 if gpu else 16,
](a: T) raises -> DynamicQR[T.dtype, gpu] where (
    T.dtype.is_floating_point()
    and T.LayoutType.rank == 2
    and not T.LayoutType.all_dims_known
):
    """**Tier 2.** The run-time-shape overload: blocked Householder QR of
    an `m x n` matrix with `m >= n` whose extents are data. LAPACK's
    `geqrf`.

    The static overload's loop -- `geqr2_panel`, then the block reflector
    applied to the trailing columns through three GEMMs -- over a
    run-time-shaped copy of `a`.

    Parameters:
        T: The `TensorLike` type of `a`, a rank-2 run-time-shaped matrix.
        gpu: Run the panels and the updates on `a`'s device.
        block: The panel width.

    Args:
        a: The `m x n` matrix, `m >= n`.

    Returns:
        A `DynamicQR` carrying `r`, `q` and `solve`.

    Raises:
        If `m < n` or `n == 0`, or a device operation fails.
    """
    var m = a.dim_at(0)
    var n = a.dim_at(1)
    if n < 1 or m < n:
        raise Error("qr_factor: need m >= n >= 1, got ", m, " x ", n)
    var ctx = a.context()
    var factored = rebind_var[Dynamic[T.dtype, 2]](
        _same_order(a, row_major(_dyn_shape[2](m, n)))
    )
    var taus = zeros_dyn[T.dtype, 1](n, ctx=ctx)
    var scratch = zeros[T.dtype, _PANEL_THREADS + 1](ctx)
    var fv = factored.tile()
    var tv = taus.tile()
    var sv = scratch.tile()
    var work = _ReflectorWork[T.dtype](m, n, block, ctx)
    var k = 0
    while k < n:
        var nb = min(block, n - k)
        comptime if gpu:
            rebind_var[DeviceContext[]](ctx).enqueue_function[
                geqr2_panel[
                    T.dtype,
                    ALayout=type_of(fv).LayoutType,
                    TauLayout=type_of(tv).LayoutType,
                    SLayout=type_of(sv).LayoutType,
                    gpu=True,
                ]
            ](
                fv,
                tv,
                sv,
                Int32(k),
                Int32(nb),
                Int32(m),
                grid_dim=1,
                block_dim=_PANEL_THREADS,
            )
        else:
            geqr2_panel(fv, tv, sv, Int32(k), Int32(nb), Int32(m))
        _apply_block_reflector[transposed=True, gpu=gpu](
            fv,
            tv,
            fv,
            k,
            nb,
            m,
            m - k,
            n - k - nb,
            k,
            k + nb,
            work,
            ctx,
        )
        k += nb
    ctx.synchronize()
    _ = scratch^
    return DynamicQR[T.dtype, gpu](factored^, taus^, m, n, block)


def lstsq[
    A: TensorLike,
    B: TensorLike,
    gpu: Bool = False,
    block: Int = 16,
](a: A, b: B) raises -> Dynamic[A.dtype, 1] where (
    A.dtype.is_floating_point()
    and A.LayoutType.rank == 2
    and B.dtype == A.dtype
    and B.LayoutType.rank == 1
    and not (A.LayoutType.all_dims_known and B.LayoutType.all_dims_known)
):
    """The run-time-shape overload of `lstsq`: `qr_factor` and
    `DynamicQR.solve`, the `method="qr"` route. `numpy.linalg.lstsq`'s
    first return value.

    Parameters:
        A: The `TensorLike` type of `a`, `m x n` with `m >= n`.
        B: The `TensorLike` type of `b`, length `m`.
        gpu: Run the factorization and the solve on the device.
        block: The panel width.

    Args:
        a: The design matrix.
        b: The right-hand side.

    Returns:
        The length-`n` `x` minimizing `||a x - b||`, on `a`'s device.

    Raises:
        If `m < n`, `b` is not `m` long, or a device operation fails.
    """
    var shaped = rebind_var[Dynamic[A.dtype, 2]](
        _same_order(a, row_major(_dyn_shape[2](a.dim_at(0), a.dim_at(1))))
    )
    var factored = qr_factor[gpu=gpu, block=block](shaped)
    return factored.solve(b, block)


def qr[
    T: TensorLike,
    gpu: Bool = False,
    block: Int = 16 if gpu else 32,
](a: T) raises -> Tuple[
    Static[T.dtype, dim[T, 0], dim[T, 1]],
    Static[T.dtype, dim[T, 1], dim[T, 1]],
] where (
    T.dtype.is_floating_point()
    and T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
    and dim[T, 0] >= dim[T, 1]
):
    """**Tier 2.** Thin QR factorization returning `(Q, R)` as a move-only
    tuple (`var q, r = qr(a)`). `numpy.linalg.qr(a, mode="reduced")`.

    Wraps `qr_factor` and materializes both thin `Q` (`m x n`) and upper
    triangular `R` (`n x n`) on `a`'s device. Use `qr_factor` directly when
    only `R` or `Q^T b` is needed.
    """
    var f = qr_factor[gpu=gpu, block=block](a)
    return f.unpack()


def qr[
    T: TensorLike,
    gpu: Bool = False,
    block: Int = 16 if gpu else 32,
](a: T) raises -> Tuple[
    Dynamic[T.dtype, 2],
    Dynamic[T.dtype, 2],
] where (
    T.dtype.is_floating_point()
    and T.LayoutType.rank == 2
    and not T.LayoutType.all_dims_known
):
    """**Tier 2.** Thin QR factorization for run-time-shaped `Dynamic`
    matrices, returning `(Q, R)` as a move-only tuple (`var q, r = qr(a)`).
    """
    var f = qr_factor[gpu=gpu, block=block](a)
    var q_mat = f.q()
    var r_mat = f.r()
    return (q_mat^, r_mat^)


def qr[
    T: FloatLike, n: Int
](a: Array[T, n * n]) -> Tuple[Array[T, n * n], Array[T, n * n]]:
    """**Tier 1.** Householder QR on a register-resident `Array[T, n*n]`.
    Forwards to `numax.linalg._array.qr.qr`."""
    return _array_qr[T, n](a)
