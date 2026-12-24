"""Cholesky factorization and the solves that reuse it.
`scipy.linalg`'s `cholesky`/`cho_solve` pair.

**The `Tensor` tier.** MAX ships no Cholesky at any size -- its only
factorization is `qr_factorization`, on the older `LayoutTensor`, which
numax denies rather than bridges -- so this is numax's, as is the
`FloatLike`-generic tier in `numax.linalg.cholesky`.

`cholesky` here is right-looking and blocked: each step factors
one `block x block` diagonal panel, solves the panel below it, then
subtracts `L21 @ L21.T` from what remains. That subtraction is the entire
cubic cost and it is a matrix product, so it goes to `blas.matmul` and
inherits MAX's dispatch. Tier 2, host-orchestrated, and it raises on a
matrix that is not positive definite.

The `Array` tier is where a Cholesky differentiates -- calling it at
`Dual` gives the derivative of a factorization with no adjoint rule
written anywhere -- and it floors the diagonal rather than raising,
because a tier-1 kernel cannot branch on a value.

Neither tier pivots, and neither needs to: a symmetric positive definite
matrix does not require it. That is a theorem, not luck.
"""

from layout import Coord, TileTensor, coord_to_index_list
from layout.layout import TensorLayout, row_major
from numax.core._drive import _max_matmul
from numax.core._drive import elementwise
from max.gpu.host import DeviceContext
from std.sys.info import align_of
from std.utils import IndexList

from ..core.tensorlike import TensorLike, TensorView, dim, is_row_major
from ..core.tensor import (
    Dynamic,
    Static,
    _dyn_shape,
    _same_order,
    tril,
    zeros,
    zeros_dyn,
)

from .blas import _target
from .common import _mut_view, _mut_view_as, _Dense, _vector_aligned
from .panel import (
    _PANEL_THREADS,
    _View,
    _second_view,
    pack_block,
    potrf_diag,
    trsm_right_lower_t,
)
from .qr import _MIN_GEMM_COLS
from .triangular import (
    _solve_triangular_matrix,
    _solve_triangular_vector,
    solve_triangular,
)
from std.collections import Array
from ..core.numeric import FloatLike
from ._array.cholesky import cholesky as _array_cholesky
from ._array.cholesky import cholesky_solve as _array_cholesky_solve


def _potrf_blocked[
    dtype: DType,
    gpu: Bool,
    block: Int,
    WLayout: TensorLayout,
    ILayout: TensorLayout,
](
    wv: _View[dtype, WLayout, _],
    iv: _View[DType.int32, ILayout, _],
    n: Int,
    tile: Int,
    ctx: DeviceContext,
) raises where dtype.is_floating_point():
    """The blocked right-looking factorization in place on `wv`, an `n x n`
    matrix whose order may be static or run-time: `potrf_diag` on each
    diagonal block, the panel solve, and the symmetric trailing update in
    `tile x tile` GEMMs with a subtracting epilogue. `iv` receives the
    first non-positive pivot, one-based. Both `cholesky` overloads run
    this; the caller synchronizes and reads `iv`."""
    # `L21` made dense for the GEMM. `n x block` covers every step's panel,
    # so it is allocated once rather than per step.
    var operand = zeros_dyn[dtype, 2](n, block, ctx=ctx)
    # The GEMM's own output, which nothing reads -- the epilogue subtracts
    # each tile into the trailing block as it is computed. It still has to
    # be the product's full size, since `matmul` writes `c` regardless.
    var scratch = zeros_dyn[dtype, 2](min(tile, n), min(tile, n), ctx=ctx)

    var ov = operand.tile()
    var sv = scratch.tile()

    var k = 0
    while k < n:
        var nb = min(block, n - k)

        comptime if gpu:
            rebind_var[DeviceContext[]](ctx).enqueue_function[
                potrf_diag[
                    dtype,
                    ALayout=type_of(wv).LayoutType,
                    ILayout=type_of(iv).LayoutType,
                    gpu=True,
                ]
            ](
                wv,
                iv,
                Int32(k),
                Int32(nb),
                grid_dim=1,
                block_dim=_PANEL_THREADS,
            )
        else:
            potrf_diag(wv, iv, Int32(k), Int32(nb))

        trsm_right_lower_t[target=_target[gpu]()](wv, k, nb, n, ctx)

        var m = n - k - nb
        if m > 0:
            var base = k + nb

            # `L21` made dense once for the whole trailing update. Every
            # tile below is a contiguous row range of it, which is itself
            # dense, so the tiling costs no extra packing.
            var panel: _Dense[dtype, _] = TileTensor(
                ov.ptr_at_offset(Coord(0, 0)), row_major(Coord(m, nb))
            )
            pack_block[target=_target[gpu]()](wv, panel, base, k, m, nb, ctx)

            # `A22 -= L21 @ L21^T` is symmetric, so only the lower block
            # triangle is computed. See the module docstring for why this
            # is a loop over tiles rather than one GEMM.
            var tiles = (m + tile - 1) // tile
            for ti in range(tiles):
                var row0 = ti * tile
                var rows = min(tile, m - row0)
                for tj in range(ti + 1):
                    var col0 = tj * tile
                    var cols = min(tile, m - col0)

                    # Two views of the packed panel, because `matmul` takes
                    # both operands mutably and rejects two live views that
                    # share an origin.
                    var left: _Dense[dtype, _] = TileTensor(
                        ov.ptr_at_offset(Coord(row0, 0)),
                        row_major(Coord(rows, nb)),
                    )
                    var right = _second_view(
                        TileTensor(
                            ov.ptr_at_offset(Coord(col0, 0)),
                            row_major(Coord(cols, nb)),
                        )
                    )
                    var product: _Dense[dtype, _] = TileTensor(
                        sv.ptr_at_offset(Coord(0, 0)),
                        row_major(Coord(rows, cols)),
                    )

                    var r0 = base + row0
                    var c0 = base + col0

                    # See `_MIN_GEMM_COLS`: a one-column product takes
                    # MAX's GEMV path, which reads past a row count off a
                    # lane multiple. The ragged last column tile is that
                    # shape, and `rows * nb` is small enough to write
                    # directly.
                    if cols < _MIN_GEMM_COLS:

                        @always_inline
                        def narrow[
                            w: Int, alignment: Int = 1
                        ](coord: Coord) {
                            var wv,
                            var ov,
                            var r0,
                            var c0,
                            var row0,
                            var col0,
                            var nb,
                        }:
                            var at = coord_to_index_list(coord)
                            var to = Coord(r0 + at[0], c0 + at[1])
                            var total = wv[to]
                            for t in range(nb):
                                total -= (
                                    ov[Coord(row0 + at[0], t)]
                                    * ov[Coord(col0 + at[1], t)]
                                )
                            wv.store[1](to, total)

                        elementwise[simd_width=1, target=_target[gpu]()](
                            narrow, Coord(rows, cols), ctx
                        )
                        continue

                    @always_inline
                    def subtract[
                        _dtype: DType,
                        width: SIMDLength,
                        *,
                        alignment: Int = align_of[SIMD[_dtype, width]](),
                    ](idx: Coord, value: SIMD[_dtype, width]) {
                        var wv, var r0, var c0
                    } -> None:
                        var at = Coord(r0 + Int(idx[0]), c0 + Int(idx[1]))
                        if _vector_aligned[_dtype, width](
                            Int(wv.unsafe_ptr()),
                            Int(wv.layout.stride[0]().value()),
                            at,
                        ):
                            wv.store[width](
                                at,
                                wv.load[width](at)
                                - rebind[SIMD[dtype, width]](value),
                            )
                        else:
                            wv.store[
                                width, alignment=align_of[Scalar[_dtype]]()
                            ](
                                at,
                                wv.load[
                                    width, alignment=align_of[Scalar[_dtype]]()
                                ](at)
                                - rebind[SIMD[dtype, width]](value),
                            )

                    _max_matmul[
                        transpose_b=True,
                        target=_target[gpu](),
                    ](product, left, right, subtract, ctx)

        k += nb
    ctx.synchronize()
    _ = operand^
    _ = scratch^


def cholesky[
    T: TensorLike,
    gpu: Bool = False,
    block: Int = 32 if gpu else 64,
    tile: Int = dim[T, 0] if gpu else 128,
](a: T) raises -> Static[T.dtype, dim[T, 0], dim[T, 0]] where (
    T.dtype.is_floating_point()
    and T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
    and dim[T, 1] == dim[T, 0]
):
    """**Tier 2.** The lower-triangular `L` with `L @ L.T == a`, blocked
    and device-resident.

    MAX has no Cholesky -- `qr_factorization` is its only factorization,
    and that one is on the older `LayoutTensor` -- so this is numax filling
    a gap rather than calling into one. What it does not do is fill it from
    scratch: this is the right-looking blocked algorithm, so each step
    factors one `block x block` diagonal block, solves the panel below it,
    and then subtracts `L21 @ L21.T` from everything remaining. That last
    subtraction is the whole cubic cost of a Cholesky, and it is a matrix
    product, so it goes to `linalg.matmul` and inherits MAX's dispatch. The
    panel work is `O(n * block^2)` and the GEMM is `O(n^3)`.

    **The trailing update is symmetric, and only its lower block triangle
    is computed.** `L21 @ L21.T` is symmetric, so a single `m x m` GEMM
    would spend half its flops and half its epilogue traffic on a half that
    `tril` discards at the end. BLAS calls this `syrk`; MAX ships no
    symmetric or triangular BLAS-3 at all (searched at the `26.5` pin, see
    `docs/parity.md`), so it is a loop here over tiles of `tile x tile`
    covering `ti >= tj`. Diagonal tiles still compute their own full square,
    which wastes `O(tile / m)` rather than a half.

    Tiling costs launches and buys two things. The flops and the epilogue's
    read-modify-write both halve, and -- the larger effect on the host,
    because the update is bandwidth-bound rather than compute-bound -- the
    throwaway product `matmul` insists on writing shrinks from `m x m` to
    one tile. No extra packing: `L21` is packed dense once, and every tile's
    operands are contiguous row ranges of that one buffer.

    **Nothing leaves the device.** The matrix is copied once on the way in
    and once on the way out and is otherwise never touched by the host: the
    diagonal block and the panel solve are `numax.linalg.panel` kernels
    addressing the matrix in place, and the trailing update's result goes
    straight back into the strided trailing block through `matmul`'s
    epilogue. Only the GEMM's *operand* is copied, into an `n x block`
    scratch reused every step, because MAX's `matmul` ignores the row
    stride of its arguments and so cannot read `L21` where it lies. One
    `L21` serves as both operands under `transpose_b`.

    The cost is two `n x n` workspaces beside the matrix: one for the
    result and one MAX writes the GEMM into and nothing reads, which has to
    exist because `matmul` stores to `c` whether an epilogue is supplied or
    not. LAPACK's `potrf` takes a workspace argument for the same reason.

    The three round trips per block step that the previous version needed
    -- panel down, operands down, update back -- are gone, and with them
    the `O(n^2)` copy band they put on every step.

    `block` is a parameter so a caller can tune it or set it to `n` to get
    the unblocked algorithm back. The cost is `A * n^2 * block` for the
    panel solve plus `B * n^3 / block` for the GEMM's own writes to `c`, so
    it has an interior minimum, and the default is measured rather than
    guessed -- `64` on the host, `32` on a device.

    **The two targets disagree, and the default follows `gpu` rather than
    splitting the difference.** That is not per-architecture code: `gpu` is
    the axis this library already splits on everywhere, and no vendor is
    named. What differs is `A`. On the host the panel solve is one thread
    per row, so `A` is large and a wider block pays for itself through a
    better GEMM shape; on a device the same solve is one thread per row
    across the whole GPU, `A` is already small, and a wider block only
    makes the panel and the launch count worse.

    Measured on an Apple M3 Pro at `float32`, GFLOP/s. Host:

        n     block=32   block=48   block=64
        128       6.04       6.72       6.43
        256      14.38      15.34      15.70
        512      24.75      31.56      32.52
        1024     36.77      51.90      45.22

    `64` is a few percent ahead at `n = 256` and `512` and 15% behind at
    `1024`, so `48` is the one that is never wrong by much. Metal, same
    machine's 18-core GPU:

        n     block=32   block=48   block=64   block=128
        512      15.50         --      12.84          --
        1024     62.93      56.11      51.39       34.63

    monotonically worse as the block grows, so `32` stands there.

    The host default moved from `32` to `48` when `trsm_right_lower_t`'s
    inner dot product was vectorized, and from `48` to `64` when the
    trailing update became symmetric: both cheapen a term that a wider
    block pays for, and each moves the minimum right.

    `tile` cuts the trailing update into blocks; see the module docstring
    for why it exists. `128` on the host, where it is worth 12-15% at
    `n = 1024`. **On a device it defaults to `n` -- untiled -- which
    reverses what this docstring said at the previous MAX pin.** A fixed
    `tile = 512` used to cost "nothing measurable" (63.3-63.4 GFLOP/s
    untiled against 60.0-63.8 tiled at `n = 1024`); under `max-core 26.6`
    / `mojo 1.1` the same comparison, NVIDIA A10G, is 62.4 against 44.5 at
    `n = 1024`, 204.0 against 90.5 at `n = 2048`, and 484.1 against 136.5
    at `n = 4096` -- a cost that grows from 40% to 3.5x with `n` rather
    than staying flat, so more tiles now means more relative launch
    overhead where it used to mean none. The memory `tile` trades for is
    real only past what a modern device holds without noticing: untiled
    scratch is `n x n` rather than `tile x tile`, 64 MiB at `n = 4096`
    against 1 MiB, trivial next to a 23 GB A10G. Pass a smaller `tile`
    explicitly on a memory-constrained device or a much larger `n`; not
    re-measured on Metal. No pivoting, and none is needed: a symmetric
    positive definite matrix does not require it.

    Raises when a diagonal entry comes out non-positive, which is what a
    matrix that is not positive definite looks like from in here. The check
    happens **once, at the end**: `potrf_diag` records the first bad pivot
    in a device-side `info` tensor and floors it, so the factorization runs
    to completion either way rather than putting a device synchronization
    in the loop. The sibling `cholesky` over `Array[T, n*n]` floors the
    diagonal too but has no way to report it, because a tier-1 kernel
    cannot branch on a value.

    Parameters:
        T: The `TensorLike` type of `a`, a square floating-point matrix.
        gpu: Whether the diagonal blocks, panel solves and trailing GEMMs run
            as kernels on `a`'s accelerator rather than on the host.
        block: Width of each diagonal block; `n` gives the unblocked
            algorithm.
        tile: Side of the square tiles the symmetric trailing update is split
            into, so only its lower block triangle is computed.

    Args:
        a: The `n x n` symmetric positive definite matrix.

    Returns:
        The `n x n` lower-triangular factor `L`, zeros above the diagonal, on
        `a`'s device.

    Raises:
        If `a` is not positive definite (a non-positive pivot, whose index the
        message names), or if a device operation fails.
    """
    comptime n = dim[T, 0]
    var ctx = a.context()
    var work = Static[T.dtype, n, n](ctx)
    var info = zeros[DType.int32, 1](ctx)
    var wv = work.tile()
    var iv = info.tile()
    pack_block[target=_target[gpu]()](_mut_view(a), wv, 0, 0, n, n, ctx)
    _potrf_blocked[T.dtype, gpu, block](wv, iv, n, tile, ctx)
    var flag = Int(info.to_host()[0])
    if flag != 0:
        raise Error(
            (
                "cholesky: matrix is not positive definite (non-positive pivot"
                " at index "
            ),
            flag - 1,
            ")",
        )

    return tril[gpu=gpu](work)


def cholesky[
    T: TensorLike,
    gpu: Bool = False,
    block: Int = 32 if gpu else 64,
](a: T) raises -> Dynamic[T.dtype, 2] where (
    T.dtype.is_floating_point()
    and T.LayoutType.rank == 2
    and not T.LayoutType.all_dims_known
):
    """**Tier 2.** The run-time-shape overload: the lower-triangular `L`
    with `L @ L.T == a` for a matrix whose order is data.
    `scipy.linalg.cholesky(a, lower=True)`.

    The same blocked factorization as the static overload -- one helper,
    `_potrf_blocked`, runs both -- with the trailing update in `128`-wide
    tiles on the host and one tile on the device, the static overload's
    defaults.

    Parameters:
        T: The `TensorLike` type of `a`, a rank-2 run-time-shaped matrix.
        gpu: Run the factorization on `a`'s device.
        block: The diagonal block width.

    Args:
        a: The symmetric positive definite `n x n` matrix; only its lower
            triangle is read.

    Returns:
        `L`, `n x n`, zero above the diagonal, on `a`'s device.

    Raises:
        If `a` is not square, not positive definite (the message names the
        pivot), or a device operation fails.
    """
    var n = a.dim_at(0)
    if a.dim_at(1) != n:
        raise Error(
            "cholesky: the matrix must be square, got ", n, " x ", a.dim_at(1)
        )
    var ctx = a.context()
    var work = rebind_var[Dynamic[T.dtype, 2]](
        _same_order(a, row_major(_dyn_shape[2](n, n)))
    )
    var info = zeros[DType.int32, 1](ctx)
    var wv = work.tile()
    var iv = info.tile()
    _potrf_blocked[T.dtype, gpu, block](wv, iv, n, n if gpu else 128, ctx)
    var flag = Int(info.to_host()[0])
    if flag != 0:
        raise Error(
            (
                "cholesky: matrix is not positive definite (non-positive pivot"
                " at index "
            ),
            flag - 1,
            ")",
        )
    var wp = work.tile().unsafe_ptr()

    @always_inline
    def upper_zero[w: Int, alignment: Int = 1](coord: Coord) {var wp, var n}:
        var e = coord_to_index_list(coord)[0]
        if e % n > e // n:
            wp[unsafe_offset=e] = 0

    elementwise[simd_width=1, target=_target[gpu]()](
        upper_zero, Coord(n * n), ctx
    )
    ctx.synchronize()
    return work^


def cholesky_solve[
    A: TensorLike,
    B: TensorLike,
    gpu: Bool = False,
    block: Int = 16,
](lower: A, b: B) raises -> Static[A.dtype, dim[A, 0]] where (
    A.dtype.is_floating_point()
    and A.LayoutType.rank == 2
    and A.LayoutType.all_dims_known
    and dim[A, 1] == dim[A, 0]
    and B.dtype == A.dtype
    and B.LayoutType.rank == 1
    and B.LayoutType.all_dims_known
    and dim[B, 0] == dim[A, 0]
):
    """**Tier 2.** Solve `A @ x = b` given `A`'s Cholesky factor `L`,
    blocked and device-resident. `scipy.linalg.cho_solve`.

    Two triangular solves, `L @ y = b` then `L.T @ x = y`, both through
    `solve_triangular`. The second one passes `trans=True` rather than
    transposing `L`: an `n x n` transpose would cost more than the solve
    it feeds, and the `Array` sibling only materializes one because a
    tier-1 kernel has no way to read an index pair conditionally.

    Takes the factor rather than `A` for the reason the `Array` version
    does -- one factorization, many right-hand sides -- so pair it with
    `cholesky`, whose output is exactly this input.

    MAX ships neither the factorization nor the solve, so both halves are
    numax's; the cubic work inside them is still MAX's `matmul`.

    Parameters:
        A: The `TensorLike` type of `lower`, a square floating-point matrix.
        B: The `TensorLike` type of `b`, with `lower`'s dtype and `n` rows.
        gpu: Whether both triangular solves run as kernels on `lower`'s
            accelerator rather than on the host.
        block: Width of the diagonal blocks the triangular solves step by.

    Args:
        lower: The `n x n` lower-triangular Cholesky factor `L` of `A`, as
            `cholesky` returns it.
        b: The right-hand side, length `n`.

    Returns:
        The solution `x` of `A @ x == b`, length `n`, on `lower`'s device.

    Raises:
        If a device operation fails; a zero on `L`'s diagonal is not detected
        and gives a non-finite result.
    """
    comptime n = dim[A, 0]
    var y = _solve_triangular_vector[
        upper=False, unit=False, trans=False, gpu=gpu, block=block
    ](lower, b)
    return _solve_triangular_vector[
        upper=True, unit=False, trans=True, gpu=gpu, block=block
    ](lower, y)


def cholesky_solve[
    A: TensorLike,
    B: TensorLike,
    gpu: Bool = False,
    block: Int = 16,
](lower: A, b: B) raises -> Static[A.dtype, dim[A, 0], dim[B, 1]] where (
    A.dtype.is_floating_point()
    and A.LayoutType.rank == 2
    and A.LayoutType.all_dims_known
    and dim[A, 1] == dim[A, 0]
    and B.dtype == A.dtype
    and B.LayoutType.rank == 2
    and B.LayoutType.all_dims_known
    and dim[B, 0] == dim[A, 0]
):
    """**Tier 2.** Solve `A @ X = B` given `A`'s Cholesky factor `L`, for
    a matrix `B`. `scipy.linalg.cho_solve` with a two-dimensional
    right-hand side.

    The vector overload's two solves against the matrix `solve_triangular`,
    so the update between diagonal blocks is a GEMM. This is the spelling
    a Gaussian process wants when it has a batch of right-hand sides
    rather than one.

    Parameters:
        A: The `TensorLike` type of `lower`, a square floating-point matrix.
        B: The `TensorLike` type of `b`, with `lower`'s dtype and `n` rows.
        gpu: Whether both triangular solves run as kernels on `lower`'s
            accelerator rather than on the host.
        block: Width of the diagonal blocks the triangular solves step by.

    Args:
        lower: The `n x n` lower-triangular Cholesky factor `L` of `A`, as
            `cholesky` returns it.
        b: The `n x k` right-hand sides, one per column.

    Returns:
        The `n x k` solution `X` of `A @ X == B`, on `lower`'s device.

    Raises:
        If a device operation fails; a zero on `L`'s diagonal is not detected
        and gives a non-finite result.
    """
    comptime n = dim[A, 0]
    comptime rhs = dim[B, 1]
    var y = _solve_triangular_matrix[
        upper=False, unit=False, trans=False, gpu=gpu, block=block
    ](lower, b)
    return _solve_triangular_matrix[
        upper=True, unit=False, trans=True, gpu=gpu, block=block
    ](lower, y)


def cholesky[T: FloatLike, n: Int](a: Array[T, n * n]) -> Array[T, n * n]:
    """The `Array`-tier overload: one problem in registers, generic over
    the `FloatLike` conformer. The algorithm and its bound are documented
    at `numax.linalg._array.cholesky.cholesky`.

    Parameters:
        T: The `FloatLike` conformer of the entries.
        n: The matrix order.

    Args:
        a: The `n x n` symmetric positive definite matrix, row-major.

    Returns:
        The `n x n` lower-triangular factor `L`, row-major.
    """
    return _array_cholesky[T=T, n=n](a)


def cholesky_solve[
    T: FloatLike, n: Int
](lower: Array[T, n * n], b: Array[T, n]) -> Array[T, n]:
    """The `Array`-tier overload: one problem in registers, generic over
    the `FloatLike` conformer. The algorithm and its bound are documented
    at `numax.linalg._array.cholesky.cholesky_solve`.

    Parameters:
        T: The `FloatLike` conformer of the entries.
        n: The matrix order.

    Args:
        lower: The `n x n` lower-triangular Cholesky factor `L`, row-major.
        b: The right-hand side, length `n`.

    Returns:
        The solution `x` of `L @ L.T @ x == b`, length `n`.
    """
    return _array_cholesky_solve[T=T, n=n](lower, b)
