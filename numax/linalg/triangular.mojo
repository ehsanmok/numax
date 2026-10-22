"""Solves against triangular and tridiagonal matrices.
`scipy.linalg`'s `solve_triangular` and the banded solvers.

**The `Tensor` tier**, and **tier 2**: the blocked `solve_triangular`
here is what `LU.solve`, `cholesky_solve` and `QR.solve`
finish with. `numax.linalg.triangular` has the tier-1 `Array`
substitutions and `tridiagonal_solve`.

MAX has no triangular solve at any size -- no `trsm` outside the private
cuBLAS/rocBLAS FFI -- so nothing here delegates. The blocked, device-
resident `_trsv` pair is numax's: each step solves one `block x block`
diagonal system with a `numax.linalg.panel` kernel and then updates the
rest of the vector with a `gemv_sub`, which is where the `O(n^2)` is and
which MAX's `elementwise` parallelizes. `LU.solve` is their caller.

With several right-hand sides `_trsm` takes over and the update between
diagonal blocks becomes a GEMM, which is why `inverse` solves against a
whole identity in one call.
"""

from layout import Coord, TileTensor
from layout.tile_layout import TensorLayout, row_major
from linalg.matmul import matmul as _max_matmul
from max.gpu.host import DeviceContext
from std.sys.info import align_of
from std.utils import IndexList

from ..core.tensorlike import TensorLike, TensorView, dim, is_row_major
from ..core.tensor import Static, zeros_dyn

from .blas import _target
from .common import _mut_view, _mut_view_as, _Dense, _vector_aligned
from .panel import (
    _View,
    gemv_sub,
    pack_block,
    pack_vector,
    trsm_diag,
    trsv_diag,
)


def _trsv[
    dtype: DType,
    ALayout: TensorLayout,
    XLayout: TensorLayout,
    upper: Bool,
    unit: Bool,
    trans: Bool = False,
    gpu: Bool = False,
](
    a: _View[dtype, ALayout],
    x: _View[dtype, XLayout],
    n: Int,
    block: Int,
    ctx: DeviceContext,
) raises where dtype.is_floating_point():
    """Solve a triangular system against a vector, in place, blocked and
    device-resident.

    `upper` picks back substitution over forward; `unit` says the stored
    diagonal is not the triangle's, which is what the packed `L` of an LU
    needs; `trans` reads the triangle transposed, which is what a Cholesky
    solve's second half needs. The triangle is read where it lies -- a strided block is fine
    here, because both steps address it themselves rather than handing it
    to `matmul`.

    Two launches per block step: `trsv_diag` for the diagonal system,
    which is sequential and small, and `gemv_sub` for the update to the
    rest of the vector, which is `O(n^2)` overall and parallel over rows.
    Nothing crosses to the host.
    """
    var steps = (n + block - 1) // block
    for step in range(steps):
        var k = (n - (step + 1) * block) if upper else (step * block)
        var nb = block
        if upper:
            if k < 0:
                nb = block + k
                k = 0
        else:
            nb = min(block, n - k)

        comptime if gpu:
            ctx.enqueue_function[
                trsv_diag[
                    dtype,
                    ALayout=ALayout,
                    XLayout=XLayout,
                    upper=upper,
                    unit=unit,
                    trans=trans,
                    gpu=True,
                ]
            ](a, x, Int32(k), Int32(nb), grid_dim=1, block_dim=1)
        else:
            trsv_diag[
                ALayout=ALayout,
                XLayout=XLayout,
                upper=upper,
                unit=unit,
                trans=trans,
            ](a, x, Int32(k), Int32(nb))

        # Everything not yet solved, updated by the block just solved.
        comptime if upper:
            gemv_sub[trans=trans, target=_target[gpu]()](a, x, 0, k, k, nb, ctx)
        else:
            gemv_sub[trans=trans, target=_target[gpu]()](
                a, x, k + nb, k, n - k - nb, nb, ctx
            )


def _trsm[
    dtype: DType,
    ALayout: TensorLayout,
    upper: Bool,
    unit: Bool,
    trans: Bool = False,
    gpu: Bool = False,
](
    a: _View[dtype, ALayout],
    b: _Dense[dtype],
    n: Int,
    rhs: Int,
    block: Int,
    ctx: DeviceContext,
) raises where dtype.is_floating_point():
    """Solve a triangular system against a matrix, in place, blocked and
    device-resident. BLAS `trsm`, left side.

    `_trsv` with `rhs` right-hand sides at once, and the reason it is a
    separate routine rather than a loop over that one: with a matrix on
    the right the update between diagonal steps is a *matrix* product, so
    it goes to `linalg.matmul` and the whole solve is `O(n^2 * rhs)` of
    GEMM instead of `O(n^2)` of `gemv` done `rhs` times.

    `b` is a `_Dense` view, so dense and row-major by its type rather than
    by a promise in prose. That is not generality lost -- every caller here allocates it -- and it is what lets each
    block row of `b` be handed to `matmul` as a contiguous operand with no
    packing at all. The triangle is read where it lies and its block is
    packed, because `matmul` ignores row stride.

    `upper`, `unit` and `trans` mean what they mean in `_trsv`.
    """
    if n <= 0 or rhs <= 0:
        return

    # The triangle's block, made dense for the GEMM, and the GEMM's own
    # output, which nothing reads: the epilogue subtracts each tile into
    # `b` as it lands. Both allocated once for the whole solve.
    var operand = zeros_dyn[dtype, 2](n, block, ctx=ctx)
    var scratch = zeros_dyn[dtype, 2](n, rhs, ctx=ctx)
    var ov = operand.tile()
    var sv = scratch.tile()

    var steps = (n + block - 1) // block
    for step in range(steps):
        var k = (n - (step + 1) * block) if upper else (step * block)
        var nb = block
        if upper:
            if k < 0:
                nb = block + k
                k = 0
        else:
            nb = min(block, n - k)

        trsm_diag[upper=upper, unit=unit, trans=trans, target=_target[gpu]()](
            a, b, k, nb, rhs, ctx
        )

        # The rows still unsolved, updated by the block just solved.
        var row0 = 0 if upper else k + nb
        var rows = k if upper else n - k - nb
        if rows <= 0:
            continue

        var left: _Dense[dtype] = TileTensor(
            ov.ptr_at_offset(Coord(0, 0)), row_major(Coord(rows, nb))
        )
        pack_block[trans=trans, target=_target[gpu]()](
            a, left, row0, k, rows, nb, ctx
        )

        # `b`'s own rows `k..k+nb`: dense already, because `b` is.
        var right: _Dense[dtype] = TileTensor(
            b.ptr_at_offset(Coord(k, 0)), row_major(Coord(nb, rhs))
        )
        var product: _Dense[dtype] = TileTensor(
            sv.ptr_at_offset(Coord(0, 0)), row_major(Coord(rows, rhs))
        )

        @__parameter
        @always_inline
        @__copy_capture(b, row0)
        def subtract[
            _dtype: DType,
            width: SIMDLength,
            *,
            alignment: Int = align_of[SIMD[_dtype, width]](),
        ](idx: Coord, value: SIMD[_dtype, width]) capturing -> None:
            var at = Coord(row0 + Int(idx[0]), Int(idx[1]))
            if _vector_aligned[_dtype, width](
                Int(b.ptr), Int(b.layout.stride[0]().value()), at
            ):
                b.store[width](
                    at, b.load[width](at) - rebind[SIMD[dtype, width]](value)
                )
            else:
                b.store[width, alignment=align_of[Scalar[_dtype]]()](
                    at,
                    b.load[width, alignment=align_of[Scalar[_dtype]]()](at)
                    - rebind[SIMD[dtype, width]](value),
                )

        _max_matmul[elementwise_lambda_fn=subtract, target=_target[gpu]()](
            product, left, right, ctx
        )

    ctx.synchronize()

    # `tile()` erases the origin, so neither scratch tensor is kept alive
    # by its view and destruction is ASAP. See `numax.linalg.qr`.
    _ = operand^
    _ = scratch^


def solve_triangular[
    A: TensorLike,
    B: TensorLike,
    upper: Bool = False,
    unit: Bool = False,
    trans: Bool = False,
    gpu: Bool = False,
    block: Int = 16,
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
    """**Tier 2.** Solve `A @ x = b` for triangular `A`.
    `scipy.linalg.solve_triangular`.

    The `Tensor`-tier sibling of `forward_substitution` and
    `back_substitution`, which are one function here because `upper`
    already distinguishes them and a caller reaching for a triangular
    solve should not have to know which of two names its triangle wants.
    `unit=True` treats the diagonal as an implicit `1` without reading it,
    which is what an LU's packed `L` needs; `trans=True` solves against
    `A^T` without transposing `A`.

    MAX ships no triangular solve at any size -- `trsm` exists only inside
    its private cuBLAS/rocBLAS bindings, which are per-vendor and so out
    of bounds here -- so this is numax's, blocked and device-resident: one
    `numax.linalg.panel` kernel per diagonal block and one `gemv_sub`
    between them, nothing crossing to the host.

    `a` is taken mutably because `tile()` hands back a writable
    `TileTensor`; neither operand is modified. `b` is copied, so the
    caller's vector survives.

    Parameters:
        A: The `TensorLike` type of `a`, a square `n x n` floating-point
            matrix with static extents.
        B: The `TensorLike` type of `b`, a length-`n` vector of `A.dtype`.
        upper: Read the upper triangle of `a` rather than the lower one --
            the stored triangle, whatever `trans` says, as SciPy's `lower`.
        unit: Treat the diagonal of `a` as all ones without reading it.
        trans: Solve against `a^T` instead of `a`, without transposing it;
            a stored lower `L` then solves `L^T x = b`, an upper system.
        gpu: Run the blocked substitution on the tensors' device rather
            than the host.
        block: The width of the diagonal blocks.

    Args:
        a: The `n x n` triangular coefficient matrix; the other triangle is
            ignored.
        b: The length-`n` right-hand side, copied and left unmodified.

    Returns:
        The length-`n` solution, on `a`'s device.

    Raises:
        If a device allocation, copy or kernel launch fails; a zero on the
        diagonal does not raise and yields non-finite entries instead.
    """
    # `upper` names the stored triangle, as SciPy's `lower` does; the
    # substitution below takes the triangle it solves, which `trans` flips.
    return _solve_triangular_vector[
        upper=(upper != trans), unit=unit, trans=trans, gpu=gpu, block=block
    ](a, b)


def _solve_triangular_vector[
    A: TensorLike,
    B: TensorLike,
    upper: Bool = False,
    unit: Bool = False,
    trans: Bool = False,
    gpu: Bool = False,
    block: Int = 16,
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
    """Body of the public overload above, under a name a generic caller
    can pick without the prover having to refute the sibling overload."""
    comptime n = dim[A, 0]
    var ctx = a.context()
    var x = Static[A.dtype, n](ctx)
    var xv = x.tile()
    pack_vector[target=_target[gpu]()](_mut_view_as[A.dtype](b), xv, 0, n, ctx)
    _trsv[upper=upper, unit=unit, trans=trans, gpu=gpu](
        _mut_view(a), xv, n, block, ctx
    )
    ctx.synchronize()
    return x^


def solve_triangular[
    A: TensorLike,
    B: TensorLike,
    upper: Bool = False,
    unit: Bool = False,
    trans: Bool = False,
    gpu: Bool = False,
    block: Int = 16,
](a: A, b: B) raises -> Static[A.dtype, dim[A, 0], dim[B, 1]] where (
    A.dtype.is_floating_point()
    and A.LayoutType.rank == 2
    and A.LayoutType.all_dims_known
    and dim[A, 1] == dim[A, 0]
    and B.dtype == A.dtype
    and B.LayoutType.rank == 2
    and B.LayoutType.all_dims_known
    and dim[B, 0] == dim[A, 0]
):
    """**Tier 2.** Solve `A @ X = B` for triangular `A` and a matrix `B`.
    `scipy.linalg.solve_triangular` with a two-dimensional right-hand
    side.

    Not a loop over the vector overload: with several right-hand sides the
    update between diagonal blocks is a matrix product, so it goes to
    MAX's `matmul` and the cubic term is a GEMM. That is the whole reason
    to have both spellings, and it is what `inverse` is built on.

    Parameters are the vector overload's. Device-resident throughout.

    Parameters:
        A: The `TensorLike` type of `a`, a square `n x n` floating-point
            matrix with static extents.
        B: The `TensorLike` type of `b`, an `n x k` matrix of `A.dtype`.
        upper: Read the upper triangle of `a` rather than the lower one --
            the stored triangle, whatever `trans` says, as SciPy's `lower`.
        unit: Treat the diagonal of `a` as all ones without reading it.
        trans: Solve against `a^T` instead of `a`, without transposing it;
            a stored lower `L` then solves `L^T x = b`, an upper system.
        gpu: Run the blocked substitution on the tensors' device rather
            than the host.
        block: The width of the diagonal blocks.

    Args:
        a: The `n x n` triangular coefficient matrix; the other triangle is
            ignored.
        b: The `n x k` right-hand side, copied and left unmodified.

    Returns:
        The `n x k` solution, on `a`'s device.

    Raises:
        If a device allocation, copy or kernel launch fails; a zero on the
        diagonal does not raise and yields non-finite entries instead.
    """
    # `upper` names the stored triangle, as SciPy's `lower` does; the
    # substitution below takes the triangle it solves, which `trans` flips.
    return _solve_triangular_matrix[
        upper=(upper != trans), unit=unit, trans=trans, gpu=gpu, block=block
    ](a, b)


def _solve_triangular_matrix[
    A: TensorLike,
    B: TensorLike,
    upper: Bool = False,
    unit: Bool = False,
    trans: Bool = False,
    gpu: Bool = False,
    block: Int = 16,
](a: A, b: B) raises -> Static[A.dtype, dim[A, 0], dim[B, 1]] where (
    A.dtype.is_floating_point()
    and A.LayoutType.rank == 2
    and A.LayoutType.all_dims_known
    and dim[A, 1] == dim[A, 0]
    and B.dtype == A.dtype
    and B.LayoutType.rank == 2
    and B.LayoutType.all_dims_known
    and dim[B, 0] == dim[A, 0]
):
    """Body of the public overload above, under a name a generic caller
    can pick without the prover having to refute the sibling overload."""
    comptime n = dim[A, 0]
    comptime rhs = dim[B, 1]
    var ctx = a.context()
    var x = Static[A.dtype, n, rhs](ctx)
    var xd: _Dense[A.dtype] = TileTensor(
        x.tile().ptr_at_offset(Coord(0, 0)), row_major(Coord(n, rhs))
    )
    pack_block[target=_target[gpu]()](
        _mut_view_as[A.dtype](b), xd, 0, 0, n, rhs, ctx
    )
    _trsm[upper=upper, unit=unit, trans=trans, gpu=gpu](
        _mut_view(a), xd, n, rhs, block, ctx
    )
    return x^
