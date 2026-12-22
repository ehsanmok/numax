"""LU factorization, pivoted and not, and the determinant.
`scipy.linalg`'s `lu`/`lu_factor`/`lu_solve` and `det`.

MAX ships no LU at any size, so everything here is numax's.

**The `Tensor` tier**, which is `LU` and the `lu_factor` that
returns it. `numax.linalg.lu` has the other two of the three forms
this operation takes, and the reason there are three is that pivoting is a
branch on data: `lu` there is tier 1 and unpivoted, so it runs at any
conformer inside a GPU thread and fails on a matrix with a zero pivot even
when that matrix is well conditioned; `PivotedLU` there pivots and gives
that up, being `Plain[dtype, 1]` at width 1 because a SIMD `T` holds
several matrices whose lanes would want different pivot orders.

`LU` pivots too and is blocked and device-resident: the factors and the pivot vector stay in
device memory, the panel and the two substitutions are `panel.mojo`
kernels, and the trailing `L21 @ U12` update is fused into
`linalg.matmul`'s epilogue.

`LU` carries `gpu` in its type, so a factorization built on the
accelerator cannot be solved against by host code -- the mismatch is a
compile error rather than a device-pointer read.

Both factorization objects -- this one and `PivotedLU` -- carry the solves
that reuse them, which is the point of returning a factorization rather
than a solution: one factorization, several right-hand sides.

Rank deficiency is not detected at any tier. A singular matrix factors to a
zero pivot; `cond` on the original matrix is the check.
"""

from numax.core._repr import write_struct
from layout import Coord, TileTensor, coord_to_index_list
from layout.layout import row_major
from numax.core._drive import _max_matmul
from numax.core._drive import elementwise
from max.gpu.host import DeviceContext
from std.math import log as _log
from std.sys.info import align_of
from std.utils import IndexList

from ..core.tensorlike import TensorLike, TensorView, dim, is_row_major
from ..core.tensor import (
    Dynamic,
    Static,
    _dyn_shape,
    _same_order,
    copy,
    zeros,
    zeros_dyn,
)

from .blas import _target
from .common import _mut_view, _mut_view_as, _Dense, _vector_aligned
from .panel import (
    _PANEL_THREADS,
    getrf2,
    getrf_panel,
    laswp,
    laswp_matrix,
    pack_block,
    pack_vector,
    trsm_left_lower_unit,
)
from .triangular import _trsm, _trsv
from std.collections import Array
from ..core.numeric import FloatLike
from ._array.lu import det as _array_det
from ._array.lu import lu as _array_lu
from ._array.lu import PivotedLU
from ._array.lu import lu_factor as _array_lu_factor
from ._array.lu import slogdet as _array_slogdet


struct LU[dtype: DType, n: Int, gpu: Bool = False](
    Movable, Writable where dtype.is_floating_point()
):
    """**Tier 2.** A blocked `LU` factorization of a `Tensor`, with partial
    pivoting, and the solves that reuse it.

    The `Tensor` counterpart of `PivotedLU`, and separate from it for the
    same reason `matmul` has two overloads: this one is `dtype`-monomorphic
    and its matrix has its own storage, that one is `FloatLike`-generic and
    its matrix lives in registers.

    MAX has no LU, so the factorization is numax's -- but blocked, so its
    cubic term is a matrix product and goes to MAX's `matmul`. Each step
    factors a `block`-wide panel with partial pivoting, solves the block
    row to its right, and subtracts `L21 @ U12` from what remains.

    Pivoting is why this is host-side and cannot be tier 1: choosing a row
    by the magnitude of a value is a branch on data. It is also what makes
    it correct where the unpivoted `lu` is not -- the exchange matrix
    `[[0, 1], [1, 0]]` has a zero leading pivot and factors fine here.

    Rank deficiency is still not reported: a singular matrix factors to a
    zero pivot and `solve` divides by it, so the result is not finite
    rather than being flagged. `cond` on the original matrix is the check.
    """

    var factored: Static[Self.dtype, Self.n, Self.n]
    """`L` below the diagonal (its own diagonal an implicit `1`) and `U` on
    and above it, row-major, packed the way `PivotedLU` packs them.

    A `Tensor`, on whichever device the factorization ran on, and it never
    leaves it. An earlier version kept this as a host `List` on the
    argument that a substitution walks elements in an order fixed by the
    previous one -- true of an element, false of a *block*: `solve` is
    blocked exactly the way the factorization is, so the sequential part
    is one `block x block` system per step and the `O(n^2)` between them
    is parallel.
    """

    var pivots: Static[DType.int32, Self.n]
    """`pivots[j]` is the row column `j` interchanged with, LAPACK's `ipiv`
    convention.

    On the device beside `factored`, because `solve` applies these to the
    right-hand side there. Composed in order rather than resolved into a
    permutation vector, which is what lets `laswp` replay them with one
    pass and no allocation.
    """

    var sign: Int
    """`+1` or `-1`, the parity of the row swaps; `det`'s sign.

    A host `Int`, computed once from `pivots` when the factorization
    finishes: it is one number, and reading it off the device per `det`
    call would cost a synchronization for a parity.
    """

    def __init__(
        out self,
        var factored: Static[Self.dtype, Self.n, Self.n],
        var pivots: Static[DType.int32, Self.n],
        sign: Int,
    ):
        """Wraps a finished factorization; `lu_factor` is what builds one.

        Args:
            factored: The packed `n x n` `L`/`U` factor.
            pivots: The `n` LAPACK-style row interchanges.
            sign: The swap parity, `+1` or `-1`.
        """
        self.factored = factored^
        self.pivots = pivots^
        self.sign = sign

    def to_tensor_factored(
        mut self, ctx: DeviceContext.Optional = DeviceContext.NoneValue
    ) raises -> Static[Self.dtype, Self.n, Self.n]:
        """The packed `L`/`U` as a tensor, for inspection or reuse.

        A copy, so the caller cannot invalidate this factorization by
        writing through it. `ctx` is accepted for signature compatibility
        and ignored -- the copy stays on the factorization's own device.

        Args:
            ctx: Ignored; accepted for signature compatibility.

        Returns:
            A copy of the packed `n x n` `L`/`U` factor, on the factorization's
            device.

        Raises:
            If the copy's allocation or launch fails.
        """
        var out = Static[Self.dtype, Self.n, Self.n](self.factored.context())
        pack_block[target=_target[Self.gpu]()](
            self.factored.tile(),
            out.tile(),
            0,
            0,
            Self.n,
            Self.n,
            self.factored.context(),
        )
        self.factored.context().synchronize()
        return out^

    def solve[
        T: TensorLike,
        block: Int = 16 if Self.gpu else 32,
    ](mut self, b: T) raises -> Static[Self.dtype, Self.n] where (
        Self.dtype.is_floating_point()
        and T.dtype == Self.dtype
        and T.LayoutType.rank == 1
        and T.LayoutType.all_dims_known
        and dim[T, 0] == Self.n
    ):
        """`x` with `A @ x == b`, reusing this factorization.

        `scipy.linalg.lu_solve`. Three steps, all on the factorization's
        own device: replay the interchanges onto `b` with `laswp`,
        forward-substitute through `L` (unit diagonal, so no division),
        back-substitute through `U`.

        Blocked like the factorization, so "a substitution is sequential"
        is true only of the `block x block` diagonal system each step
        solves; the `O(n^2)` update between them is one row per thread. The
        factor stays where the factorization left it, which is the point of
        `lu_factor` returning this object rather than a matrix.

        Parameters:
            T: The `TensorLike` type of `b`, a length-`n` vector with the
                factorization's dtype.
            block: Width of the diagonal blocks the substitutions step by.

        Args:
            b: The right-hand side, length `n`, on the factorization's device.

        Returns:
            The solution `x`, length `n`, on the factorization's device; not
            finite when `A` is singular.

        Raises:
            If a device allocation, copy or kernel launch fails; a singular
            matrix is not reported.
        """
        return self._solve_vector[block=block](b)

    def _solve_vector[
        T: TensorLike,
        block: Int = 16 if Self.gpu else 32,
    ](mut self, b: T) raises -> Static[Self.dtype, Self.n] where (
        Self.dtype.is_floating_point()
        and T.dtype == Self.dtype
        and T.LayoutType.rank == 1
        and T.LayoutType.all_dims_known
        and dim[T, 0] == Self.n
    ):
        """Body of the public overload above, under a name a generic caller
        can pick without the prover having to refute the sibling overload."""
        var ctx = self.factored.context()
        var x = Static[Self.dtype, Self.n](ctx)
        var fv = self.factored.tile()
        var xv = x.tile()
        var pv = self.pivots.tile()

        pack_vector[target=_target[Self.gpu]()](
            _mut_view_as[Self.dtype](b), xv, 0, Self.n, ctx
        )

        comptime if Self.gpu:
            rebind_var[DeviceContext[]](ctx).enqueue_function[
                laswp[
                    Self.dtype,
                    XLayout=type_of(xv).LayoutType,
                    PLayout=type_of(pv).LayoutType,
                    gpu=True,
                ]
            ](xv, pv, Int32(Self.n), grid_dim=1, block_dim=1)
        else:
            laswp(xv, pv, Int32(Self.n))

        _trsv[
            Self.dtype,
            type_of(fv).LayoutType,
            type_of(xv).LayoutType,
            upper=False,
            unit=True,
            gpu=Self.gpu,
        ](fv, xv, Self.n, block, ctx)
        _trsv[
            Self.dtype,
            type_of(fv).LayoutType,
            type_of(xv).LayoutType,
            upper=True,
            unit=False,
            gpu=Self.gpu,
        ](fv, xv, Self.n, block, ctx)

        ctx.synchronize()
        return x^

    def solve[
        T: TensorLike,
        block: Int = 16 if Self.gpu else 32,
    ](mut self, b: T) raises -> Static[Self.dtype, Self.n, dim[T, 1]] where (
        Self.dtype.is_floating_point()
        and T.dtype == Self.dtype
        and T.LayoutType.rank == 2
        and T.LayoutType.all_dims_known
        and dim[T, 0] == Self.n
    ):
        """`X` with `A @ X == B`, for a matrix `B`, reusing this
        factorization. `scipy.linalg.lu_solve` with a two-dimensional
        right-hand side.

        The same three steps as the vector overload, each in its matrix
        form: `laswp_matrix` replays the interchanges down every column at
        once, and the two substitutions are `_trsm`, so the update between
        diagonal blocks is a matrix product and goes to MAX's `matmul`.
        That is why this is not a loop over the vector overload -- the
        loop would do `rhs` times the `O(n^2)` of a `gemv` and never reach
        a GEMM.

        `inverse` is this with `B` the identity.

        Parameters:
            T: The `TensorLike` type of `b`, an `n x k` matrix with the
                factorization's dtype.
            block: Width of the diagonal blocks the substitutions step by.

        Args:
            b: The `n x k` right-hand sides, one per column, on the
                factorization's device.

        Returns:
            The `n x k` solution `X`, on the factorization's device; not finite
            when `A` is singular.

        Raises:
            If a device allocation, copy or kernel launch fails; a singular
            matrix is not reported.
        """
        return self._solve_matrix[block=block](b)

    def _solve_matrix[
        T: TensorLike,
        block: Int = 16 if Self.gpu else 32,
    ](mut self, b: T) raises -> Static[Self.dtype, Self.n, dim[T, 1]] where (
        Self.dtype.is_floating_point()
        and T.dtype == Self.dtype
        and T.LayoutType.rank == 2
        and T.LayoutType.all_dims_known
        and dim[T, 0] == Self.n
    ):
        """Body of the public overload above, under a name a generic caller
        can pick without the prover having to refute the sibling overload."""
        comptime rhs = dim[T, 1]
        var ctx = self.factored.context()
        var x = Static[Self.dtype, Self.n, rhs](ctx)
        var fv = self.factored.tile()
        var pv = self.pivots.tile()
        var xd: _Dense[Self.dtype] = TileTensor(
            x.tile().ptr_at_offset(Coord(0, 0)),
            row_major(Coord(Self.n, rhs)),
        )

        pack_block[target=_target[Self.gpu]()](
            _mut_view_as[Self.dtype](b), xd, 0, 0, Self.n, rhs, ctx
        )
        laswp_matrix[target=_target[Self.gpu]()](xd, pv, Self.n, rhs, ctx)

        _trsm[upper=False, unit=True, gpu=Self.gpu](
            fv, xd, Self.n, rhs, block, ctx
        )
        _trsm[upper=True, unit=False, gpu=Self.gpu](
            fv, xd, Self.n, rhs, block, ctx
        )

        ctx.synchronize()
        return x^

    def _diagonal(
        mut self,
    ) raises -> List[Scalar[Self.dtype]] where Self.dtype.is_floating_point():
        """`U`'s diagonal, on the host.

        Gathered on the device into an `n`-vector and read back, so the
        transfer is `O(n)` rather than the `O(n^2)` a copy of the whole
        factor would cost. Both `det` and `slogdet` want exactly this and
        differ only in what they do with it.
        """
        var ctx = self.factored.context()
        var diagonal = Static[Self.dtype, Self.n](ctx)
        var fv = self.factored.tile()
        var dv = diagonal.tile()

        @always_inline
        def gather[w: Int, alignment: Int = 1](coord: Coord) {var fv, var dv}:
            var i = coord[0]
            dv.store[1](Coord(i), fv[Coord(i, i)])

        elementwise[simd_width=1, target=_target[Self.gpu]()](
            gather, Coord(Self.n), ctx
        )
        ctx.synchronize()
        return diagonal.to_host()

    def det(
        mut self,
    ) raises -> Scalar[Self.dtype] where Self.dtype.is_floating_point():
        """`det(A)`: the product of `U`'s diagonal, times the swap parity.

        The diagonal is gathered on the device into an `n`-vector and only
        that is read back, so the cost is `O(n)` of transfer rather than
        the `O(n^2)` a copy of the factor would be. The product itself is
        `n` multiplications and stays on the host, where an overflow is at
        least visible.

        Returns:
            The determinant of the factored matrix, `0` when it is singular.

        Raises:
            If the diagonal gather or its copy back to the host fails.
        """
        var values = self._diagonal()
        var product = Scalar[Self.dtype](self.sign)
        for i in range(Self.n):
            product *= values[i]
        return product

    def slogdet(
        mut self,
    ) raises -> Tuple[
        Scalar[Self.dtype], Scalar[Self.dtype]
    ] where Self.dtype.is_floating_point():
        """`(sign, ln|det(A)|)`. `numpy.linalg.slogdet`.

        The reason to have this beside `det` rather than instead of it:
        `det` multiplies `n` diagonal entries together, and for a matrix of
        any size that product overflows or underflows long before the
        answer is uninteresting -- a `200 x 200` matrix whose diagonal
        averages 10 has a determinant around `1e200`, and one averaging
        `0.1` underflows to zero. Summing logarithms cannot do either, so
        this is the form to use whenever `n` is more than a few dozen and
        the magnitude is not known in advance.

        `sign` is `+1`, `-1`, or `0` when the matrix is singular, in which
        case the logarithm is `-inf` -- NumPy's convention exactly. A zero
        on the diagonal is the singular case and is tested for rather than
        passed to `log`.

        Shares `det`'s gather: the diagonal comes back as an `n`-vector, so
        the transfer is `O(n)` and not a copy of the factor.

        Returns:
            The pair `(sign, ln|det(A)|)`; `(0, -inf)` when the matrix is
            singular.

        Raises:
            If the diagonal gather or its copy back to the host fails.
        """
        var values = self._diagonal()
        var sign = Scalar[Self.dtype](self.sign)
        var total = Scalar[Self.dtype](0)
        for i in range(Self.n):
            var entry = values[i]
            if entry == 0:
                # `ln(0)` is the answer, and spelling it that way avoids
                # `Float64("-inf")`, which parses a string and so raises.
                return (
                    Scalar[Self.dtype](0),
                    Scalar[Self.dtype](_log(Float64(0))),
                )
            if entry < 0:
                sign = -sign
            total += _log(abs(entry))
        return (sign, total)

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


def lu_factor[
    T: TensorLike,
    gpu: Bool = False,
    block: Int = 16 if gpu else 32,
    base: Int = 16,
](a: T) raises -> LU[T.dtype, dim[T, 0], gpu] where (
    T.dtype.is_floating_point()
    and T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
    and dim[T, 1] == dim[T, 0]
):
    """**Tier 2.** Factor `a` into `P @ L @ U`, blocked.
    `scipy.linalg.lu_factor`.

    Right-looking and blocked: factor a `block`-wide panel with partial
    pivoting, solve the block row to its right against `L11`, then subtract
    `L21 @ U12` from the trailing submatrix. That subtraction is the cubic
    term and it is a matrix product, so it is MAX's `matmul`; the panel and
    the block-row solve are `O(n * block^2)`.

    Row interchanges are applied across the full width of the matrix as
    they are chosen, rather than being recorded and replayed over the
    columns outside the panel afterwards. Same result, one less pass.

    See `LU` for what pivoting costs and what it buys, and
    `cholesky` for the same blocking on a symmetric matrix, where pivoting
    is unnecessary. The `Array[T, n*n]` sibling `lu_factor` is the one to
    call at a conformer other than a raw `T.dtype`.

    **Nothing leaves the device.** As in `cholesky`, the matrix crosses to
    the host once on the way in and once on the way out: the panel is a
    `numax.linalg.panel` kernel addressing the matrix in place, the block
    row is an `elementwise` solve, and the trailing update's result goes
    back into the strided trailing block through `matmul`'s epilogue. Only
    the GEMM's two operands are packed dense, because MAX's `matmul`
    ignores their row stride.

    The cost is a `n x n` workspace MAX writes the GEMM into that nothing
    reads -- `matmul` stores to `c` whether an epilogue is given or not --
    plus an `n x block` and a `block x n` for the operands.

    **Ceiling.** `getrf_panel` runs on one thread block: its panel is the
    full remaining height, so it is `O(n^2 * block / 2)` of work on a
    single SM while the rest of the accelerator waits. `cholesky` has no
    equivalent because its panel is only `block x block`. The upgrade is a
    recursive panel (LAPACK's `getrf2`); its docstring in `panel.mojo` has
    the detail.

    **The panel is recursive.** `getrf2` in `numax.linalg.panel` splits the
    panel's columns until a half is `base` wide, turning the left half's
    effect on the right half into `linalg.matmul` at every level. That
    matters here because the panel was 57.9% of this factorization when
    profiled at `n = 1024`, `block = 32`, and it is the one phase that runs
    on a single thread on the host.

    It is worth less than the old note promised, and the honest numbers are
    these. On an Apple M3 Pro at `float32`, `block = 32`, alternating runs
    against the non-recursive panel: at `n = 1024`, 83.7 GFLOP/s mean
    against 77.6, and at `n = 2048`, 132.1 against 117.4. So roughly 8-13%
    on the mean, and the ranges at `n = 1024` overlap, so by this repo's
    usual bar that is not a confirmed win. What is unambiguous is the
    spread: the recursive panel held 130.7-133.2 at `n = 2048` where the
    single-block one ranged 108.2-135.3 over the same three samples.

    The 6-12x that `docs/performance.md` once projected for this was a
    cuSOLVER comparison on a GPU, where a single-block panel wastes a whole
    device. On a twelve-core host the single-block panel was never that far
    off, and most of what looked like panel cost turned out to be
    `elementwise` not threading the panel *solve* -- a different routine,
    fixed separately, and worth far more.

    `base` is a parameter because the recursion is launch-neutral by
    construction -- `n / base` leaves against `n / block` panels -- so
    `base == block` recovers the non-recursive algorithm exactly, and is the
    control every measurement above is against.

    That ceiling is why `block` stays smaller here than in `cholesky`: the
    panel term is linear in `block` and this panel is the expensive one, so
    the optimum sits lower. `24` on the host, `16` on a device, both
    measured (`bench/bench_linalg.mojo` sweeps `block`).

    Profiled at `n = 1024`, `block = 16`, `float32` on an Apple M3 Pro, the
    split is `getrf_panel` 42%, this trsm 21%, `matmul` 35%, packing 2% --
    so unlike `cholesky`, where the panel is 1.3% and the claim was simply
    wrong, the panel really is the largest single term here.

    The host default moved from `16` to `24` when `pack_block` started
    copying at the SIMD width, which cheapened the per-step overhead a
    wider block pays. Mean GFLOP/s over three runs:

        n      block=16   block=24   block=32
        128       10.2       10.1        9.5
        256       23.7       22.6       20.4
        512       32.2       35.9       38.9
        1024      64.7       70.0       70.2

    `24` is never worse than 5% and up to 11% better; `32` is better again
    from `n = 512` up and 14% worse at `256`, so a caller factoring large
    matrices should pass it. On Metal the sweep is flat to within noise
    (4.6-4.8 GFLOP/s at `n = 512`, 16.1-18.6 at `1024`), so `16` stands
    there rather than being tuned to a difference that is not there.

    Parameters:
        T: The `TensorLike` type of `a`, a square floating-point matrix.
        gpu: Whether the panel, block-row solve and trailing GEMM run as
            kernels on `a`'s accelerator; carried into the returned `LU`.
        block: Width of each panel.
        base: Column width at which the recursive panel `getrf2` stops
            splitting.

    Args:
        a: The `n x n` matrix to factor.

    Returns:
        The `LU` holding the packed factors, the pivots and the swap parity,
        on `a`'s device.

    Raises:
        If a device allocation, copy or kernel launch fails; a singular
        matrix is not reported.
    """
    comptime n = dim[T, 0]
    var ctx = a.context()
    var work = Static[T.dtype, n, n](ctx)
    var pivots = zeros[DType.int32, n + _PANEL_THREADS](ctx)
    var info = zeros[DType.int32, 1](ctx)
    # `L21` and `U12` made dense for the GEMM, and the GEMM's own output,
    # which nothing reads. All three are allocated once.
    var left_operand = zeros_dyn[T.dtype, 2](n, block, ctx=ctx)
    var right_operand = zeros_dyn[T.dtype, 2](block, n, ctx=ctx)
    var scratch = zeros_dyn[T.dtype, 2](n, n, ctx=ctx)

    var wv = work.tile()
    var pv = pivots.tile()
    var iv = info.tile()
    var lv = left_operand.tile()
    var rv = right_operand.tile()
    var sv = scratch.tile()

    pack_block[target=_target[gpu]()](_mut_view(a), wv, 0, 0, n, n, ctx)

    var k = 0
    while k < n:
        var nb = min(block, n - k)

        var panel_left: _Dense[T.dtype] = TileTensor(
            lv.ptr_at_offset(Coord(0, 0)), row_major(Coord(n, block))
        )
        var panel_right: _Dense[T.dtype] = TileTensor(
            rv.ptr_at_offset(Coord(0, 0)), row_major(Coord(block, n))
        )
        var panel_product: _Dense[T.dtype] = TileTensor(
            sv.ptr_at_offset(Coord(0, 0)), row_major(Coord(n, n))
        )
        getrf2[
            ALayout=type_of(wv).LayoutType,
            PLayout=type_of(pv).LayoutType,
            ILayout=type_of(iv).LayoutType,
            gpu=gpu,
        ](
            wv,
            pv,
            iv,
            panel_left,
            panel_right,
            panel_product,
            k,
            nb,
            n,
            base,
            ctx,
        )

        trsm_left_lower_unit[target=_target[gpu]()](wv, k, nb, n, ctx)

        var m = n - k - nb
        if m > 0:
            var base = k + nb

            var left: _Dense[T.dtype] = TileTensor(
                lv.ptr_at_offset(Coord(0, 0)), row_major(Coord(m, nb))
            )
            var right: _Dense[T.dtype] = TileTensor(
                rv.ptr_at_offset(Coord(0, 0)), row_major(Coord(nb, m))
            )
            pack_block[target=_target[gpu]()](wv, left, base, k, m, nb, ctx)
            pack_block[target=_target[gpu]()](wv, right, k, base, nb, m, ctx)

            var product: _Dense[T.dtype] = TileTensor(
                sv.ptr_at_offset(Coord(0, 0)), row_major(Coord(m, m))
            )

            @always_inline
            def subtract[
                _dtype: DType,
                width: SIMDLength,
                *,
                alignment: Int = align_of[SIMD[_dtype, width]](),
            ](idx: Coord, value: SIMD[_dtype, width]) {
                var wv, var base
            } -> None:
                var at = Coord(base + Int(idx[0]), base + Int(idx[1]))
                if _vector_aligned[_dtype, width](
                    Int(wv.unsafe_ptr()), Int(wv.layout.stride[0]().value()), at
                ):
                    wv.store[width](
                        at,
                        wv.load[width](at)
                        - rebind[SIMD[T.dtype, width]](value),
                    )
                else:
                    wv.store[width, alignment=align_of[Scalar[_dtype]]()](
                        at,
                        wv.load[width, alignment=align_of[Scalar[_dtype]]()](at)
                        - rebind[SIMD[T.dtype, width]](value),
                    )

            _max_matmul[target=_target[gpu]()](
                product, left, right, subtract, ctx
            )

        k += nb

    ctx.synchronize()

    # `tile()` erases the origin, so none of these is kept alive by its
    # view and destruction is ASAP. See `numax.linalg.qr`.
    _ = info^
    _ = left_operand^
    _ = right_operand^
    _ = scratch^

    # The interchange list is `n` int32s, so reading it back to count the
    # parity is `O(n)` of transfer against the factorization's `O(n^3)`.
    # `pivots` is over-allocated by `_PANEL_THREADS` because
    # `getrf_panel`'s single block parks its candidates in the tail; only
    # the head travels with the factorization.
    var recorded = pivots.to_host()
    var sign = 1
    var trimmed = zeros[DType.int32, n](ctx)
    var head = List[Scalar[DType.int32]](capacity=n)
    for j in range(n):
        head.append(recorded[j])
        if Int(recorded[j]) != j:
            sign = -sign
    trimmed.copy_from_host(head^)

    return LU[T.dtype, n, gpu](work^, trimmed^, sign)


def slogdet[
    T: TensorLike,
    gpu: Bool = False,
    block: Int = 16 if gpu else 32,
](a: T) raises -> Tuple[Scalar[T.dtype], Scalar[T.dtype]] where (
    T.dtype.is_floating_point()
    and T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
    and dim[T, 1] == dim[T, 0]
):
    """`(sign, ln|det(a)|)`. `numpy.linalg.slogdet`.

    The one-shot form: factors `a` and reads the pair off, exactly as `det`
    below does for the determinant itself. Hold the `LU` and call
    `.slogdet()` on it when both this and a solve are wanted from one
    factorization.

    Prefer this to `det` for anything but a small matrix. `det` forms the
    product of `n` diagonal entries, which overflows or underflows for
    perfectly ordinary matrices well before the answer stops being useful;
    a sum of logarithms cannot. `LU.slogdet` carries the full
    reasoning and the singular-matrix convention.

    Parameters:
        T: The `TensorLike` type of `a`, a square floating-point matrix.
        gpu: Whether the factorization runs as kernels on `a`'s accelerator
            rather than on the host.
        block: Panel width of the blocked `lu_factor`.

    Args:
        a: The `n x n` matrix.

    Returns:
        The pair `(sign, ln|det(a)|)`; `(0, -inf)` when `a` is singular.

    Raises:
        If a device allocation, copy or kernel launch fails.
    """
    comptime n = dim[T, 0]
    var factored = lu_factor[gpu=gpu, block=block](a)
    return factored.slogdet()


def det[
    T: TensorLike,
    gpu: Bool = False,
    block: Int = 16 if gpu else 32,
](a: T) raises -> Scalar[T.dtype] where (
    T.dtype.is_floating_point()
    and T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
    and dim[T, 1] == dim[T, 0]
):
    """**Tier 2.** The determinant, pivoted. `scipy.linalg.det`.

    `lu_factor` and `LU.det`, thrown away afterwards. Reach for the
    factorization directly if the determinant is not the only thing wanted
    from it -- `LU` carries `solve` too, and this spelling discards
    a cubic-cost object to return one number.

    Pivoted, unlike the `Array[T, n*n]` sibling, so the swap parity is
    folded into the sign and a matrix with a zero leading entry is fine.

    Parameters:
        T: The `TensorLike` type of `a`, a square floating-point matrix.
        gpu: Whether the factorization runs as kernels on `a`'s accelerator
            rather than on the host.
        block: Panel width of the blocked `lu_factor`.

    Args:
        a: The `n x n` matrix.

    Returns:
        The determinant of `a`, `0` when it is singular.

    Raises:
        If a device allocation, copy or kernel launch fails.
    """
    comptime n = dim[T, 0]
    var factorization = lu_factor[gpu=gpu, block=block](a)
    return factorization.det()


def det[T: FloatLike, n: Int](a: Array[T, n * n]) -> T:
    """The `Array`-tier overload: one problem in registers, generic over
    the `FloatLike` conformer. The algorithm and its bound are documented
    at `numax.linalg._array.lu.det`.

    Parameters:
        T: The `FloatLike` conformer of the entries.
        n: The matrix order.

    Args:
        a: The `n x n` matrix, row-major.

    Returns:
        The determinant of `a`, from an unpivoted LU.
    """
    return _array_det[T=T, n=n](a)


def lu_factor[
    dtype: DType, n: Int
](a: Array[Scalar[dtype], n * n]) -> PivotedLU[
    dtype, n
] where dtype.is_floating_point():
    """The `Array`-tier overload: one problem in registers. The algorithm and
    its bound are documented at `numax.linalg._array.lu.lu_factor`.

    Parameters:
        dtype: The floating-point element type.
        n: The matrix order.

    Args:
        a: The `n x n` matrix, row-major, of `Scalar[dtype]`.

    Returns:
        The partially pivoted factorization, as a `PivotedLU`.
    """
    return _array_lu_factor[dtype=dtype, n=n](a)


def slogdet[
    dtype: DType, n: Int
](a: Array[Scalar[dtype], n * n]) -> Tuple[
    Scalar[dtype], Scalar[dtype]
] where dtype.is_floating_point():
    """The `Array`-tier overload: one problem in registers. The algorithm and
    its bound are documented at `numax.linalg._array.lu.slogdet`.

    Parameters:
        dtype: The floating-point element type.
        n: The matrix order.

    Args:
        a: The `n x n` matrix, row-major, of `Scalar[dtype]`.

    Returns:
        The pair `(sign, ln|det(a)|)`, from a pivoted LU.
    """
    return _array_slogdet[dtype=dtype, n=n](a)


struct PLU[dtype: DType, n: Int](
    Movable, Writable where dtype.is_floating_point()
):
    """What `lu` returns: the three factors of `A = P @ L @ U`, SciPy's
    `(p, l, u)`, each an `n x n` tensor on the input's device."""

    var p: Static[Self.dtype, Self.n, Self.n]
    """The permutation matrix, with `A = P @ L @ U`."""
    var l: Static[Self.dtype, Self.n, Self.n]
    """The unit lower-triangular factor."""
    var u: Static[Self.dtype, Self.n, Self.n]
    """The upper-triangular factor."""

    def __init__(
        out self,
        var p: Static[Self.dtype, Self.n, Self.n],
        var l: Static[Self.dtype, Self.n, Self.n],
        var u: Static[Self.dtype, Self.n, Self.n],
    ):
        """Build from the three factors.

        Args:
            p: The permutation matrix.
            l: The unit lower-triangular factor.
            u: The upper-triangular factor.
        """
        self.p = p^
        self.l = l^
        self.u = u^

    def unpack(
        deinit self,
    ) -> Tuple[
        Static[Self.dtype, Self.n, Self.n],
        Static[Self.dtype, Self.n, Self.n],
        Static[Self.dtype, Self.n, Self.n],
    ]:
        """Unpack into a move-only `(P, L, U)` tuple (`var p, l, u = lu(a).unpack()`).
        """
        return (self.p^, self.l^, self.u^)

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


def lu[
    T: TensorLike,
    gpu: Bool = False,
    block: Int = 16 if gpu else 32,
](a: T) raises -> PLU[T.dtype, dim[T, 0]] where (
    T.dtype.is_floating_point()
    and T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
    and dim[T, 1] == dim[T, 0]
):
    """**Tier 2.** The pivoted LU factorization as three matrices, `A = P @
    L @ U`. `scipy.linalg.lu(a)`.

    `lu_factor`, then its packed factor and row interchanges unpacked on
    the device: one launch splits the packed matrix into `L` (unit
    diagonal) and `U`, a one-lane launch replays the `n` interchanges into
    a permutation vector -- sequential, and `O(n)` -- and one more writes
    `P` from it. `lu_factor` and `LU` stay the spelling to reach for when
    the point is to solve: they keep the factors packed and the pivots
    unresolved, which is what their `solve` wants.

    Parameters:
        T: The tensor type of `a`, square, with extents known at compile time.
        gpu: Whether to factor and unpack on `a`'s device.
        block: The panel width, as `lu_factor`'s.

    Args:
        a: The square matrix to factor.

    Returns:
        A `PLU` with `p`, `l` and `u`.

    Raises:
        If a device allocation, copy or kernel launch fails.
    """
    comptime n = dim[T, 0]
    comptime dtype = T.dtype
    var factorization = lu_factor[gpu=gpu, block=block](a)
    var ctx = factorization.factored.context()
    var p = Static[dtype, n, n](ctx)
    var l = Static[dtype, n, n](ctx)
    var u = Static[dtype, n, n](ctx)
    var perm = Static[DType.int32, n](ctx)
    var fv = factorization.factored.tile()
    var pivv = factorization.pivots.tile()
    var pv = p.tile()
    var lv = l.tile()
    var uv = u.tile()
    var permv = perm.tile()

    @always_inline
    def split[
        w: Int, alignment: Int = 1
    ](coord: Coord) {var fv, var lv, var uv}:
        var at = coord_to_index_list(coord)
        var i = at[0]
        var j = at[1]
        var value = fv[Coord(i, j)]
        var zero = Scalar[dtype](0)
        if i > j:
            lv.store[1](Coord(i, j), value)
            uv.store[1](Coord(i, j), zero)
        else:
            lv.store[1](Coord(i, j), Scalar[dtype](1) if i == j else zero)
            uv.store[1](Coord(i, j), value)

    elementwise[simd_width=1, target=_target[gpu]()](split, Coord(n, n), ctx)

    # `perm[i]` is the row of `A` that row `i` of `L @ U` came from: the
    # interchanges replayed in order on the identity permutation.
    @always_inline
    def replay[w: Int, alignment: Int = 1](coord: Coord) {var pivv, var permv}:
        for i in range(n):
            permv.store[1](Coord(i), Int32(i))
        for j in range(n):
            var k = Int(pivv[Coord(j)])
            var held = permv[Coord(j)]
            permv.store[1](Coord(j), permv[Coord(k)])
            permv.store[1](Coord(k), held)

    elementwise[simd_width=1, target=_target[gpu]()](replay, Coord(1), ctx)

    # `A = P L U` with `(L U)[i] = A[perm[i]]`, so `P[perm[i], i] = 1`.
    @always_inline
    def scatter[w: Int, alignment: Int = 1](coord: Coord) {var permv, var pv}:
        var at = coord_to_index_list(coord)
        var r = at[0]
        var c = at[1]
        pv.store[1](
            Coord(r, c),
            Scalar[dtype](1) if Int(permv[Coord(c)]) == r else Scalar[dtype](0),
        )

    elementwise[simd_width=1, target=_target[gpu]()](scatter, Coord(n, n), ctx)
    ctx.synchronize()
    _ = factorization^
    _ = perm^
    return PLU[dtype, n](p^, l^, u^)


def lu[T: FloatLike, n: Int](a: Array[T, n * n]) -> Array[T, n * n]:
    """The `Array`-tier overload: one problem in registers, generic over
    the `FloatLike` conformer, and unpivoted, packed -- a different result
    from the `Tensor` tier's `P, L, U`, documented at
    `numax.linalg._array.lu.lu`.

    Parameters:
        T: The `FloatLike` conformer of the entries.
        n: The matrix order.

    Args:
        a: The `n x n` matrix, row-major.

    Returns:
        `L` below the diagonal (unit diagonal implicit) and `U` on and
        above it, packed.
    """
    return _array_lu[T=T, n=n](a)


struct DynamicLU[dtype: DType, gpu: Bool](
    Movable, Writable where dtype.is_floating_point()
):
    """A pivoted LU of a matrix whose order is a run-time value: `LU`'s
    storage and operations without the order in the type. `lu_factor`
    returns it for a `Dynamic` (or any run-time-shaped) square matrix, and
    a caller whose system size is data -- `numax.integrate.solve_bvp`'s
    collocation system, whose mesh grows -- factors through it.

    The same blocked factorization as `LU`: the `getrf2` panel, the
    block-row solve and the trailing update through `matmul`'s epilogue,
    whose kernels already take their extents at run time. `gpu` is in the
    type for the reason it is in `LU`'s.
    """

    var factored: Dynamic[Self.dtype, 2]
    """The packed `n x n` `L`/`U` factor, on the device."""
    var pivots: Dynamic[DType.int32, 1]
    """LAPACK-style row interchanges; the head `n` entries are meaningful."""
    var info: Dynamic[DType.int32, 1]
    """Nonzero when a pivot was exactly zero."""
    var n: Int
    """The order."""
    var sign: Int
    """`+1` or `-1`, the parity of the row swaps; `det`'s sign."""

    def __init__(
        out self,
        var factored: Dynamic[Self.dtype, 2],
        var pivots: Dynamic[DType.int32, 1],
        var info: Dynamic[DType.int32, 1],
        n: Int,
        sign: Int,
    ):
        """Wraps a finished factorization; `lu_factor` is what builds one.

        Args:
            factored: The packed `L`/`U` factor.
            pivots: The row interchanges.
            info: The zero-pivot flag.
            n: The order.
            sign: The swap parity.
        """
        self.factored = factored^
        self.pivots = pivots^
        self.info = info^
        self.n = n
        self.sign = sign

    def singular(mut self) raises -> Bool:
        """Whether a pivot was exactly zero; one scalar read back.

        Returns:
            `True` when the factored matrix is exactly singular.

        Raises:
            If the read-back fails.
        """
        return Int(self.info.to_host()[0]) != 0

    def solve[
        B: TensorLike
    ](mut self, b: B, block: Int = 16) raises -> Dynamic[Self.dtype, 1] where (
        Self.dtype.is_floating_point()
        and B.dtype == Self.dtype
        and B.LayoutType.rank == 1
    ):
        """`A^-1 b`: the interchanges, then the two blocked triangular
        solves, on the factorization's device. `scipy.linalg.lu_solve`.

        Parameters:
            B: The tensor type of `b`.

        Args:
            b: The length-`n` right-hand side.
            block: The substitutions' panel width.

        Returns:
            The length-`n` solution, on the factorization's device.

        Raises:
            If `b` is not `n` long, or a device operation fails.
        """
        if b.size() != self.n:
            raise Error(
                "lu_solve: b has ",
                b.size(),
                " entries for an order-",
                self.n,
                " factorization",
            )
        var x = rebind_var[Dynamic[Self.dtype, 1]](
            _same_order(b, row_major(_dyn_shape[1](self.n)))
        )
        var ctx = self.factored.context()
        var fv = self.factored.tile()
        var xv = x.tile()
        var pv = self.pivots.tile()
        comptime if Self.gpu:
            rebind_var[DeviceContext[]](ctx).enqueue_function[
                laswp[
                    Self.dtype,
                    XLayout=type_of(xv).LayoutType,
                    PLayout=type_of(pv).LayoutType,
                    gpu=True,
                ]
            ](xv, pv, Int32(self.n), grid_dim=1, block_dim=1)
        else:
            laswp(xv, pv, Int32(self.n))
        _trsv[
            Self.dtype,
            type_of(fv).LayoutType,
            type_of(xv).LayoutType,
            upper=False,
            unit=True,
            gpu=Self.gpu,
        ](fv, xv, self.n, block, ctx)
        _trsv[
            Self.dtype,
            type_of(fv).LayoutType,
            type_of(xv).LayoutType,
            upper=True,
            unit=False,
            gpu=Self.gpu,
        ](fv, xv, self.n, block, ctx)
        ctx.synchronize()
        return x^

    def _diagonal(
        mut self,
    ) raises -> List[Scalar[Self.dtype]] where Self.dtype.is_floating_point():
        """`U`'s diagonal on the host, gathered on the device first so the
        transfer is `O(n)`."""
        var ctx = self.factored.context()
        var diagonal = Dynamic[Self.dtype, 1](
            row_major(_dyn_shape[1](self.n)), ctx
        )
        var fp = (
            self.factored.tile().unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        )
        var dp = diagonal.tile().unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var n = self.n

        @always_inline
        def gather[
            w: Int, alignment: Int = 1
        ](coord: Coord) {var fp, var dp, var n}:
            var i = coord_to_index_list(coord)[0]
            dp[unsafe_offset=i] = fp[unsafe_offset=i * n + i]

        elementwise[simd_width=1, target=_target[Self.gpu]()](
            gather, Coord(self.n), ctx
        )
        ctx.synchronize()
        return diagonal.to_host()

    def det(
        mut self,
    ) raises -> Scalar[Self.dtype] where Self.dtype.is_floating_point():
        """`det(A)`: the product of `U`'s diagonal times the swap parity,
        as `LU.det`.

        Returns:
            The determinant, `0` when the matrix is singular.

        Raises:
            If the diagonal gather or its read-back fails.
        """
        var values = self._diagonal()
        var product = Scalar[Self.dtype](self.sign)
        for i in range(self.n):
            product *= values[i]
        return product

    def slogdet(
        mut self,
    ) raises -> Tuple[
        Scalar[Self.dtype], Scalar[Self.dtype]
    ] where Self.dtype.is_floating_point():
        """`(sign, ln|det(A)|)`, as `LU.slogdet`; `(0, -inf)` when the
        matrix is singular.

        Returns:
            The sign and the log-magnitude of the determinant.

        Raises:
            If the diagonal gather or its read-back fails.
        """
        var values = self._diagonal()
        var sign = Scalar[Self.dtype](self.sign)
        var total = Scalar[Self.dtype](0)
        for i in range(self.n):
            var entry = values[i]
            if entry == 0:
                return (
                    Scalar[Self.dtype](0),
                    Scalar[Self.dtype](_log(Float64(0))),
                )
            if entry < 0:
                sign = -sign
            total += _log(abs(entry))
        return (sign, total)

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


def _lu_factor_runtime[
    dtype: DType,
    gpu: Bool,
    block: Int = 16 if gpu else 32,
    base: Int = 16,
](a: Dynamic[dtype, 2]) raises -> DynamicLU[
    dtype, gpu
] where dtype.is_floating_point():
    """`lu_factor`'s blocked right-looking factorization -- the recursive
    `getrf2` panel, the block-row solve, the trailing update through
    `matmul`'s epilogue -- over a square matrix whose order is a run-time
    value. The same kernels, which already take their extents at run time;
    only the allocations are sized from `a` rather than from the type."""
    var n = a.dim[0]()
    var ctx = a.context()
    var work = copy(a)
    var pivots = zeros_dyn[DType.int32, 1](n + _PANEL_THREADS, ctx=ctx)
    var info = zeros_dyn[DType.int32, 1](1, ctx=ctx)
    var left_operand = zeros_dyn[dtype, 2](n, block, ctx=ctx)
    var right_operand = zeros_dyn[dtype, 2](block, n, ctx=ctx)
    var scratch = zeros_dyn[dtype, 2](n, n, ctx=ctx)

    var wv = work.tile()
    var pv = pivots.tile()
    var iv = info.tile()
    var lv = left_operand.tile()
    var rv = right_operand.tile()
    var sv = scratch.tile()

    var k = 0
    while k < n:
        var nb = min(block, n - k)
        var panel_left: _Dense[dtype] = TileTensor(
            lv.ptr_at_offset(Coord(0, 0)), row_major(Coord(n, block))
        )
        var panel_right: _Dense[dtype] = TileTensor(
            rv.ptr_at_offset(Coord(0, 0)), row_major(Coord(block, n))
        )
        var panel_product: _Dense[dtype] = TileTensor(
            sv.ptr_at_offset(Coord(0, 0)), row_major(Coord(n, n))
        )
        getrf2[
            ALayout=type_of(wv).LayoutType,
            PLayout=type_of(pv).LayoutType,
            ILayout=type_of(iv).LayoutType,
            gpu=gpu,
        ](
            wv,
            pv,
            iv,
            panel_left,
            panel_right,
            panel_product,
            k,
            nb,
            n,
            base,
            ctx,
        )
        trsm_left_lower_unit[target=_target[gpu]()](wv, k, nb, n, ctx)
        var m = n - k - nb
        if m > 0:
            var start = k + nb
            var left: _Dense[dtype] = TileTensor(
                lv.ptr_at_offset(Coord(0, 0)), row_major(Coord(m, nb))
            )
            var right: _Dense[dtype] = TileTensor(
                rv.ptr_at_offset(Coord(0, 0)), row_major(Coord(nb, m))
            )
            pack_block[target=_target[gpu]()](wv, left, start, k, m, nb, ctx)
            pack_block[target=_target[gpu]()](wv, right, k, start, nb, m, ctx)
            var product: _Dense[dtype] = TileTensor(
                sv.ptr_at_offset(Coord(0, 0)), row_major(Coord(m, m))
            )

            @always_inline
            def subtract[
                _dtype: DType,
                width: SIMDLength,
                *,
                alignment: Int = align_of[SIMD[_dtype, width]](),
            ](idx: Coord, value: SIMD[_dtype, width]) {
                var wv, var start
            } -> None:
                var at = Coord(start + Int(idx[0]), start + Int(idx[1]))
                if _vector_aligned[_dtype, width](
                    Int(wv.unsafe_ptr()), Int(wv.layout.stride[0]().value()), at
                ):
                    wv.store[width](
                        at,
                        wv.load[width](at) - rebind[SIMD[dtype, width]](value),
                    )
                else:
                    wv.store[width, alignment=align_of[Scalar[_dtype]]()](
                        at,
                        wv.load[width, alignment=align_of[Scalar[_dtype]]()](at)
                        - rebind[SIMD[dtype, width]](value),
                    )

            _max_matmul[target=_target[gpu]()](
                product, left, right, subtract, ctx
            )
        k += nb
    ctx.synchronize()
    _ = left_operand^
    _ = right_operand^
    _ = scratch^
    var recorded = pivots.to_host()
    var sign = 1
    for j in range(n):
        if Int(recorded[j]) != j:
            sign = -sign
    return DynamicLU[dtype, gpu](work^, pivots^, info^, n, sign)


def _as_dynamic_square[
    T: TensorLike
](a: T, name: StaticString) raises -> Dynamic[T.dtype, 2] where (
    T.LayoutType.rank == 2
):
    """`a` as a run-time-shaped row-major copy, raising unless square."""
    var n = a.dim_at(0)
    if a.dim_at(1) != n:
        raise Error(
            name, ": the matrix must be square, got ", n, " x ", a.dim_at(1)
        )
    return _same_order(a, row_major(_dyn_shape[2](n, n)))


def lu_factor[
    T: TensorLike,
    gpu: Bool = False,
    block: Int = 16 if gpu else 32,
](a: T) raises -> DynamicLU[T.dtype, gpu] where (
    T.dtype.is_floating_point()
    and T.LayoutType.rank == 2
    and not T.LayoutType.all_dims_known
):
    """**Tier 2.** The run-time-shape overload: factor a square matrix
    whose order is data, `P @ L @ U`, blocked. `scipy.linalg.lu_factor`.

    The same algorithm and kernels as the static overload; the order lives
    in `DynamicLU` rather than in the type, so one compiled program
    factors any size.

    Parameters:
        T: The `TensorLike` type of `a`, a rank-2 run-time-shaped matrix.
        gpu: Run the factorization on `a`'s device.
        block: The panel width.

    Args:
        a: The `n x n` matrix.

    Returns:
        A `DynamicLU` carrying `solve`, `det` and `slogdet`.

    Raises:
        If `a` is not square, or a device operation fails.
    """
    return _lu_factor_runtime[T.dtype, gpu, block](
        _as_dynamic_square(a, "lu_factor")
    )


def det[
    T: TensorLike,
    gpu: Bool = False,
    block: Int = 16 if gpu else 32,
](a: T) raises -> Scalar[T.dtype] where (
    T.dtype.is_floating_point()
    and T.LayoutType.rank == 2
    and not T.LayoutType.all_dims_known
):
    """**Tier 2.** The run-time-shape overload of `det`: `lu_factor` and
    `DynamicLU.det`. `scipy.linalg.det`.

    Parameters:
        T: The `TensorLike` type of `a`, a rank-2 run-time-shaped matrix.
        gpu: Run the factorization on `a`'s device.
        block: The panel width.

    Args:
        a: The `n x n` matrix.

    Returns:
        The determinant, `0` when `a` is singular.

    Raises:
        If `a` is not square, or a device operation fails.
    """
    var factored = lu_factor[gpu=gpu, block=block](a)
    return factored.det()


def slogdet[
    T: TensorLike,
    gpu: Bool = False,
    block: Int = 16 if gpu else 32,
](a: T) raises -> Tuple[Scalar[T.dtype], Scalar[T.dtype]] where (
    T.dtype.is_floating_point()
    and T.LayoutType.rank == 2
    and not T.LayoutType.all_dims_known
):
    """The run-time-shape overload of `slogdet`. `numpy.linalg.slogdet`.

    Parameters:
        T: The `TensorLike` type of `a`, a rank-2 run-time-shaped matrix.
        gpu: Run the factorization on `a`'s device.
        block: The panel width.

    Args:
        a: The `n x n` matrix.

    Returns:
        The pair `(sign, ln|det(a)|)`; `(0, -inf)` when `a` is singular.

    Raises:
        If `a` is not square, or a device operation fails.
    """
    var factored = lu_factor[gpu=gpu, block=block](a)
    return factored.slogdet()
