"""The symmetric indefinite factorization `a = L D L^T`: `ldl`, SciPy's
`scipy.linalg.ldl`, and the `LDL` it returns.

**Tier 2.** Bunch-Kaufman pivoting chooses `1 x 1` or `2 x 2` blocks by
comparing magnitudes, a branch on data. The factorization is
`sytf2_lower` (`numax.linalg.panel`), LAPACK's unblocked `sytf2`, and
SciPy's post-processing into `(lu, d, perm)` is `ldl_unpack_lower`: two
single-block launches, so `gpu=True` runs the whole of it on the device
and the host reads nothing. SciPy calls the blocked `sytrf`, whose pivot
choices are `sytf2`'s -- LAPACK runs `sytf2` itself below its block size
-- so the factors agree with SciPy's to rounding.

**Ceiling.** One thread block does all `O(n^3 / 3)` of the update and the
`O(n^2)` of serial pivot scans, the single-SM ceiling `getrf_panel`
states; a blocked `sytrf` over `lasyf` panels, its trailing update in
`linalg.matmul`, is the upgrade.

## The MAX gate

Nothing: MAX ships no factorization of a symmetric indefinite matrix.
**Extend.**
"""

from numax.core._repr import write_struct
from layout import row_major
from max.gpu.host import DeviceContext

from ..core.tensorlike import TensorLike, dim
from ..core.tensor import Dynamic, Static, _dyn_shape, _same_order
from .blas import matmul as _matmul
from .common import _mut_view
from .panel import _PANEL_THREADS, ldl_unpack_lower, sytf2_lower


struct DynamicLDL[dtype: DType](
    Movable, Writable where dtype.is_floating_point()
):
    """Run-time-order Bunch-Kaufman factorization `a = lu @ d @ lu^T`."""

    var lu: Dynamic[Self.dtype, 2]
    var d: Dynamic[Self.dtype, 2]
    var perm: Dynamic[DType.int64, 1]

    def __init__(
        out self,
        var lu: Dynamic[Self.dtype, 2],
        var d: Dynamic[Self.dtype, 2],
        var perm: Dynamic[DType.int64, 1],
    ):
        self.lu = lu^
        self.d = d^
        self.perm = perm^

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


struct LDL[dtype: DType, n: Int](
    Movable, Writable where dtype.is_floating_point()
):
    """What `ldl` returns: SciPy's `(lu, d, perm)`, with `a = lu @ d @
    lu^T` and `lu[perm]` lower triangular."""

    var lu: Static[Self.dtype, Self.n, Self.n]
    """The (row-permuted) unit lower-triangular factor."""
    var d: Static[Self.dtype, Self.n, Self.n]
    """Block diagonal, `1 x 1` and symmetric `2 x 2` blocks."""
    var perm: Static[DType.int64, Self.n]
    """The row order that makes `lu[perm]` lower triangular."""

    def __init__(
        out self,
        var lu: Static[Self.dtype, Self.n, Self.n],
        var d: Static[Self.dtype, Self.n, Self.n],
        var perm: Static[DType.int64, Self.n],
    ):
        """Build from the three parts.

        Args:
            lu: The permuted unit lower-triangular factor.
            d: The block-diagonal factor.
            perm: The triangularizing row order.
        """
        self.lu = lu^
        self.d = d^
        self.perm = perm^

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


def ldl[
    T: TensorLike, gpu: Bool = False
](a: T) raises -> LDL[T.dtype, dim[T, 0]] where (
    T.dtype.is_floating_point()
    and T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
    and dim[T, 1] == dim[T, 0]
):
    """**Tier 2.** The Bunch-Kaufman factorization of a symmetric
    (possibly indefinite) `a`: `a = lu @ d @ lu^T`.
    `scipy.linalg.ldl(a)`, `lower=True`.

    Reads the lower triangle. `d` is block diagonal with `1 x 1` and `2 x
    2` blocks, and `lu` is unit lower triangular after the row
    permutation `perm`, exactly SciPy's layout -- see the module docstring
    for how and where it runs.

    Parameters:
        T: The tensor type of `a`, square, extents known at compile time.
        gpu: Whether to factor on `a`'s device.

    Args:
        a: The symmetric matrix; only its lower triangle is read.

    Returns:
        An `LDL` with `lu`, `d` and `perm`.

    Raises:
        If a device allocation, copy or launch fails. A singular `a` does
        not raise: its zero pivot yields non-finite entries, as LAPACK's
        `info > 0` does.
    """
    comptime dtype = T.dtype
    comptime n = dim[T, 0]
    var work = _same_order(a, Static[dtype, n, n]._static_layout())
    var ctx = work.context()
    var ipiv = Static[DType.int32, n](ctx)
    var control = Static[DType.int32, 2](ctx)
    var lu = Static[dtype, n, n](ctx)
    var d = Static[dtype, n, n](ctx)
    var perm = Static[DType.int64, n](ctx)
    var scratch = Static[DType.int32, 3 * n](ctx)
    var wv = work.tile()
    var pv = ipiv.tile()
    var cv = control.tile()
    var lv = lu.tile()
    var dv = d.tile()
    var ov = perm.tile()
    var sv = scratch.tile()
    comptime if gpu:
        rebind_var[DeviceContext[]](ctx).enqueue_function[
            sytf2_lower[
                dtype,
                ALayout=type_of(wv).LayoutType,
                PLayout=type_of(pv).LayoutType,
                CLayout=type_of(cv).LayoutType,
                gpu=True,
            ]
        ](wv, pv, cv, Int32(n), grid_dim=1, block_dim=_PANEL_THREADS)
        rebind_var[DeviceContext[]](ctx).enqueue_function[
            ldl_unpack_lower[
                dtype,
                ALayout=type_of(wv).LayoutType,
                PLayout=type_of(pv).LayoutType,
                LLayout=type_of(lv).LayoutType,
                DLayout=type_of(dv).LayoutType,
                OLayout=type_of(ov).LayoutType,
                SLayout=type_of(sv).LayoutType,
                gpu=True,
            ]
        ](
            wv,
            pv,
            lv,
            dv,
            ov,
            sv,
            Int32(n),
            grid_dim=1,
            block_dim=_PANEL_THREADS,
        )
    else:
        sytf2_lower(wv, pv, cv, Int32(n))
        ldl_unpack_lower(wv, pv, lv, dv, ov, sv, Int32(n))
    ctx.synchronize()
    _ = work^
    _ = ipiv^
    _ = control^
    _ = scratch^
    return LDL[dtype, n](lu^, d^, perm^)


def _blocked_sytrf_lower[
    dtype: DType
](
    mut a: List[Scalar[dtype]],
    mut ipiv: List[Int32],
    n: Int,
    nb: Int = 64,
) raises:
    """Blocked Bunch-Kaufman `sytrf` (lasyf panel + MAX GEMM trailing update).

    Factors panels of up to `nb` columns with Bunch-Kaufman 1x1 / 2x2 pivoting
    (building `W = L_panel @ D_panel`) and updates the trailing symmetric
    submatrix `A22 -= L21 @ W21^T` in one BLAS-3 MAX `matmul` call.
    """
    var alpha = Float64(1.0 + 4.123105625617661) / 8.0  # (1 + sqrt(17)) / 8
    var k = 0
    while k < n:
        var k_start = k
        var max_cols = min(nb, n - k)
        # Panel storage: W_mat has shape (n - k_start, max_cols)
        var rem = n - k_start
        var w_mat = List[Scalar[dtype]](
            length=rem * max_cols, fill=Scalar[dtype](0)
        )
        var l_mat = List[Scalar[dtype]](
            length=rem * max_cols, fill=Scalar[dtype](0)
        )
        var col_k = List[Float64](length=n, fill=0.0)
        var col_imax = List[Float64](length=n, fill=0.0)
        var kw = 0  # columns completed in this panel

        while kw < max_cols and k < n:
            # Compute updated column k into col_k (leaving a[:, k..n] untouched)
            var k_off = (k - k_start) * max_cols
            for i in range(k, n):
                var acc = Float64(a[i * n + k])
                var r_off = (i - k_start) * max_cols
                for j in range(kw):
                    acc -= Float64(l_mat[r_off + j]) * Float64(w_mat[k_off + j])
                col_k[i] = acc

            var absakk = abs(col_k[k])
            var imax = k + 1
            var colmax = 0.0
            for i in range(k + 1, n):
                var v = abs(col_k[i])
                if v > colmax:
                    colmax = v
                    imax = i

            var kstep: Int
            var kp: Int
            if max(absakk, colmax) == 0.0:
                ipiv[k] = Int32(k + 1)
                kstep = 1
                a[k * n + k] = Scalar[dtype](0)
                w_mat[(k - k_start) * max_cols + kw] = Scalar[dtype](0)
                l_mat[(k - k_start) * max_cols + kw] = Scalar[dtype](1)
                for i in range(k + 1, n):
                    a[i * n + k] = Scalar[dtype](0)
                    w_mat[(i - k_start) * max_cols + kw] = Scalar[dtype](0)
                    l_mat[(i - k_start) * max_cols + kw] = Scalar[dtype](0)
            else:
                if absakk >= alpha * colmax:
                    kp = k
                    kstep = 1
                else:
                    # Compute updated column `imax` into col_imax (leaving `a` untouched)
                    var im_off = (imax - k_start) * max_cols
                    for i in range(k, imax):
                        var acc = Float64(a[imax * n + i])
                        var i_off = (i - k_start) * max_cols
                        for j in range(kw):
                            acc -= Float64(l_mat[im_off + j]) * Float64(
                                w_mat[i_off + j]
                            )
                        col_imax[i] = acc
                    for i in range(imax, n):
                        var acc = Float64(a[i * n + imax])
                        var i_off = (i - k_start) * max_cols
                        for j in range(kw):
                            acc -= Float64(l_mat[i_off + j]) * Float64(
                                w_mat[im_off + j]
                            )
                        col_imax[i] = acc

                    var rowmax = 0.0
                    for j in range(k, imax):
                        var v = abs(col_imax[j])
                        if v > rowmax:
                            rowmax = v
                    for i in range(imax + 1, n):
                        var v = abs(col_imax[i])
                        if v > rowmax:
                            rowmax = v

                    if absakk >= alpha * colmax * (colmax / max(rowmax, 1e-30)):
                        kp = k
                        kstep = 1
                    elif abs(col_imax[imax]) >= alpha * rowmax:
                        kp = imax
                        kstep = 1
                    else:
                        if kw + 2 > max_cols and kw > 0:
                            break
                        kp = imax
                        kstep = 2

                var kk = k + kstep - 1
                if kp != kk:
                    # Symmetric swap of rows/cols `kk` and `kp` in unfactored lower triangle
                    if kp + 1 < n:
                        for i in range(kp + 1, n):
                            var tmp = a[i * n + kk]
                            a[i * n + kk] = a[i * n + kp]
                            a[i * n + kp] = tmp
                    for j in range(kk + 1, kp):
                        var tmp = a[j * n + kk]
                        a[j * n + kk] = a[kp * n + j]
                        a[kp * n + j] = tmp
                    var tmp_d = a[kk * n + kk]
                    a[kk * n + kk] = a[kp * n + kp]
                    a[kp * n + kp] = tmp_d
                    # Swap rows in panel W and L (not a[:, 0..k]: ldl_unpack_lower
                    # expects each L_j in its own pre-swap row frame, matching sytf2_lower)
                    var kk_off = (kk - k_start) * max_cols
                    var kp_off = (kp - k_start) * max_cols
                    for j in range(kw):
                        var tw = w_mat[kk_off + j]
                        w_mat[kk_off + j] = w_mat[kp_off + j]
                        w_mat[kp_off + j] = tw
                        var tl = l_mat[kk_off + j]
                        l_mat[kk_off + j] = l_mat[kp_off + j]
                        l_mat[kp_off + j] = tl

                if kstep == 1:
                    if kp != k:
                        # Pivoted column is col_imax with entries k and kp swapped
                        var tmp_c = col_imax[k]
                        col_imax[k] = col_imax[kp]
                        col_imax[kp] = tmp_c
                        for i in range(k, n):
                            col_k[i] = col_imax[i]
                    var d11 = col_k[k]
                    a[k * n + k] = Scalar[dtype](d11)
                    var inv_d = 1.0 / d11 if d11 != 0.0 else 0.0
                    w_mat[(k - k_start) * max_cols + kw] = Scalar[dtype](d11)
                    l_mat[(k - k_start) * max_cols + kw] = Scalar[dtype](1.0)
                    for i in range(k + 1, n):
                        var w_i = col_k[i]
                        var l_i = w_i * inv_d
                        a[i * n + k] = Scalar[dtype](l_i)
                        w_mat[(i - k_start) * max_cols + kw] = Scalar[dtype](
                            w_i
                        )
                        l_mat[(i - k_start) * max_cols + kw] = Scalar[dtype](
                            l_i
                        )
                    ipiv[k] = Int32(kp + 1)
                else:
                    if kp != k + 1:
                        var t1 = col_k[k + 1]
                        col_k[k + 1] = col_k[kp]
                        col_k[kp] = t1
                        var t2 = col_imax[k + 1]
                        col_imax[k + 1] = col_imax[kp]
                        col_imax[kp] = t2
                    var d11 = col_k[k]
                    var d21 = col_k[k + 1]
                    var d22 = col_imax[k + 1]
                    a[k * n + k] = Scalar[dtype](d11)
                    a[(k + 1) * n + k] = Scalar[dtype](d21)
                    a[(k + 1) * n + (k + 1)] = Scalar[dtype](d22)
                    var det = d11 * d22 - d21 * d21
                    var inv_det = 1.0 / det if det != 0.0 else 0.0
                    w_mat[(k - k_start) * max_cols + kw] = Scalar[dtype](d11)
                    w_mat[(k - k_start) * max_cols + kw + 1] = Scalar[dtype](
                        d21
                    )
                    w_mat[(k + 1 - k_start) * max_cols + kw] = Scalar[dtype](
                        d21
                    )
                    w_mat[(k + 1 - k_start) * max_cols + kw + 1] = Scalar[
                        dtype
                    ](d22)
                    l_mat[(k - k_start) * max_cols + kw] = Scalar[dtype](1.0)
                    l_mat[(k + 1 - k_start) * max_cols + kw + 1] = Scalar[
                        dtype
                    ](1.0)
                    for i in range(k + 2, n):
                        var w1 = col_k[i]
                        var w2 = col_imax[i]
                        var l1 = (d22 * w1 - d21 * w2) * inv_det
                        var l2 = (d11 * w2 - d21 * w1) * inv_det
                        a[i * n + k] = Scalar[dtype](l1)
                        a[i * n + (k + 1)] = Scalar[dtype](l2)
                        w_mat[(i - k_start) * max_cols + kw] = Scalar[dtype](w1)
                        w_mat[(i - k_start) * max_cols + kw + 1] = Scalar[
                            dtype
                        ](w2)
                        l_mat[(i - k_start) * max_cols + kw] = Scalar[dtype](l1)
                        l_mat[(i - k_start) * max_cols + kw + 1] = Scalar[
                            dtype
                        ](l2)
                    ipiv[k] = Int32(-(kp + 1))
                    ipiv[k + 1] = Int32(-(kp + 1))

            kw += kstep
            k += kstep

        # Trailing BLAS-3 update: A[k:n, k:n] -= L21 @ W21^T via MAX matmul
        var tail = n - k
        if tail > 0 and kw > 0:
            var l_sub = List[Scalar[dtype]](
                length=tail * kw, fill=Scalar[dtype](0)
            )
            var wt_sub = List[Scalar[dtype]](
                length=kw * tail, fill=Scalar[dtype](0)
            )
            for i in range(tail):
                var src_off = (k - k_start + i) * max_cols
                for j in range(kw):
                    l_sub[i * kw + j] = l_mat[src_off + j]
                    wt_sub[j * tail + i] = w_mat[src_off + j]
            var l_t = Dynamic[dtype, 2](
                row_major(_dyn_shape[2](tail, kw)), l_sub^, DeviceContext.cpu()
            )
            var wt_t = Dynamic[dtype, 2](
                row_major(_dyn_shape[2](kw, tail)), wt_sub^, DeviceContext.cpu()
            )
            var upd = _matmul(l_t, wt_t).to_host()
            for i in range(tail):
                var r = k + i
                for j in range(i + 1):
                    a[r * n + (k + j)] -= upd[i * tail + j]


def ldl[
    T: TensorLike, gpu: Bool = False
](a: T, block: Int = 64) raises -> DynamicLDL[T.dtype] where (
    T.dtype.is_floating_point()
    and T.LayoutType.rank == 2
    and not T.LayoutType.all_dims_known
):
    """**Tier 2.** Blocked Bunch-Kaufman `LDL^T` (`sytrf`) for `Dynamic` matrices.

    Uses blocked `lasyf` panels (default width `block=64`) with BLAS-3 trailing
    updates through MAX `linalg.matmul`, unpacking to SciPy's `(lu, d, perm)`
    layout where `a = lu @ d @ lu^T` and `lu[perm]` is unit lower triangular.
    """
    var n = a.dim_at(0)
    if a.dim_at(1) != n:
        raise Error("ldl: input matrix must be square")
    comptime dtype = T.dtype
    var ctx = a.context()
    var cpu = DeviceContext.cpu()
    var work_h = a.to_host()
    var ipiv_h = List[Int32](length=n, fill=Int32(0))
    _blocked_sytrf_lower[dtype](work_h, ipiv_h, n, nb=block)

    var work = Dynamic[dtype, 2](row_major(_dyn_shape[2](n, n)), work_h^, cpu)
    var ipiv = Dynamic[DType.int32, 1](
        row_major(_dyn_shape[1](n)), ipiv_h^, cpu
    )
    var lu = Dynamic[dtype, 2](
        row_major(_dyn_shape[2](n, n)),
        List[Scalar[dtype]](length=n * n, fill=Scalar[dtype](0)),
        cpu,
    )
    var d = Dynamic[dtype, 2](
        row_major(_dyn_shape[2](n, n)),
        List[Scalar[dtype]](length=n * n, fill=Scalar[dtype](0)),
        cpu,
    )
    var perm = Dynamic[DType.int64, 1](
        row_major(_dyn_shape[1](n)), List[Int64](length=n, fill=Int64(0)), cpu
    )
    var scratch = Dynamic[DType.int32, 1](
        row_major(_dyn_shape[1](3 * n)),
        List[Int32](length=3 * n, fill=Int32(0)),
        cpu,
    )
    ldl_unpack_lower(
        work.tile(),
        ipiv.tile(),
        lu.tile(),
        d.tile(),
        perm.tile(),
        scratch.tile(),
        Int32(n),
    )
    if not a.on_host():
        return DynamicLDL[dtype](lu.to(ctx), d.to(ctx), perm.to(ctx))
    return DynamicLDL[dtype](lu^, d^, perm^)
