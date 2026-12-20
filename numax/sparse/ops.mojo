"""Sparse linear-algebra kernels (`spmv`, `spmv_into`, `spmm`,
`spsolve_triangular`) over `CSRMatrix` on CPU and GPU.

Every routine honors residency-aware auto-device dispatch (`gpu: Optional[Bool] = None`)
with zero GPU kernel codegen on CPU-only builds (`-D NUMAX_CPU_ONLY` or
accelerator-free hosts). GPU kernels are written in MAX's portable
`DeviceContext`/`TileTensor` idiom — zero vendor library lock-in and zero
architecture-specific branches, running identically on CUDA and Metal.
"""

from layout import TileTensor, TensorLayout, row_major
from max.algorithm.functional import parallelize as _parallelize
from max.gpu import (
    AddressSpace,
    barrier,
    block_dim,
    block_idx,
    global_idx,
    thread_idx,
)
from max.gpu.host import DeviceContext
from std.memory import stack_allocation

from numax.core._drive import _can_auto_gpu
from numax.core.tensor import Dynamic, _dyn_shape
from numax.core.tensorlike import TensorLike
from numax.sparse.formats import CSRMatrix


comptime _SPMV_BLOCK = 256
comptime _SPMV_GROUP = 32  # threads cooperating on one CSR row in vector mode
comptime _SPMV_ROWS_PER_BLOCK = _SPMV_BLOCK // _SPMV_GROUP
comptime _SPMV_PARALLEL_MIN_NNZ = 4096


# ===========================================================================
# GPU kernels (scalar SpMV, vector/group-cooperative SpMV, 2D SpMM,
# level-scheduled triangular solve)
# ===========================================================================


def _csr_spmv_scalar_kernel[
    dtype: DType,
    DataL: TensorLayout,
    IdxL: TensorLayout,
    PtrL: TensorLayout,
    XL: TensorLayout,
    YL: TensorLayout,
](
    data: TileTensor[dtype, DataL, ImmAnyOrigin],
    indices: TileTensor[DType.int32, IdxL, ImmAnyOrigin],
    indptr: TileTensor[DType.int32, PtrL, ImmAnyOrigin],
    x: TileTensor[dtype, XL, ImmAnyOrigin],
    y: TileTensor[dtype, YL, MutAnyOrigin],
    nrows: Int32,
):
    var row = Int(global_idx.x)
    if row >= Int(nrows):
        return
    var start = Int(indptr.unsafe_ptr()[unsafe_offset=row])
    var end = Int(indptr.unsafe_ptr()[unsafe_offset=row + 1])
    var acc = Scalar[dtype](0)
    for p in range(start, end):
        var col = Int(indices.unsafe_ptr()[unsafe_offset=p])
        acc += (
            data.unsafe_ptr()[unsafe_offset=p]
            * x.unsafe_ptr()[unsafe_offset=col]
        )
    y.unsafe_ptr()[unsafe_offset=row] = acc


def _csr_spmv_group_kernel[
    dtype: DType,
    DataL: TensorLayout,
    IdxL: TensorLayout,
    PtrL: TensorLayout,
    XL: TensorLayout,
    YL: TensorLayout,
](
    data: TileTensor[dtype, DataL, ImmAnyOrigin],
    indices: TileTensor[DType.int32, IdxL, ImmAnyOrigin],
    indptr: TileTensor[DType.int32, PtrL, ImmAnyOrigin],
    x: TileTensor[dtype, XL, ImmAnyOrigin],
    y: TileTensor[dtype, YL, MutAnyOrigin],
    nrows: Int32,
):
    """32-thread cooperative row reduction using shared memory (CUDA + Metal).
    """
    var tid = Int(thread_idx.x)
    var local_row = tid // _SPMV_GROUP
    var lane = tid % _SPMV_GROUP
    var row = Int(block_idx.x) * _SPMV_ROWS_PER_BLOCK + local_row

    var shared = stack_allocation[
        _SPMV_BLOCK, Scalar[dtype], address_space=AddressSpace.shared
    ]()

    var acc = Scalar[dtype](0)
    if row < Int(nrows):
        var start = Int(indptr.unsafe_ptr()[unsafe_offset=row])
        var end = Int(indptr.unsafe_ptr()[unsafe_offset=row + 1])
        var p = start + lane
        while p < end:
            var col = Int(indices.unsafe_ptr()[unsafe_offset=p])
            acc += (
                data.unsafe_ptr()[unsafe_offset=p]
                * x.unsafe_ptr()[unsafe_offset=col]
            )
            p += _SPMV_GROUP
    shared[unsafe_offset=tid] = acc
    barrier()

    var stride = _SPMV_GROUP // 2
    while stride > 0:
        if lane < stride:
            shared[unsafe_offset=tid] = (
                shared[unsafe_offset=tid] + shared[unsafe_offset=tid + stride]
            )
        barrier()
        stride >>= 1

    if lane == 0 and row < Int(nrows):
        y.unsafe_ptr()[unsafe_offset=row] = shared[unsafe_offset=tid]


def _csr_spmm_kernel[
    dtype: DType,
    DataL: TensorLayout,
    IdxL: TensorLayout,
    PtrL: TensorLayout,
    BL: TensorLayout,
    CL: TensorLayout,
](
    data: TileTensor[dtype, DataL, ImmAnyOrigin],
    indices: TileTensor[DType.int32, IdxL, ImmAnyOrigin],
    indptr: TileTensor[DType.int32, PtrL, ImmAnyOrigin],
    b: TileTensor[dtype, BL, ImmAnyOrigin],
    c: TileTensor[dtype, CL, MutAnyOrigin],
    nrows: Int32,
    k_cols: Int32,
):
    var row = Int(block_idx.x)
    var col = Int(block_idx.y) * Int(block_dim.x) + Int(thread_idx.x)
    if row >= Int(nrows) or col >= Int(k_cols):
        return
    var start = Int(indptr.unsafe_ptr()[unsafe_offset=row])
    var end = Int(indptr.unsafe_ptr()[unsafe_offset=row + 1])
    var k = Int(k_cols)
    var acc = Scalar[dtype](0)
    for p in range(start, end):
        var j = Int(indices.unsafe_ptr()[unsafe_offset=p])
        acc += (
            data.unsafe_ptr()[unsafe_offset=p]
            * b.unsafe_ptr()[unsafe_offset=j * k + col]
        )
    c.unsafe_ptr()[unsafe_offset=row * k + col] = acc


def _csr_trsv_level_kernel[
    dtype: DType,
    DataL: TensorLayout,
    IdxL: TensorLayout,
    PtrL: TensorLayout,
    LvlL: TensorLayout,
    BL: TensorLayout,
    XL: TensorLayout,
](
    data: TileTensor[dtype, DataL, ImmAnyOrigin],
    indices: TileTensor[DType.int32, IdxL, ImmAnyOrigin],
    indptr: TileTensor[DType.int32, PtrL, ImmAnyOrigin],
    level_rows: TileTensor[DType.int32, LvlL, ImmAnyOrigin],
    b: TileTensor[dtype, BL, ImmAnyOrigin],
    x: TileTensor[dtype, XL, MutAnyOrigin],
    n_level: Int32,
    lower_flag: Int32,
    unit_flag: Int32,
):
    var tid = Int(global_idx.x)
    if tid >= Int(n_level):
        return
    var r = Int(level_rows.unsafe_ptr()[unsafe_offset=tid])
    var start = Int(indptr.unsafe_ptr()[unsafe_offset=r])
    var end = Int(indptr.unsafe_ptr()[unsafe_offset=r + 1])
    var sum_off = Scalar[dtype](0)
    var diag = Scalar[dtype](1)
    for p in range(start, end):
        var c = Int(indices.unsafe_ptr()[unsafe_offset=p])
        var v = data.unsafe_ptr()[unsafe_offset=p]
        if c == r:
            if unit_flag == 0:
                diag = v
        elif (lower_flag != 0 and c < r) or (lower_flag == 0 and c > r):
            sum_off += v * x.unsafe_ptr()[unsafe_offset=c]
    x.unsafe_ptr()[unsafe_offset=r] = (
        b.unsafe_ptr()[unsafe_offset=r] - sum_off
    ) / diag


# ===========================================================================
# Public SpMV: spmv_into, spmv
# ===========================================================================


def spmv_into[
    dtype: DType,
    X: TensorLike,
    gpu: Optional[Bool] = None,
](a: CSRMatrix[dtype], x: X, mut y: Dynamic[dtype, 1]) raises where (
    X.dtype == dtype and X.rank == 1
):
    """In-place sparse matrix-vector product `y = A @ x` (zero allocations).

    Dispatches automatically to GPU when `a`, `x`, or `y` is device-resident
    (unless `gpu=False` is passed). Uses adaptive 32-thread cooperative rows
    when average row length >= 8 and 1-thread-per-row for very sparse rows.
    """
    if a.ncols != x.size():
        raise Error(
            "spmv: matrix ncols (",
            a.ncols,
            ") does not match vector length (",
            x.size(),
            ")",
        )
    if a.nrows != y.size():
        raise Error(
            "spmv_into: output length (",
            y.size(),
            ") does not match matrix nrows (",
            a.nrows,
            ")",
        )

    comptime if gpu is not None:
        comptime if gpu.value():
            _spmv_gpu[dtype](a, x, y)
            return
        else:
            _spmv_cpu[dtype](a, x, y)
            return

    comptime if _can_auto_gpu[dtype]():
        if a.is_on_device() or not x.on_host() or not y.on_host():
            _spmv_gpu[dtype](a, x, y)
            return
    _spmv_cpu[dtype](a, x, y)


def spmv[
    dtype: DType,
    X: TensorLike,
    gpu: Optional[Bool] = None,
](a: CSRMatrix[dtype], x: X) raises -> Dynamic[dtype, 1] where (
    X.dtype == dtype and X.rank == 1
):
    """Sparse matrix-vector product `y = A @ x` on `a`'s device."""
    var ctx = a.context()
    var y = Dynamic[dtype, 1]._uninitialized(
        ctx, row_major(_dyn_shape[1](a.nrows))
    )
    spmv_into[dtype, X, gpu=gpu](a, x, y)
    return y^


def _spmv_cpu[
    dtype: DType, X: TensorLike
](a: CSRMatrix[dtype], x: X, mut y: Dynamic[dtype, 1]) raises:
    var nrows = a.nrows
    if nrows == 0:
        return
    if a.is_on_device() or not x.on_host() or not y.on_host():
        var a_h = a.cpu()
        var x_h = x.to_host()
        var d_ptr = a_h.data.tile().unsafe_ptr()
        var i_ptr = a_h.indices.tile().unsafe_ptr()
        var p_ptr = a_h.indptr.tile().unsafe_ptr()
        var out = List[Scalar[dtype]](length=nrows, fill=Scalar[dtype](0))
        for r in range(nrows):
            var s = Int(p_ptr[unsafe_offset=r])
            var e = Int(p_ptr[unsafe_offset=r + 1])
            var acc = Scalar[dtype](0)
            for p in range(s, e):
                acc += (
                    d_ptr[unsafe_offset=p]
                    * x_h[Int(i_ptr[unsafe_offset=p])].cast[dtype]()
                )
            out[r] = acc
        y.copy_from_host(out)
        return

    var d_ptr = a.data.tile().unsafe_ptr()
    var i_ptr = a.indices.tile().unsafe_ptr()
    var p_ptr = a.indptr.tile().unsafe_ptr()
    var x_ptr = x.tile().unsafe_ptr()
    var y_ptr = y.tile().unsafe_ptr()

    if a.nnz() >= _SPMV_PARALLEL_MIN_NNZ and nrows >= 64:

        @__allow_legacy_any_origin_fields
        def run_row(
            r: Int,
        ) {var d_ptr, var i_ptr, var p_ptr, var x_ptr, var y_ptr}:
            var s = Int(p_ptr[unsafe_offset=r])
            var e = Int(p_ptr[unsafe_offset=r + 1])
            var acc = Scalar[dtype](0)
            for p in range(s, e):
                acc += (
                    d_ptr[unsafe_offset=p]
                    * x_ptr[unsafe_offset=Int(i_ptr[unsafe_offset=p])].cast[
                        dtype
                    ]()
                )
            y_ptr[unsafe_offset=r] = acc

        _parallelize(run_row, nrows)
    else:
        for r in range(nrows):
            var s = Int(p_ptr[unsafe_offset=r])
            var e = Int(p_ptr[unsafe_offset=r + 1])
            var acc = Scalar[dtype](0)
            for p in range(s, e):
                acc += (
                    d_ptr[unsafe_offset=p]
                    * x_ptr[unsafe_offset=Int(i_ptr[unsafe_offset=p])].cast[
                        dtype
                    ]()
                )
            y_ptr[unsafe_offset=r] = acc


def _spmv_gpu[
    dtype: DType, X: TensorLike
](a: CSRMatrix[dtype], x: X, mut y: Dynamic[dtype, 1]) raises:
    var ctx = a.context()
    var nrows = a.nrows
    if nrows == 0:
        return
    var d_t = a.data.tile()
    var i_t = a.indices.tile()
    var p_t = a.indptr.tile()
    var x_t = x.tile()
    var y_t = y.tile()

    var avg_nnz = a.nnz() // max(nrows, 1)
    if avg_nnz >= 8:
        comptime k_grp = _csr_spmv_group_kernel[
            dtype,
            type_of(d_t).LayoutType,
            type_of(i_t).LayoutType,
            type_of(p_t).LayoutType,
            type_of(x_t).LayoutType,
            type_of(y_t).LayoutType,
        ]
        var grid = (nrows + _SPMV_ROWS_PER_BLOCK - 1) // _SPMV_ROWS_PER_BLOCK
        rebind_var[DeviceContext[]](ctx).enqueue_function[k_grp](
            d_t,
            i_t,
            p_t,
            x_t,
            y_t,
            Int32(nrows),
            grid_dim=grid,
            block_dim=_SPMV_BLOCK,
        )
    else:
        comptime k_sca = _csr_spmv_scalar_kernel[
            dtype,
            type_of(d_t).LayoutType,
            type_of(i_t).LayoutType,
            type_of(p_t).LayoutType,
            type_of(x_t).LayoutType,
            type_of(y_t).LayoutType,
        ]
        var grid = (nrows + _SPMV_BLOCK - 1) // _SPMV_BLOCK
        rebind_var[DeviceContext[]](ctx).enqueue_function[k_sca](
            d_t,
            i_t,
            p_t,
            x_t,
            y_t,
            Int32(nrows),
            grid_dim=grid,
            block_dim=_SPMV_BLOCK,
        )
    ctx.synchronize()


# ===========================================================================
# Public SpMM: spmm(A, B)
# ===========================================================================


def spmm[
    dtype: DType,
    B: TensorLike,
    gpu: Optional[Bool] = None,
](a: CSRMatrix[dtype], b: B) raises -> Dynamic[dtype, 2] where (
    B.dtype == dtype and B.rank == 2
):
    """Sparse-dense matrix product `C = A @ B` (`(m, n) @ (n, k) -> (m, k)`)."""
    var b_rows = b.dim_at(0)
    var k_cols = b.dim_at(1)
    if a.ncols != b_rows:
        raise Error(
            "spmm: inner dimension mismatch (", a.ncols, " vs ", b_rows, ")"
        )
    var ctx = a.context()
    var c = Dynamic[dtype, 2]._uninitialized(
        ctx, row_major(_dyn_shape[2](a.nrows, k_cols))
    )

    comptime if gpu is not None:
        comptime if gpu.value():
            _spmm_gpu[dtype](a, b, c, k_cols)
            return c^
        else:
            _spmm_cpu[dtype](a, b, c, k_cols)
            return c^

    comptime if _can_auto_gpu[dtype]():
        if a.is_on_device() or not b.on_host():
            _spmm_gpu[dtype](a, b, c, k_cols)
            return c^
    _spmm_cpu[dtype](a, b, c, k_cols)
    return c^


def _spmm_cpu[
    dtype: DType, B: TensorLike
](a: CSRMatrix[dtype], b: B, mut c: Dynamic[dtype, 2], k_cols: Int) raises:
    var nrows = a.nrows
    if nrows == 0 or k_cols == 0:
        return
    if a.is_on_device() or not b.on_host() or not c.on_host():
        var a_h = a.cpu()
        var b_h = b.to_host()
        var d_ptr = a_h.data.tile().unsafe_ptr()
        var i_ptr = a_h.indices.tile().unsafe_ptr()
        var p_ptr = a_h.indptr.tile().unsafe_ptr()
        var out = List[Scalar[dtype]](
            length=nrows * k_cols, fill=Scalar[dtype](0)
        )
        for r in range(nrows):
            var s = Int(p_ptr[unsafe_offset=r])
            var e = Int(p_ptr[unsafe_offset=r + 1])
            var c_base = r * k_cols
            for p in range(s, e):
                var v = d_ptr[unsafe_offset=p]
                var b_base = Int(i_ptr[unsafe_offset=p]) * k_cols
                for col in range(k_cols):
                    out[c_base + col] += v * b_h[b_base + col].cast[dtype]()
        c.copy_from_host(out)
        return

    var d_ptr = a.data.tile().unsafe_ptr()
    var i_ptr = a.indices.tile().unsafe_ptr()
    var p_ptr = a.indptr.tile().unsafe_ptr()
    var b_ptr = b.tile().unsafe_ptr()
    var c_ptr = c.tile().unsafe_ptr()

    @__allow_legacy_any_origin_fields
    def run_row(
        r: Int,
    ) {var d_ptr, var i_ptr, var p_ptr, var b_ptr, var c_ptr, var k_cols}:
        var c_base = r * k_cols
        for col in range(k_cols):
            c_ptr[unsafe_offset=c_base + col] = Scalar[dtype](0)
        var s = Int(p_ptr[unsafe_offset=r])
        var e = Int(p_ptr[unsafe_offset=r + 1])
        for p in range(s, e):
            var v = d_ptr[unsafe_offset=p]
            var b_base = Int(i_ptr[unsafe_offset=p]) * k_cols
            for col in range(k_cols):
                c_ptr[unsafe_offset=c_base + col] += (
                    v * b_ptr[unsafe_offset=b_base + col].cast[dtype]()
                )

    if a.nnz() * k_cols >= _SPMV_PARALLEL_MIN_NNZ and nrows >= 32:
        _parallelize(run_row, nrows)
    else:
        for r in range(nrows):
            run_row(r)


def _spmm_gpu[
    dtype: DType, B: TensorLike
](a: CSRMatrix[dtype], b: B, mut c: Dynamic[dtype, 2], k_cols: Int) raises:
    var ctx = a.context()
    if a.nrows == 0 or k_cols == 0:
        return
    var d_t = a.data.tile()
    var i_t = a.indices.tile()
    var p_t = a.indptr.tile()
    var b_t = b.tile()
    var c_t = c.tile()
    comptime k_mm = _csr_spmm_kernel[
        dtype,
        type_of(d_t).LayoutType,
        type_of(i_t).LayoutType,
        type_of(p_t).LayoutType,
        type_of(b_t).LayoutType,
        type_of(c_t).LayoutType,
    ]
    var block_x = 32 if k_cols <= 32 else 128
    var grid_y = (k_cols + block_x - 1) // block_x
    rebind_var[DeviceContext[]](ctx).enqueue_function[k_mm](
        d_t,
        i_t,
        p_t,
        b_t,
        c_t,
        Int32(a.nrows),
        Int32(k_cols),
        grid_dim=(a.nrows, grid_y),
        block_dim=block_x,
    )
    ctx.synchronize()


# ===========================================================================
# Sparse Triangular Solve: spsolve_triangular (level-scheduled CPU + GPU)
# ===========================================================================


def spsolve_triangular[
    dtype: DType,
    B: TensorLike,
    gpu: Optional[Bool] = None,
](
    a: CSRMatrix[dtype],
    b: B,
    lower: Bool = True,
    unit_diagonal: Bool = False,
) raises -> Dynamic[dtype, 1] where (B.dtype == dtype and B.rank == 1):
    """Solve sparse triangular system `L x = b` (`lower=True`) or `U x = b`.

    On CPU performs direct forward/backward substitution; on GPU computes the
    DAG topological level schedule and launches one parallel kernel per level.
    """
    if a.nrows != a.ncols:
        raise Error("spsolve_triangular: matrix must be square")
    var n = a.nrows
    if b.size() != n:
        raise Error("spsolve_triangular: RHS length mismatch")

    comptime if gpu is not None:
        comptime if gpu.value():
            return _spsolve_triangular_gpu[dtype](a, b, lower, unit_diagonal)
        else:
            return _spsolve_triangular_cpu[dtype](a, b, lower, unit_diagonal)

    comptime if _can_auto_gpu[dtype]():
        if a.is_on_device() or not b.on_host():
            return _spsolve_triangular_gpu[dtype](a, b, lower, unit_diagonal)

    return _spsolve_triangular_cpu[dtype](a, b, lower, unit_diagonal)


def _spsolve_triangular_cpu[
    dtype: DType, B: TensorLike
](
    a: CSRMatrix[dtype], b: B, lower: Bool, unit_diagonal: Bool
) raises -> Dynamic[dtype, 1]:
    var ctx = a.context()
    var n = a.nrows
    var a_data = a.data.to_host()
    var a_idx = a.indices.to_host()
    var a_ptr = a.indptr.to_host()
    var b_h = b.to_host()
    var x = List[Scalar[dtype]](length=n, fill=Scalar[dtype](0))

    if lower:
        for r in range(n):
            var s = Int(a_ptr[r])
            var e = Int(a_ptr[r + 1])
            var sum_off = Scalar[dtype](0)
            var diag = Scalar[dtype](1)
            var found_diag = unit_diagonal
            for p in range(s, e):
                var c = Int(a_idx[p])
                var v = a_data[p]
                if c < r:
                    sum_off += v * x[c]
                elif c == r and not unit_diagonal:
                    diag = v
                    found_diag = True
            if not found_diag or diag == Scalar[dtype](0):
                raise Error(
                    "spsolve_triangular: singular matrix (zero diagonal)"
                )
            x[r] = (b_h[r].cast[dtype]() - sum_off) / diag
    else:
        for step in range(n):
            var r = n - 1 - step
            var s = Int(a_ptr[r])
            var e = Int(a_ptr[r + 1])
            var sum_off = Scalar[dtype](0)
            var diag = Scalar[dtype](1)
            var found_diag = unit_diagonal
            for p in range(s, e):
                var c = Int(a_idx[p])
                var v = a_data[p]
                if c > r:
                    sum_off += v * x[c]
                elif c == r and not unit_diagonal:
                    diag = v
                    found_diag = True
            if not found_diag or diag == Scalar[dtype](0):
                raise Error(
                    "spsolve_triangular: singular matrix (zero diagonal)"
                )
            x[r] = (b_h[r].cast[dtype]() - sum_off) / diag

    return Dynamic[dtype, 1](row_major(_dyn_shape[1](n)), x^, ctx)


def _spsolve_triangular_gpu[
    dtype: DType, B: TensorLike
](
    a: CSRMatrix[dtype], b: B, lower: Bool, unit_diagonal: Bool
) raises -> Dynamic[dtype, 1]:
    var ctx = a.context()
    var n = a.nrows
    var a_idx = a.indices.to_host()
    var a_ptr = a.indptr.to_host()

    # Build level schedule on host (topological depth of triangular DAG).
    var depth = List[Int](length=n, fill=0)
    var max_level = 0
    if lower:
        for r in range(n):
            var lvl = 0
            for p in range(Int(a_ptr[r]), Int(a_ptr[r + 1])):
                var c = Int(a_idx[p])
                if c < r:
                    if depth[c] + 1 > lvl:
                        lvl = depth[c] + 1
            depth[r] = lvl
            if lvl > max_level:
                max_level = lvl
    else:
        for step in range(n):
            var r = n - 1 - step
            var lvl = 0
            for p in range(Int(a_ptr[r]), Int(a_ptr[r + 1])):
                var c = Int(a_idx[p])
                if c > r:
                    if depth[c] + 1 > lvl:
                        lvl = depth[c] + 1
            depth[r] = lvl
            if lvl > max_level:
                max_level = lvl

    var n_levels = max_level + 1
    var levels = List[List[Int32]](capacity=n_levels)
    for _ in range(n_levels):
        levels.append(List[Int32]())
    for r in range(n):
        levels[depth[r]].append(Int32(r))

    var x = Dynamic[dtype, 1]._uninitialized(ctx, row_major(_dyn_shape[1](n)))
    var d_t = a.data.tile()
    var i_t = a.indices.tile()
    var p_t = a.indptr.tile()
    var b_t = b.tile()
    var x_t = x.tile()
    var lower_flag = Int32(1) if lower else Int32(0)
    var unit_flag = Int32(1) if unit_diagonal else Int32(0)

    for lvl in range(n_levels):
        var rows_h = levels[lvl].copy()
        var n_lvl = len(rows_h)
        if n_lvl == 0:
            continue
        var lvl_dev = Dynamic[DType.int32, 1](
            row_major(_dyn_shape[1](n_lvl)), rows_h^, ctx
        )
        var lvl_t = lvl_dev.tile()
        comptime k_tr = _csr_trsv_level_kernel[
            dtype,
            type_of(d_t).LayoutType,
            type_of(i_t).LayoutType,
            type_of(p_t).LayoutType,
            type_of(lvl_t).LayoutType,
            type_of(b_t).LayoutType,
            type_of(x_t).LayoutType,
        ]
        var grid = (n_lvl + _SPMV_BLOCK - 1) // _SPMV_BLOCK
        rebind_var[DeviceContext[]](ctx).enqueue_function[k_tr](
            d_t,
            i_t,
            p_t,
            lvl_t,
            b_t,
            x_t,
            Int32(n_lvl),
            lower_flag,
            unit_flag,
            grid_dim=grid,
            block_dim=_SPMV_BLOCK,
        )
    ctx.synchronize()
    return x^
