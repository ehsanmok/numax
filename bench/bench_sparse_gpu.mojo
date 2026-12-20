"""Sparse matrix benchmark on CPU and GPU: CSR SpMV (`A @ x`), SpMM (`A @ B`),
and device-resident Conjugate Gradient (`cg`) on 2-D 5-point Laplacian grids."""

from std.time import perf_counter_ns
from max.gpu.host import DeviceContext
from layout.layout import row_major

from numax.core.tensor import Dynamic, _dyn_shape
from numax.sparse import CSRMatrix, cg, spmm, spmv


def _build_laplacian_2d[
    dtype: DType
](grid: Int, ctx: DeviceContext.Unknown) raises -> CSRMatrix[dtype]:
    """2-D `grid x grid` 5-point SPD Laplacian (`n = grid * grid`, ~5n nnz)."""
    var n = grid * grid
    var indptr = List[Int32](capacity=n + 1)
    var indices = List[Int32](capacity=5 * n)
    var data = List[Scalar[dtype]](capacity=5 * n)
    indptr.append(0)
    for r in range(grid):
        for c in range(grid):
            var row = r * grid + c
            if r > 0:
                indices.append(Int32((r - 1) * grid + c))
                data.append(Scalar[dtype](-1.0))
            if c > 0:
                indices.append(Int32(r * grid + (c - 1)))
                data.append(Scalar[dtype](-1.0))
            indices.append(Int32(row))
            data.append(Scalar[dtype](4.1))
            if c + 1 < grid:
                indices.append(Int32(r * grid + (c + 1)))
                data.append(Scalar[dtype](-1.0))
            if r + 1 < grid:
                indices.append(Int32((r + 1) * grid + c))
                data.append(Scalar[dtype](-1.0))
            indptr.append(Int32(len(indices)))
    var nnz = len(indices)
    var d_t = Dynamic[dtype, 1](row_major(_dyn_shape[1](nnz)), ctx)
    d_t.copy_from_host(data^)
    var i_t = Dynamic[DType.int32, 1](row_major(_dyn_shape[1](nnz)), ctx)
    i_t.copy_from_host(indices^)
    var p_t = Dynamic[DType.int32, 1](row_major(_dyn_shape[1](n + 1)), ctx)
    p_t.copy_from_host(indptr^)
    return CSRMatrix[dtype](n, n, d_t^, i_t^, p_t^)


def _bench_grid[gpu: Bool](grid: Int, ctx: DeviceContext.Unknown) raises:
    var n = grid * grid
    var A = _build_laplacian_2d[DType.float32](grid, ctx)
    var x_vals = List[Float32](length=n, fill=1.0)
    var x = Dynamic[DType.float32, 1](row_major(_dyn_shape[1](n)), ctx)
    x.copy_from_host(x_vals^)
    var k_cols = 16
    var B_vals = List[Float32](length=n * k_cols, fill=1.0)
    var B = Dynamic[DType.float32, 2](row_major(_dyn_shape[2](n, k_cols)), ctx)
    B.copy_from_host(B_vals^)

    # Warmup
    _ = spmv[gpu=gpu](A, x)
    _ = spmm[gpu=gpu](A, B)
    ctx.synchronize()

    var iters = 200 if gpu else 20
    var t0 = perf_counter_ns()
    for _ in range(iters):
        _ = spmv[gpu=gpu](A, x)
    ctx.synchronize()
    var spmv_us = Float64(perf_counter_ns() - t0) / Float64(iters) / 1000.0

    var t1 = perf_counter_ns()
    for _ in range(iters):
        _ = spmm[gpu=gpu](A, B)
    ctx.synchronize()
    var spmm_us = Float64(perf_counter_ns() - t1) / Float64(iters) / 1000.0

    var t2 = perf_counter_ns()
    var sol = cg(A, x, tol=1e-5, maxiter=200)
    ctx.synchronize()
    var cg_ms = Float64(perf_counter_ns() - t2) / 1e6

    var target_str = "GPU" if gpu else "CPU"
    var nnz = A.nnz()
    var spmv_bytes = Float64(nnz) * 8.0 + Float64(n) * 12.0
    var spmv_gbs = (spmv_bytes / (spmv_us * 1e-6)) / 1e9
    print(
        target_str,
        "| n =",
        n,
        "nnz =",
        nnz,
        "| SpMV:",
        spmv_us,
        "us (",
        spmv_gbs,
        "GB/s) | SpMM(k=16):",
        spmm_us,
        "us | CG(",
        sol.iterations,
        "it):",
        cg_ms,
        "ms",
    )


def main() raises:
    var cpu_ctx = rebind_var[DeviceContext.Unknown](DeviceContext.cpu())
    var gpu_ctx = rebind_var[DeviceContext.Unknown](DeviceContext())
    print("=== numax.sparse float32 2-D 5-point Laplacian Benchmark ===")
    _bench_grid[False](100, cpu_ctx)
    _bench_grid[False](316, cpu_ctx)
    _bench_grid[True](100, gpu_ctx)
    _bench_grid[True](316, gpu_ctx)
    _bench_grid[True](1000, gpu_ctx)
