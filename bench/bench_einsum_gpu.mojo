"""`numax.linalg.einsum` benchmark on CPU and GPU: matrix multiply (`ij,jk->ik`),
batched matmul (`bij,bjk->bik`), and 3-D tensor contraction (`ijk,kl->ijl`)."""

from std.time import perf_counter_ns
from max.gpu.host import DeviceContext
from layout.layout import row_major

from numax.core.tensor import Dynamic, _dyn_shape
from numax.linalg import einsum


def _bench_einsum[gpu: Bool](ctx: DeviceContext.Unknown) raises:
    var target_str = "GPU" if gpu else "CPU"
    var n = 1024
    var a_vals = List[Float32](length=n * n, fill=0.01)
    var b_vals = List[Float32](length=n * n, fill=0.02)
    var A = Dynamic[DType.float32, 2](row_major(_dyn_shape[2](n, n)), ctx)
    A.copy_from_host(a_vals)
    var B = Dynamic[DType.float32, 2](row_major(_dyn_shape[2](n, n)), ctx)
    B.copy_from_host(b_vals)

    _ = einsum["ij,jk->ik", 2](A, B)
    ctx.synchronize()
    var iters = 50 if gpu else 5
    var t0 = perf_counter_ns()
    for _ in range(iters):
        _ = einsum["ij,jk->ik", 2](A, B)
    ctx.synchronize()
    var mm_ms = Float64(perf_counter_ns() - t0) / Float64(iters) / 1e6
    var mm_tflops = (
        (2.0 * Float64(n) * Float64(n) * Float64(n)) / (mm_ms * 1e-3) / 1e12
    )

    # Batched matmul: (16, 256, 256) @ (16, 256, 256)
    var batch = 16
    var m = 256
    var ba_vals = List[Float32](length=batch * m * m, fill=0.01)
    var bb_vals = List[Float32](length=batch * m * m, fill=0.02)
    var BA = Dynamic[DType.float32, 3](
        row_major(_dyn_shape[3](batch, m, m)), ctx
    )
    BA.copy_from_host(ba_vals)
    var BB = Dynamic[DType.float32, 3](
        row_major(_dyn_shape[3](batch, m, m)), ctx
    )
    BB.copy_from_host(bb_vals)

    _ = einsum["bij,bjk->bik", 3](BA, BB)
    ctx.synchronize()
    var t1 = perf_counter_ns()
    for _ in range(iters):
        _ = einsum["bij,bjk->bik", 3](BA, BB)
    ctx.synchronize()
    var bmm_ms = Float64(perf_counter_ns() - t1) / Float64(iters) / 1e6
    var bmm_tflops = (
        (2.0 * Float64(batch) * Float64(m) * Float64(m) * Float64(m))
        / (bmm_ms * 1e-3)
        / 1e12
    )

    print(
        target_str,
        "| einsum('ij,jk->ik', 1024^2):",
        mm_ms,
        "ms (",
        mm_tflops,
        "TFLOP/s) | einsum('bij,bjk->bik', 16x256^2):",
        bmm_ms,
        "ms (",
        bmm_tflops,
        "TFLOP/s)",
    )


def main() raises:
    var cpu_ctx = rebind_var[DeviceContext.Unknown](DeviceContext.cpu())
    var gpu_ctx = rebind_var[DeviceContext.Unknown](DeviceContext())
    print("=== numax.linalg.einsum float32 Benchmark ===")
    _bench_einsum[False](cpu_ctx)
    _bench_einsum[True](gpu_ctx)
