---
title: Batched GPU solves, softmax, and custom kernels
section: Examples
order: 2
summary: Solving 4,096 small linear systems with Dual sensitivities via map_blocks, coarsened GPU map kernels, and a 4-step GPU softmax pipeline.
---

# Batched GPU solves, softmax, and custom kernels

When your workload consists of thousands of small independent problems or custom fused operations that are not single built-in library calls, `numax.core.functional` gives you `map`, `map_blocks`, `reduce_rows`, and `broadcast_op_rows` with one compile-time `gpu: Bool` switch.

This tutorial walks through three GPU examples from `examples/`:
1. **4,096 batched $4 \times 4$ SPD Cholesky solves + $\partial x/\partial A_{00}$** (`examples/advanced/batched_solve.mojo`)
2. **Thread-coarsened, multi-rank, binary, and `Compensated` GPU `map`** (`examples/advanced/gaussian_gpu.mojo`)
3. **Four-step GPU row-wise softmax** (`examples/intermediate/softmax.mojo`)

---

## 4,096 Cholesky solves and `Dual` sensitivities with `map_blocks`

**Source:** [`examples/advanced/batched_solve.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/advanced/batched_solve.mojo)
**Run:** `pixi run example-batched-solve`

Calling `Tensor`-tier `solve` 4,096 times on $4 \times 4$ matrices pays 4,096 kernel launches for a handful of flops each. Instead, `map_blocks` gives each SIMD lane (on CPU) or each GPU thread an entire problem block in registers, so `numax.linalg`'s `Array`-tier `cholesky` and `cholesky_solve` execute inside the thread in one launch.

### Why structure-of-arrays `(k, batch)` layout?

Pack the batch as `Static[f32, k_in, batch]` (here `k_in = 16 + 4 = 20` rows, `batch = 4096` columns). Row `j` holds entry `j` of all 4,096 problems:
- On CPU, one SIMD lane loads `w` consecutive scalars from the same row with a single vector load.
- On GPU, adjacent threads in a warp read coalesced consecutive addresses.

If your data starts row-per-problem `(batch, k_in)`, call `transpose` once on the device instead of doing strided gathers inside the kernel.

```mojo
from max.gpu.host import DeviceContext

from numax.core.functional import map_blocks
from numax.linalg import cholesky, cholesky_solve
from numax.prelude import *

comptime dtype = f32
comptime n = 4
comptime k_in = n * n + n
comptime k_out = n
comptime batch = 4096
comptime Problems = Static[dtype, k_in, batch]
comptime Solutions = Static[dtype, k_out, batch]


def entry(p: Int, j: Int) -> Float64:
    """Deterministic generator matrix M so every system in the batch is unique."""
    var h = (p * n * n + j) * 2654435761 % 100003
    return Float64(h) / 100003.0 - 0.5


def problems(ctx: DeviceContext.Optional) raises -> Problems:
    """Pack 4096 SPD systems A = M M^T + 4I (rows 0..15) and b (rows 16..19)."""
    var values = List[Scalar[dtype]](length=k_in * batch, fill=0)
    for p in range(batch):
        for r in range(n):
            for c in range(n):
                var total = 4.0 if r == c else 0.0
                for k in range(n):
                    total += entry(p, r * n + k) * entry(p, c * n + k)
                values[(r * n + c) * batch + p] = Scalar[dtype](total)
            values[(n * n + r) * batch + p] = Scalar[dtype](1.0 + 0.25 * Float64(r))
    return Problems(values^, ctx)


def solve_step[
    w: Int
](block: Array[SIMD[dtype, w], k_in]) -> Array[SIMD[dtype, w], k_out]:
    """x = A^-1 b for w independent systems simultaneously."""
    comptime P = Plain[dtype, w]
    var a = Array[P, n * n](uninitialized=True)
    comptime for j in range(n * n):
        a[j] = P(block[j])
    var b = Array[P, n](uninitialized=True)
    comptime for j in range(n):
        b[j] = P(block[n * n + j])

    var x = cholesky_solve[P, n](cholesky[P, n](a^), b^)
    var out = Array[SIMD[dtype, w], k_out](uninitialized=True)
    comptime for j in range(n):
        out[j] = x[j].v
    return out^


def sensitivity_step[
    w: Int
](block: Array[SIMD[dtype, w], k_in]) -> Array[SIMD[dtype, w], k_out]:
    """dx/dA00 for all 4096 systems: same two calls at Dual, seeded on A[0,0]."""
    comptime P = Plain[dtype, w]
    comptime D = Dual[P]
    var a = Array[D, n * n](uninitialized=True)
    comptime for j in range(n * n):
        a[j] = D(P(block[j]), P.constant(1.0 if j == 0 else 0.0))
    var b = Array[D, n](uninitialized=True)
    comptime for j in range(n):
        b[j] = D(P(block[n * n + j]), P.constant(0.0))

    var x = cholesky_solve[D, n](cholesky[D, n](a^), b^)
    var out = Array[SIMD[dtype, w], k_out](uninitialized=True)
    comptime for j in range(n):
        out[j] = x[j].deriv.v
    return out^


def main() raises:
    var gpu = DeviceContext()
    var cpu = DeviceContext.cpu()

    var host_a = problems(cpu)
    var device_a = problems(gpu)
    var host_x = Solutions._uninitialized(cpu)
    var device_x = Solutions._uninitialized(gpu)
    var host_slopes = Solutions._uninitialized(cpu)
    var device_slopes = Solutions._uninitialized(gpu)

    # Same map_blocks call on CPU (SIMD lanes) and GPU (threads):
    map_blocks[step=solve_step](host_a, host_x)
    map_blocks[step=sensitivity_step](host_a, host_slopes)
    map_blocks[step=solve_step, gpu=True](device_a, device_x)
    map_blocks[step=sensitivity_step, gpu=True](device_a, device_slopes)
```

Running `pixi run example-batched-solve` checks $\max \|Ax - b\|_\infty$ on both CPU and GPU, verifies $\partial x / \partial A_{00}$ against a host `float64` central difference, and confirms the CPU and GPU batches agree. Register count scales as $O(n^2)$ per lane (40 floats per lane at `Dual` for $n = 4$); for larger matrices, use `Tensor`-tier factorizations.

---

## GPU `map`: coarsening, binary kernels, and `Compensated` precision

**Source:** [`examples/advanced/gaussian_gpu.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/advanced/gaussian_gpu.mojo)
**Run:** `pixi run example-gaussian-gpu`

Because `Plain`, `Dual`, and `Compensated` are pure `SIMD` value structs with no heap pointers, the exact same `gaussian` step functions from `examples/basic/gaussian.mojo` run inside GPU threads with `gpu=True`. `Compensated.exp()` splits its Taylor coefficients into `dtype`-native `(hi, lo)` pairs at compile time so no `float64` ever reaches Metal.

This example also exercises three capabilities of `map[gpu=True]`:

1. **Multi-rank auto-coalescing:** passing a rank-3 `Static[f32, 16, 16, 16]` produces bit-identical output to the rank-1 `Static[f32, 4096]` without manual flattening.
2. **Binary `map`:** two input tensors and one output tensor through `enqueue_function`.
3. **Thread coarsening (`width=4`):** each GPU thread processes 4 consecutive elements, including an odd-sized `n + 3` tensor to exercise the scalar tail.

```mojo
from max.gpu.host import DeviceContext
from numax import Compensated, Dual, Plain, Static, gaussian
from numax.core.functional import map

comptime dtype = DType.float32
comptime n = 4096
comptime block_size = 256
comptime num_blocks = (n + block_size - 1) // block_size


def gaussian_step[w: Int](x: SIMD[dtype, w]) -> SIMD[dtype, w]:
    return gaussian(Plain[dtype, w](x)).v


def gaussian_deriv_step[w: Int](x: SIMD[dtype, w]) -> SIMD[dtype, w]:
    return gaussian(
        Dual[Plain[dtype, w]](Plain[dtype, w](x), Plain[dtype, w](1))
    ).deriv.v


def gaussian_comp_val[w: Int](x: SIMD[dtype, w]) -> SIMD[dtype, w]:
    return gaussian(Compensated[dtype, w](x, 0)).value


def gaussian_comp_err[w: Int](x: SIMD[dtype, w]) -> SIMD[dtype, w]:
    return gaussian(Compensated[dtype, w](x, 0)).error


def weighted_step[
    dt: DType, w: Int
](x: SIMD[dt, w], y: SIMD[dt, w]) -> SIMD[dt, w] where dt.is_floating_point():
    return (Plain[dt, w](x) * Plain[dt, w](y)).v


def main() raises:
    var ctx = DeviceContext()
    comptime Flat = Static[dtype, n]
    comptime Cube = Static[dtype, 16, 16, 16]

    var host_xs = List[Scalar[dtype]](capacity=n)
    for i in range(n):
        host_xs.append(Scalar[dtype](i) * 0.001 - 2.0)

    var xs = Flat(ctx)
    xs.copy_from_host(host_xs)
    var ys = Flat(ctx)
    var dydx = Flat(ctx)
    var pv = Flat(ctx)
    var pe = Flat(ctx)

    # 1. Plain, Dual, and Compensated on GPU:
    ctx.enqueue_function[map[LayoutType=Flat.LayoutType, step=gaussian_step, gpu=True]](
        xs, ys, grid_dim=num_blocks, block_dim=block_size
    )
    ctx.enqueue_function[map[LayoutType=Flat.LayoutType, step=gaussian_deriv_step, gpu=True]](
        xs, dydx, grid_dim=num_blocks, block_dim=block_size
    )
    ctx.enqueue_function[map[LayoutType=Flat.LayoutType, step=gaussian_comp_val, gpu=True]](
        xs, pv, grid_dim=num_blocks, block_dim=block_size
    )
    ctx.enqueue_function[map[LayoutType=Flat.LayoutType, step=gaussian_comp_err, gpu=True]](
        xs, pe, grid_dim=num_blocks, block_dim=block_size
    )

    # 2. Rank-3 tensor coalesced automatically by map[gpu=True]:
    var xs3 = Cube(ctx)
    xs3.copy_from_host(host_xs)
    var ys3 = Cube(ctx)
    ctx.enqueue_function[map[LayoutType=Cube.LayoutType, step=gaussian_step, gpu=True]](
        xs3, ys3, grid_dim=num_blocks, block_dim=block_size
    )

    # 3. Binary map (two inputs -> one output) with width=4 coarsening:
    comptime coarse_width = 4
    comptime coarse_blocks = ((n + coarse_width - 1) // coarse_width + block_size - 1) // block_size
    var weighted = Flat(ctx)
    ctx.enqueue_function[
        map[LayoutType=Flat.LayoutType, step=weighted_step[dtype, _], width=coarse_width, gpu=True]
    ](xs, ys, weighted, grid_dim=coarse_blocks, block_dim=block_size)
    ctx.synchronize()
```

---

## Four-step GPU softmax with `reduce_rows`

**Source:** [`examples/intermediate/softmax.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/intermediate/softmax.mojo)
**Run:** `pixi run example-softmax`

Unlike elementwise `gaussian`, row-wise softmax needs two whole-row reductions per row:

$$\operatorname{softmax}(x)_{r,c} = \frac{\exp(x_{r,c} - m_r)}{\sum_j \exp(x_{r,j} - m_r)}, \qquad m_r = \max_j x_{r,j}$$

On CPU, `numax.special.softmax(xs)` delegates directly to MAX's `nn.softmax`. On GPU, you can compose `reduce_rows` and `broadcast_op_rows` into a four-launch device pipeline (handling large values like `50.0` without `exp` overflow) and verify agreement against CPU `softmax`:

```mojo
from max.gpu.host import DeviceContext
from numax import Plain, Static, softmax
from numax.core.functional import (
    add_combine,
    broadcast_op_rows,
    max_combine,
    reduce_rows,
)

comptime dtype = DType.float32
comptime rows = 8
comptime cols = 16


def sub_exp_combine(a: SIMD[dtype, 1], b: SIMD[dtype, 1]) -> SIMD[dtype, 1]:
    return (Plain[dtype](a) - Plain[dtype](b)).exp().v


def div_combine(a: SIMD[dtype, 1], b: SIMD[dtype, 1]) -> SIMD[dtype, 1]:
    return (Plain[dtype](a) / Plain[dtype](b)).v


def run_gpu_softmax(xs_storage: List[Scalar[dtype]]) raises:
    comptime Rows = Static[dtype, rows, cols]
    comptime PerRow = Static[dtype, rows]

    var ctx = DeviceContext()
    var xs_gpu = Rows(xs_storage.copy(), ctx)
    var tmp_gpu = Rows(ctx)
    var ys_gpu = Rows(ctx)
    var row_max_gpu = PerRow(ctx)
    var row_sum_gpu = PerRow(ctx)

    comptime row_block = 32
    comptime row_blocks = (rows + row_block - 1) // row_block
    comptime elem_block = 256
    comptime elem_blocks = (rows * cols + elem_block - 1) // elem_block

    # 1. Row max: m_r = max_c x_{r, c}
    ctx.enqueue_function[
        reduce_rows[RowsLayout=Rows.LayoutType, OutLayout=PerRow.LayoutType, combine=max_combine[dtype], gpu=True]
    ](xs_gpu, row_max_gpu, SIMD[dtype, 1](-1e30), grid_dim=row_blocks, block_dim=row_block)

    # 2. Stabilized exp: tmp_{r, c} = exp(x_{r, c} - m_r)
    ctx.enqueue_function[
        broadcast_op_rows[RowsLayout=Rows.LayoutType, ValuesLayout=PerRow.LayoutType, combine=sub_exp_combine, gpu=True]
    ](xs_gpu, row_max_gpu, tmp_gpu, grid_dim=elem_blocks, block_dim=elem_block)

    # 3. Row sum: s_r = sum_c tmp_{r, c}
    ctx.enqueue_function[
        reduce_rows[RowsLayout=Rows.LayoutType, OutLayout=PerRow.LayoutType, combine=add_combine[dtype], gpu=True]
    ](tmp_gpu, row_sum_gpu, SIMD[dtype, 1](0), grid_dim=row_blocks, block_dim=row_block)

    # 4. Normalize: y_{r, c} = tmp_{r, c} / s_r
    ctx.enqueue_function[
        broadcast_op_rows[RowsLayout=Rows.LayoutType, ValuesLayout=PerRow.LayoutType, combine=div_combine, gpu=True]
    ](tmp_gpu, row_sum_gpu, ys_gpu, grid_dim=elem_blocks, block_dim=elem_block)
    ctx.synchronize()
```
