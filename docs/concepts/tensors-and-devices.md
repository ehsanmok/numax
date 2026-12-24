---
title: Tensors and devices
section: Core Concepts
order: 1
summary: Static and Dynamic tensors, zero-copy TensorView slices, auto-device dispatch, custom GPU kernels, and complete runnable examples.
---

# Tensors and devices

νMAX represents dense arrays with one owning struct, `Tensor`, built directly on MAX's `DeviceBuffer` and `TileTensor`. There is no separate CPU array type and GPU array type, and no separate static array type and dynamic array type.

## The four array types in νMAX

| Type | Owns memory | Shape representation | Where you encounter it |
|---|---|---|---|
| `Tensor` (`Static`, `Dynamic`) | Yes (MAX `DeviceBuffer`) | Layout type: compile-time or runtime per axis | Every NumPy- and SciPy-named `Tensor` routine |
| `ComplexTensor` (`StaticComplex`, `DynamicComplex`) | Yes (SoA `re` and `im` `Tensor`s) | Same layout model as `Tensor` | FFTs, complex linear algebra (`eig`, `vdot`), signal processing |
| `TensorView` | No (borrows a `TileTensor` + device) | Inherited from the viewed slice or sub-block | Zero-copy slices `a[1:3, :]`, `a.block[r, c](i, j)`, and `TensorLike` routines |
| `Array[T, n]` | Value in registers | Compile-time element count `n` | Differentiable register-tier algorithms and per-thread GPU kernels |

`TileTensor` itself appears at the MAX interop boundary via `.tile()`, which borrows the tensor at the mutability of the binding. Public νMAX functions accept both `Tensor` and `TensorView` through the `TensorLike` trait.

## `Static` vs `Dynamic` layouts

`Static[f64, 2, 3]` and `Dynamic[f64, 2]` are type aliases for the same `Tensor` struct parameterized by two MAX layouts:

- `Static[dtype, *dims]` stores extents in the type (`row_major[2, 3]()`). Use it when shapes are known at compile time or when launching custom kernels with `map` or `map_blocks`.
- `Dynamic[dtype, rank]` stores extents as runtime integers (`row_major(Coord(r, c))`). Use it for shapes loaded from `.npy` files, data-dependent outputs (`nonzero`, `unique`, `extract`), or variable problem sizes.

Convert between them without copying memory:

```mojo
from numax.prelude import *

def main() raises:
    var s = ones[f64, 2, 3]()
    var d = s^.as_dynamic()        # Dynamic[f64, 2], zero copy
    var back = d^.as_static[2, 3]() # raises if runtime extents != (2, 3)
    print(back)
```

Parameters on `Tensor` and `Static` are positional (`Static[f32, 2, 3]`, never `Static[dtype=f32, ...]`).

## Creation and shape manipulation

**Source:** [`examples/basic/array_creation.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/basic/array_creation.mojo)
**Run:** `pixi run example-array-creation`

Factories (`zeros`, `ones`, `full`, `eye`, `linspace`, `arange_n`) build an owned `Tensor`, while `transpose`, `squeeze`, `stack`, `reshape`, `ravel`, `concatenate`, and `split` rearrange shapes:

```mojo
from max.gpu.host import DeviceContext
from numax.core.tensor import (
    arange_n, concatenate, eye, full, linspace, ones,
    ravel, reshape, split, squeeze, stack, transpose, zeros,
)

comptime dtype = DType.float32

def main() raises:
    var ctx = DeviceContext.cpu()

    # Creation
    var z = zeros[dtype, 2, 3](ctx)
    var o = ones[dtype, 4](ctx)
    var f = full[dtype, 3](7, ctx=ctx)
    var identity = eye[3, dtype](ctx)
    var ls = linspace[5, dtype](0, 1, ctx=ctx)

    # Transpose, squeeze, and stack
    var m = reshape[rows=2, cols=3](arange_n[6, dtype](ctx=ctx))
    var mt = transpose(m)                     # (2, 3) -> (3, 2)

    var row = full[dtype, 1, 4](0, ctx=ctx)
    for i in range(4):
        row[0, i] = Scalar[dtype](i)
    var sq = squeeze(row)                     # (1, 4) -> (4,)

    var a = linspace[3, dtype](0, 2, ctx=ctx)
    var b = linspace[3, dtype](10, 12, ctx=ctx)
    var st = stack(a, b)                      # two (3,) -> (2, 3)

    # Reshape, ravel, concatenate, and split round trips
    var r = arange_n[6, dtype](ctx=ctx)
    var grid = reshape[rows=2, cols=3](r)
    var back = ravel(grid)                    # back to (6,)

    var left = arange_n[3, dtype](ctx=ctx)
    var right = arange_n[2, dtype](100, ctx=ctx)
    var joined = concatenate(left, right)     # [0, 1, 2, 100, 101]
    var parts = split[at=3](joined)           # ([0, 1, 2], [100, 101])
    print("split head:", parts[0][0], parts[0][1], parts[0][2])
    print("split tail:", parts[1][0], parts[1][1])
```

## Zero-copy sub-blocks with `TensorView` and `TensorLike`

**Source:** [`examples/intermediate/borrowed_views.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/intermediate/borrowed_views.mojo)
**Run:** `pixi run example-borrowed-views`

Every routine in the `Tensor` tier accepts its inputs through the `TensorLike` trait (`numax.core.tensorlike`), which both `Tensor` and `TensorView` implement. A `TensorView` borrows a `TileTensor` plus its device residency, so you can factor a leading $2 \times 2$ block of a $4 \times 4$ matrix in place with no copy, sum a single row slice, write through a view directly into the parent buffer, or write generic helpers once against `TensorLike`:

```mojo
from numax.core.tensor import Static, arange_n, reshape, zeros
from numax.core.elementwise import exp
from numax.core.tensorlike import TensorLike, TensorView, dim
from numax.linalg import cholesky, det, solve
from numax.stats import mean, sum

comptime f64 = DType.float64


def largest_row_mean[
    T: TensorLike
](a: T) raises -> Float64 where (
    T.LayoutType.rank == 2 and T.LayoutType.all_dims_known
):
    """Works unchanged for both owned Tensor and borrowed TensorView."""
    var v = a.to_host()
    var best = Float64(0)
    for r in range(dim[T, 0]):
        var acc = Float64(0)
        for c in range(dim[T, 1]):
            acc += Float64(v[r * dim[T, 1] + c])
        var row_mean = acc / Float64(dim[T, 1])
        if r == 0 or row_mean > best:
            best = row_mean
    return best


def main() raises:
    # A 4x4 matrix whose leading 2x2 quadrant [[4, 2], [2, 3]] is SPD
    var big = zeros[f64, 4, 4]()
    big[0, 0] = 4.0
    big[0, 1] = 2.0
    big[1, 0] = 2.0
    big[1, 1] = 3.0
    for i in range(4):
        for j in range(4):
            if i >= 2 or j >= 2:
                big[i, j] = Float64(10 * i + j)

    # 1. Factor and solve against the leading 2x2 quadrant with no copy
    var block = big.block[2, 2](0, 0)
    print(cholesky(block))  # [[2, 0], [1, sqrt(2)]]
    var rhs = Static[f64, 2]([1.0, 2.0], big.context())
    print("solve(block, [1, 2]):", solve(block, rhs))  # [-0.125, 0.75]
    print("det(block):", det(block))                   # 8.0

    # 2. Slice a single row and run reductions or elementwise math on it
    var m = reshape[rows=3, cols=4](arange_n[12, f64]())
    var row1 = m[1:2]
    print("sum(row 1):", sum(row1), " mean(row 1):", mean(row1))

    # 3. Writing through a TensorView mutates the parent buffer directly
    var corner = big.block[2, 2](1, 1)
    corner.copy_from_host([-1.0, -1.0, -1.0, -1.0])
    print(big)

    # 4. Call one generic TensorLike function on both Tensor and TensorView
    var whole = m.block[3, 4](0, 0)
    print("largest row mean:", largest_row_mean(m), largest_row_mean(whole))
```

Always bind slices (`var v = a[1:3]`) before passing them to operators or routines, and call `copy(v)` whenever an algorithm needs a contiguous buffer.

## Device residency and auto-dispatch

Every `Tensor` records whether its `DeviceBuffer` lives on the host or on an accelerator.

![Device dispatch flow](../diagrams/device-dispatch.excalidraw.svg)

- Pass `ctx=DeviceContext()` as the final argument of any factory to allocate on the default accelerator (CUDA or Metal).
- Move existing tensors with `.gpu(ctx)`, `.cpu()`, or `.to(ctx)`.
- Call `to_host()` or `copy_from_host()` for bulk host reads and writes. Direct pointer dereferencing on a CUDA device buffer segfaults.
- Elementwise math, reductions, `matmul`, `einsum`, FFTs and sparse products run on the tensor's device by themselves. Factorizations, solvers and the other blocked routines take `gpu=True`, and raise an error if they are handed a device tensor without it.
- Where an operation can fall back to the host, configure what it says with `set_fallback("warn")` (default), `set_fallback("silent")`, or `set_fallback("raise")`.

### Device precision rules

On accelerators, use `f32` (`DType.float32`):

- Apple Metal hardware has no `float64`.
- On CUDA at MAX 26.8, every routine backed by `linalg.matmul` (factorizations, `solve`, `eigh`, `svd`, `schur`, `einsum`) supports `float32` on device. Elementwise math at `float64` falls back to the host with a notice; a matrix routine raises, and `.cpu()` moves the tensor.
- On CUDA, `float32` `sin`, `cos`, and `log` inside device kernels use hardware approximations (about $10^{-6}$ absolute error for `cos`).

## One `Tensor` type across CPU and GPU

**Source:** [`examples/advanced/unified_tensor_gpu.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/advanced/unified_tensor_gpu.mojo)
**Run:** `pixi run example-unified-tensor-gpu` (requires a Metal or CUDA GPU)

This example runs one tensor type across host and accelerator for four distinct patterns: custom `map_kernel[gpu=True]`, NumPy-named elementwise math and comparisons (`exp[gpu=True]`, `greater[gpu=True]`), device-side MAX monoid reductions (`sum[gpu=True]`), and runtime-shaped `Dynamic` tensors on GPU (`exp[gpu=True]` and `norm.cdf[gpu=True]`):

```mojo
from max.gpu.host import DeviceContext

from numax import exp, gaussian, greater, map_kernel
from numax.core.tensor import linspace, zeros
from numax.stats import norm
from numax.stats import sum as tensor_sum

comptime dtype = DType.float32
comptime n = 1024


def main() raises:
    var cpu = DeviceContext.cpu()
    var gpu = DeviceContext()

    # 1. Custom FloatLike kernel on both devices from one call
    var cpu_xs = linspace[n, dtype](-2.0, 2.0, ctx=cpu)
    var cpu_ys = map_kernel[gaussian](cpu_xs)

    var gpu_xs = linspace[n, dtype](-2.0, 2.0, ctx=gpu)
    var gpu_ys = map_kernel[gaussian, gpu=True](gpu_xs)
    # Host and GPU outputs agree within 1 float32 ulp (~1.2e-7)

    # 2. NumPy-named elementwise math, boolean comparisons, and MAX reductions on GPU
    var device_exp = exp[gpu=True](gpu_xs)
    var gpu_zero = zeros[dtype, n](gpu)
    var device_mask = greater[gpu=True](gpu_xs, gpu_zero)  # DType.bool on GPU
    var device_sum = tensor_sum[gpu=True](gpu_xs)          # only scalar returns to host

    # 3. Runtime-shaped Dynamic tensors on GPU: max.algorithm.elementwise computes
    #    the launch grid from a runtime Coord, so no static shape is needed here
    var dyn_xs = linspace[n, dtype](-2.0, 2.0, ctx=gpu).as_dynamic()
    var dyn_exp = exp[gpu=True](dyn_xs)
    var dyn_cdf = norm.cdf[gpu=True](dyn_xs, Scalar[dtype](0.0), Scalar[dtype](1.0))
    print("dynamic shape:", dyn_xs.dim_at(0), "device sum:", device_sum)
```

## Custom kernels with `map`, `reduce`, and `map_blocks`

`numax.core.functional` drives any non-capturing `FloatLike` kernel across a `TileTensor` with one compile-time `gpu: Bool` flag:

- `map_kernel[f]` and `map_deriv[f]` take a `FloatLike` kernel and a tensor, allocate the result and run on the CPU or, with `gpu=True`, the GPU. Start here.
- `map[step=..., gpu=...]` is the raw-SIMD primitive under them, for a caller that owns the destination or the launch. It maps a unary or binary kernel elementwise over any rank (auto-coalescing static layouts) with optional thread coarsening (`width=4`).
- `map_threaded[step=...]` spreads a CPU walk across cores via `max.algorithm.elementwise`.
- `reduce`, `reduce_rows`, `reduce_axis`, `broadcast_op_rows`, and `broadcast_op_axis` run parallel reductions and row/axis broadcasts.
- `map_blocks` maps an entire small problem per SIMD lane on CPU or per thread on GPU in structure-of-arrays `(k, batch)` layout.

For complete GPU walkthroughs of `map_blocks` (4,096 $4 \times 4$ Cholesky solves + `Dual` sensitivities), thread-coarsened `map[gpu=True]`, and a 4-kernel GPU softmax built on `reduce_rows` + `broadcast_op_rows`, see [Batched GPU solves, softmax, and custom kernels](../examples/batched-gpu-solves.md).
