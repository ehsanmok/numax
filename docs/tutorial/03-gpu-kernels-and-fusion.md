---
title: "3. Your own kernels"
section: Tutorial
order: 3
summary: Map a kernel over a tensor on CPU or GPU, fuse steps to save memory traffic, and give each GPU thread a whole small problem.
---

# Your own kernels

Chapter 2 wrote kernels for one number. Here they run over whole tensors, on either processor. The programs in this chapter need a GPU, except the first.

## Mapping a kernel

`map_kernel` applies a `FloatLike` function to every element. `map_deriv` returns the values and the derivatives from one pass.

```mojo
from numax.prelude import *


def damped[T: FloatLike](x: T) -> T:
    return (-(x * x)).exp() * x.sin()


def main() raises:
    var x = linspace[5, f64](-1.0, 1.0)
    print(map_kernel[damped](x))

    var both = map_deriv[damped](x)
    print(both[1])
```

```text
[-0.3096, -0.3734, 0.0, 0.3734, 0.3096]
[-0.4204, 0.3101, 1.0, 0.3101, -0.4204]
```

On the CPU this uses full-width SIMD and, from 65,536 elements up, every core.

## The same kernel on the GPU

Add `gpu=True` and give it a device tensor.

```mojo
from max.gpu.host import DeviceContext
from numax.prelude import *
from numax.stats import sum


def damped[T: FloatLike](x: T) -> T:
    return (-(x * x)).exp() * x.sin()


def main() raises:
    comptime n = 1 << 20
    var gpu = DeviceContext()
    var x = linspace[n, f32](0.0, 1.0, gpu)
    var y = map_kernel[damped, gpu=True](x)
    print("mean on the device:", sum[gpu=True](y) / n)

    var host = linspace[n, f32](0.0, 1.0)
    print("mean on the host:  ", sum(map_kernel[damped](host)) / n)
```

```text
mean on the device: 0.29469797
mean on the host:   0.29469818
```

## Fusing steps

Each NumPy-style call reads its input from memory and writes its output back. `exp(-(x * x)) * sin(x)` makes five passes and allocates a tensor for each. `damped` makes one.

![Separate array calls make five passes over memory, one kernel makes one](../diagrams/fused-passes.excalidraw.svg)

Each box in the first group reads a tensor and writes a new one. In the single kernel, the intermediate values never leave the thread that computes them.

On a GPU this usually decides the speed. An elementwise kernel does very little arithmetic per byte, so it waits on memory, and halving the passes nearly halves the time. Put the whole expression in one `FloatLike` function when it runs often. [Performance](../performance.md) has the measurements for each processor.

By default each GPU thread handles one element. Building with `-D NUMAX_GPU_LANES=8` gives a thread eight. On a B200 that made large elementwise passes two to four times faster and left small ones unchanged. It is a build option because it was measured only there.

## One small problem per thread

Thousands of small systems should not become thousands of launches. `map_blocks` hands each GPU thread one complete problem, and inside it you call the `Array` versions of the library's routines.

Here 4,096 two-by-two systems are solved in one launch. The input is stored one row per quantity: row 0 holds every `a`, row 1 every `b`, and so on. Neighbouring threads then read neighbouring addresses.

```mojo
from max.gpu.host import DeviceContext
from numax.core.functional import map_blocks
from numax.linalg import cholesky, cholesky_solve
from numax.prelude import *

comptime batch = 4096


def solve_one[
    w: Int
](p: Array[SIMD[f32, w], 5]) -> Array[SIMD[f32, w], 2]:
    """Solve [[a, b], [b, c]] x = [r, s] for one (a, b, c, r, s)."""
    comptime V = SIMD[f32, w]
    var a: Array[V, 4] = [p[0], p[1], p[1], p[2]]
    var rhs: Array[V, 2] = [p[3], p[4]]
    return cholesky_solve[V, 2](cholesky[V, 2](a), rhs)


def main() raises:
    var values = List[Float32](length=5 * batch, fill=0)
    for i in range(batch):
        var t = Float32(i) / batch
        values[0 * batch + i] = 4.0 + t
        values[1 * batch + i] = 1.0
        values[2 * batch + i] = 3.0
        values[3 * batch + i] = 1.0
        values[4 * batch + i] = 2.0

    var gpu = DeviceContext()
    var problems = Static[f32, 5, batch](values^, gpu)
    var answers = zeros[f32, 2, batch](gpu)
    map_blocks[step=solve_one, gpu=True](problems, answers)

    var x = answers.to_host()
    print("first system:", x[0], x[batch])
    print("last system: ", x[batch - 1], x[2 * batch - 1])
```

```text
first system: 0.09090908 0.6363637
last system:  0.07143229 0.64285594
```

Drop `gpu=True` and use host tensors, and the same step runs with one problem per SIMD lane.

## Derivatives inside a kernel

`grad` works in there as well, because by the time the kernel runs it is only arithmetic. This computes a two-variable gradient at a million points.

```mojo
from max.gpu.host import DeviceContext
from numax.core.functional import map_blocks
from numax.prelude import *

comptime batch = 1 << 20


def energy[T: FloatLike](v: Array[T, 2]) -> T:
    return (v[0] * v[1]).exp() + v[0] * v[0]


def slope[w: Int](v: Array[SIMD[f32, w], 2]) -> Array[SIMD[f32, w], 2]:
    # One element per thread, so a lane at a time is the whole vector.
    var out = Array[SIMD[f32, w], 2](fill=0)
    comptime for lane in range(w):
        var at: Array[Float32, 2] = [v[0][lane], v[1][lane]]
        var g = grad[energy](at)
        out[0][lane] = g[0]
        out[1][lane] = g[1]
    return out^


def main() raises:
    var gpu = DeviceContext()
    var points = full[f32, 2, batch](0.5, gpu)
    var slopes = zeros[f32, 2, batch](gpu)
    map_blocks[step=slope, gpu=True](points, slopes)
    var g = slopes.to_host()
    print("at (0.5, 0.5):", g[0], g[batch])
```

```text
at (0.5, 0.5): 1.6420126 0.64201266
```

## Next

[Chapter 4](04-linear-algebra-and-sparse.md) moves from many small matrices to one large one. For reductions, broadcasts and a complete softmax, see [Batched GPU solves](../examples/batched-gpu-solves.md).
