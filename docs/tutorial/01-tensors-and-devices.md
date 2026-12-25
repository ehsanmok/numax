---
title: "1. Tensors and devices"
section: Tutorial
order: 1
summary: Build tensors with compile-time and runtime shapes, slice them without copying, broadcast, and move work to the GPU.
---

# Tensors and devices

This chapter covers the one array type the rest of νMAX works on. By the end you can create a tensor, view part of it, compute with it, and run the same lines on a GPU.

Each program in the tutorial is complete. Save it as `file.mojo` and run `pixi run mojo file.mojo` in a project that depends on `numax`, or `pixi run run file.mojo` inside a clone. The output under each one comes from running it.

## Shapes known at compile time

`Static[dtype, *dims]` puts the shape in the type, so a mismatched `matmul` is a compile error rather than an exception.

```mojo
from numax.prelude import *


def main() raises:
    var a = Static[f64, 2, 2]([4.0, 2.0, 2.0, 3.0])
    var x = linspace[4, f64](0.0, 3.0)

    print(a @ a)
    print(exp(x) * 2.0 + 1.0)
    print(mean(x), x > 1.5)
```

```text
[[20.0, 14.0],
 [14.0, 13.0]]
[3.0, 6.4366, 15.7781, 41.1711]
1.5 [False, False, True, True]
```

Shapes are positional parameters: write `Static[f64, 2, 2]`, not `Static[dtype=f64, ...]`. The prelude leaves out `sum`, `min`, `max` and other names that would replace a Mojo builtin in your file. Import those from `numax.stats` or `numax` when you want them.

## Shapes known at run time

A matrix read from a file has a shape the compiler cannot know. `Dynamic[dtype, rank]` fixes only the rank. It is the same `Tensor` struct with a different layout, and the two convert without copying.

```mojo
from numax.prelude import *


def main() raises:
    var rows = 3
    var m = ones_dyn[f64, 2](rows, rows + 1)
    print(m.dim_at(0), m.dim_at(1), m.size())

    var fixed = m^.as_static[3, 4]()  # raises if the extents differ
    var again = fixed^.as_dynamic()
    print(again.dim_at(1))
```

```text
3 4 12
4
```

The `^` hands the buffer over. A `Tensor` is movable but not implicitly copyable, so a duplicate is always spelled `copy(a)`.

## Views

Slicing returns a `TensorView`, which borrows the parent's memory. Every routine that takes a `Tensor` also takes a view.

```mojo
from numax.prelude import *
from numax.stats import sum


def main() raises:
    var grid = reshape[rows=3, cols=4](arange_n[12, f64]())

    var middle = grid[1:2]
    print("row 1 sums to", sum(middle))

    # Factor the leading 2x2 block where it sits.
    var a = eye[4, f64]()
    a[0, 0] = 4.0
    a[0, 1] = 2.0
    a[1, 0] = 2.0
    a[1, 1] = 3.0
    var corner = a.block[2, 2](0, 0)
    print("det of the block:", det(corner))

    # Writing through a view writes the parent.
    var tail = a.block[2, 2](2, 2)
    tail.copy_from_host([7.0, 0.0, 0.0, 7.0])
    print(a[2, 2], a[3, 3])
```

```text
row 1 sums to 22.0
det of the block: 8.0
7.0 7.0
```

Bind a slice to a name before using it, as above. When something needs contiguous memory, `copy(view)` gives you an owned tensor.

## Broadcasting

Operators follow NumPy's rule: a dimension of extent 1 stretches to match the other operand.

```mojo
from numax.prelude import *


def main() raises:
    var column = Static[f64, 3, 1]([10.0, 20.0, 30.0])
    var row = Static[f64, 1, 4]([1.0, 2.0, 3.0, 4.0])
    print(column + row)

    var counts = Static[i32, 3]([1, 2, 3])
    print(astype[f64](counts) * 0.5)
```

```text
[[11.0, 12.0, 13.0, 14.0],
 [21.0, 22.0, 23.0, 24.0],
 [31.0, 32.0, 33.0, 34.0]]
[0.5, 1.0, 1.5]
```

Operators never convert between dtypes, so mixing `i32` and `f64` needs the `astype` shown here.

## Running on a GPU

Pass a `DeviceContext()` as the last argument of a factory and the tensor lives on the accelerator. Elementwise math, reductions, `matmul` and FFTs then run where their operands are.

```mojo
from max.gpu.host import DeviceContext
from numax.prelude import *
from numax.stats import sum


def main() raises:
    var gpu = DeviceContext()
    var x = linspace[1024, f32](0.0, 1.0, gpu)
    var y = exp(x) * 2.0
    print("on the host:", y.on_host())
    print("sum:", sum(y))

    var back = y.to_host()  # a List in host memory
    print("last element:", back[1023])
```

```text
on the host: False
sum: 3519.3232
last element: 5.4365635
```

Read device results with `to_host()`. Indexing a device tensor element by element would cost a transfer each time.

Use `f32` on accelerators. Metal has no `float64`, and on CUDA the routines built on MAX's `matmul` accept only `float32`. Factorizations and solvers do not follow the tensor. They take `gpu=True`, and raise an error if they get a device tensor without it.

An elementwise operation that cannot run on the device, such as `exp` at `float64`, runs on the host and prints a notice. `set_fallback("raise")` turns the notice into an error, which is useful while tuning.

You can also choose the device at compile time. `exp[gpu=True](x)` always asks for the device, whatever the operand.

![How a call decides between the device and the host](../diagrams/device-dispatch.excalidraw.svg)

For elementwise math, reductions, `matmul` and FFTs, start at the `gpu` parameter. If you leave it out, the call follows its operand. If you give it and the operand lives elsewhere, the call runs on the host or raises, as `set_fallback` says.

## Next

[Chapter 2](02-floatlike-and-autodiff.md) writes a function once and gets its derivative, its error bounds and its value in higher precision. For the full tensor reference, read [Tensors and devices](../concepts/tensors-and-devices.md).
