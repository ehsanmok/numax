---
title: "2. One function, many answers"
section: Tutorial
order: 2
summary: Write a FloatLike kernel once, then get values, gradients, Hessians, enclosures and extra precision from it.
---

# One function, many answers

A numerical function in νMAX is written against the `FloatLike` trait instead of a concrete number type. What you call it with decides what comes back.

## Write it once

`Float64` is `FloatLike` already, so there is nothing to wrap.

```mojo
from numax.prelude import *


def damped[T: FloatLike](x: T) -> T:
    return (-(x * x)).exp() * x.sin()


def main() raises:
    print("value:     ", damped(0.5))
    print("derivative:", deriv[damped](0.5))
    print("second:    ", second_deriv[damped](0.5))

    var eight = SIMD[f32, 8](0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75)
    print("8 at once: ", damped(eight))
```

```text
value:      0.37337698488938337
derivative: 0.3100850015206486
second:     -2.1136779425988306
8 at once:  [0.0, 0.23241451, 0.373377, 0.3883861, 0.30955988, 0.19891798, 0.105135195, 0.046021633]
```

The derivatives are exact to rounding. No step size is involved.

Two rules keep a kernel generic. Build constants with `T.constant(2.0)`, and never branch on a `T`, because it may hold several SIMD lanes that disagree. `max_of`, `min_of` and `blend` in `numax.core.numeric` choose between values without branching.

## Several inputs

For a function of several variables, take an `Array[T, n]`.

```mojo
from numax.prelude import *


def rosenbrock[T: FloatLike](v: Array[T, 2]) -> T:
    var a = T.one() - v[0]
    var b = v[1] - v[0] * v[0]
    return a * a + T.constant(100.0) * b * b


def main() raises:
    var at: Array[Float64, 2] = [-1.2, 1.0]
    var g = grad[rosenbrock](at)
    print("gradient:", g[0], g[1])

    var h = hessian[rosenbrock](at)
    print("hessian: ", h[0], h[1], h[2], h[3])

    var direction: Array[Float64, 2] = [1.0, 0.0]
    var hv = hvp[rosenbrock](at, direction)
    print("H @ e0:  ", hv[0], hv[1])
```

```text
gradient: -215.59999999999997 -87.99999999999999
hessian:  1330.0 480.0 480.0 200.0
H @ e0:   1330.0 480.0
```

These run no tape. The compiler records `rosenbrock` once, differentiates the recording in reverse, removes what is shared or constant, and unrolls the rest into plain arithmetic. That is why the same call works inside a GPU kernel.

Two cases fall back to carrying partials forward with `Gradient`: a derivative longer than 512 operations, and a kernel that takes `sin`, `cos` or `erfc` of a literal constant. The answer is the same and it takes longer. `deriv` and `second_deriv` always use `Dual`, which was as fast as the recording for one input.

## Named parameters

Model parameters usually have names. `grad_struct` differentiates with respect to every field of type `T` in a struct and returns the partials in the same fields.

```mojo
from numax import FloatLike, value_and_grad_struct


@fieldwise_init
struct Line[T: FloatLike](Copyable):
    var slope: Self.T
    var offset: Self.T


def loss[T: FloatLike](p: Line[T]) -> T:
    # One observation: y = 5 at x = 2.
    var miss = p.slope * T.constant(2.0) + p.offset - T.constant(5.0)
    return miss * miss


def main() raises:
    var line = Line[Float64](slope=1.0, offset=2.0)
    var value, g = value_and_grad_struct[Line, loss](line)
    print("loss:", value)
    print("d/dslope:", g.slope, " d/doffset:", g.offset)
```

```text
loss: 1.0
d/dslope: -4.0  d/doffset: -2.0
```

## Other number types

The derivative is one of several answers. The same function also accepts these:

```mojo
from numax import Compensated, Complex, Decimal, FloatLike, Interval


def poly[T: FloatLike](x: T) -> T:
    """(x - 1)^3, expanded. Near 1 the terms nearly cancel."""
    return x * x * x - T.constant(3.0) * x * x + T.constant(3.0) * x - T.one()


def main() raises:
    comptime near = Float32(1.001)

    print("f32:        ", poly(near))
    print("compensated:", poly(Compensated[DType.float32, 1](near, 0)).value)
    print("f64:        ", poly(Float64(near)))

    print("interval:   ", poly(Interval[Float64](Float64(0.9), Float64(1.1))))
    print("complex:    ", poly(Complex[Float64](1.0, 1.0)))
    print("decimal:    ", poly(Decimal[1, 6].constant(1.1)))
```

```text
f32:         0.0
compensated: 1.0001315e-09
f64:         1.0001404149306836e-09
interval:    [-1.2010000000000005, 1.2010000000000005]
complex:     0.0 + -1.0i
decimal:     0.001
```

In `f32` the cancellation leaves no correct digits. `Compensated` carries the rounding error alongside the value and recovers the answer using only `float32` arithmetic, which matters on a device with no `float64`.

`Interval` returns bounds that contain every possible result. They are wide here because the expression mentions `x` four times and interval arithmetic cannot know it is the same `x`.

![One FloatLike kernel used with several number types and with compile-time derivatives](../diagrams/composable-types-pipeline.excalidraw.svg)

The diagram collects the chapter so far. The upper paths pick a type for `T`, which changes what a call returns. The lower path is `grad` and its relatives, which record the kernel at compile time. `map_kernel` and `map_deriv` in the diagram are the subject of the next chapter.

## Through whole algorithms

The small-array versions of the library's algorithms are `FloatLike` too, so you can differentiate through a solver. This asks how the determinant and the first Cholesky entry respond to one matrix entry.

```mojo
from numax.prelude import *


def main() raises:
    var m = Static[f64, 2, 2]([4.0, 2.0, 2.0, 3.0])
    var a = to_array[Dual[Float64]](m)
    a[0] = Dual[Float64].seed(4.0)  # differentiate with respect to m[0, 0]

    var d = det[Dual[Float64], 2](a)
    print("det:", d.value, " d(det)/d(m00):", d.deriv)

    var factor = cholesky[Dual[Float64], 2](a)
    print("L00:", factor[0].value, " d(L00)/d(m00):", factor[0].deriv)
```

```text
det: 8.0  d(det)/d(m00): 3.0
L00: 2.0  d(L00)/d(m00): 0.25
```

`to_array` and `to_tensor` cross between a `Tensor` and an `Array`. Arrays are for small sizes fixed at compile time, up to about 64.

## Next

[Chapter 3](03-gpu-kernels-and-fusion.md) maps these kernels over whole tensors, on the CPU and the GPU. The reference for the number types is [Composable numeric types](../concepts/composable-types.md).
