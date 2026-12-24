---
title: Moving from 0.4 to 0.5
section: Reference
order: 6
summary: What changed between numax 0.4 and 0.5, what to edit, and which results may differ.
---

# Moving from 0.4 to 0.5

Version 0.5 needs the same toolchain as 0.4: Mojo 1.3 and `max-core` 26.8. Most programs need one edit, removing `Plain`.

## Edits you have to make

### `Plain` is gone

Mojo 1.3 lets a library add a trait to an existing type, so `Float64`, `Float32` and `SIMD[dtype, w]` are `FloatLike` themselves. Drop the wrapper and the `.v` that unwrapped it.

| 0.4 | 0.5 |
|---|---|
| `Plain[f64, 1](2.0)` | `Float64(2.0)` |
| `Plain[f32, 8]` | `SIMD[f32, 8]` |
| `Plain[dtype, 1]`, generic over `dtype` | `Scalar[dtype]` |
| `f(x).v` | `f(x)` |
| `Dual[Plain[f64, 1]]` | `Dual[Float64]` |
| `Gradient[Plain[f64, 1], 3]` | `Gradient[Float64, 3]` |
| `from numax.core.plain import Plain` | delete the line |

Kernels written as `def f[T: FloatLike](x: T) -> T` do not change.

```mojo
from numax import Dual, FloatLike


def f[T: FloatLike](x: T) -> T:
    return x * x.sin()


def main() raises:
    print(f(2.0))
    print(f(Dual[Float64].seed(2.0)))
```

In code that is generic over a SIMD type, write `T(1)` or a literal for constants rather than `.one()` or `.constant()` on the concrete type. Those methods come from numax's extension of `SIMD`, and Mojo finds them only once something in the module has asked for the conformance. Inside a `FloatLike` kernel they always work.

### One tensor as both input and output

`softmax`, `map_threaded`, `map_blocks` and the axis reductions used to accept the same tensor as source and destination. That is now a compile error. Write to a second tensor, or use the form that returns its result.

### `einsum` subscripts

An output index that is repeated, or that appears in no operand, raises an error as NumPy does. It used to return a wrong answer.

### Host routines and device tensors

A factorization or solver called without `gpu=True` on a device tensor used to abort the process. It now raises an error that names both fixes: pass `gpu=True`, or move the tensor with `.cpu()`.

## Results that may differ

- **Sparse eigenvalues.** `eigsh` and `eigs` now set `converged` from the residual of each pair and honor `tol`. It used to be `True` whatever happened. Code that checks it may start to see `False` for the same matrix and the same values.
- **GPU factorizations** are more accurate on NVIDIA parts that multiply in TF32. `solve` on a random system of order 1024 used to leave a relative residual of 0.73 on a B200 and now leaves 0.0012, matching the host.
- **`qr_factor` and `lstsq` on the host** use a block of 48 columns instead of 16. The factors agree to rounding. Pass `block=16` for the old split.

## Code you can delete

None of this is required.

**Step functions around a kernel.** `map_kernel` takes the `FloatLike` function itself, and `map_deriv` returns values and derivatives from one pass.

**Seeding loops.** `deriv`, `grad`, `value_and_grad`, `jacobian`, `hvp`, `hessian` and `grad_struct` replace hand-written `Dual` and `Gradient` set-up. For several inputs they are faster as well, because the compiler differentiates the kernel in reverse.

**Printing field by field.** The SciPy-style result structs can be printed whole.

```mojo
from numax.prelude import *


def bump[T: FloatLike](x: T) -> T:
    return (-(x * x)).exp()


def bowl[T: FloatLike](v: Array[T, 2]) -> T:
    return v[0] * v[0] + T.constant(3.0) * v[1] * v[1]


def main() raises:
    var x = linspace[3, f64](0.0, 1.0)
    var values = map_kernel[bump](x)
    var both = map_deriv[bump](x)
    print(values, both[1])

    var start: Array[Float64, 2] = [1.0, 1.0]
    print(grad[bowl](start)[1])
    print(minimize[2, bowl](start))
```

```text
[1.0, 0.7788, 0.3679] [0.0, -0.7788, -0.7358]
6.0
ArrayMinimizeResult(x=[1.1565733216743684e-11, 1.0007646762755927e-10], f_x=3.0179664303270644e-20, grad_norm=6.004588057653556e-10, iterations=8, converged=True)
```

## New build option

`-D NUMAX_GPU_LANES=8` gives each GPU thread eight elements in elementwise launches. It helps large arrays on a B200, and the default of one was best on an A10G and on Metal. See [Performance](performance.md).

## Working on numax itself

`pixi run test <file or directory>` replaces the `test-*` tasks. Every build passes `--Werror`. pixi 0.85 or later is required.
