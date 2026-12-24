---
title: Quickstart
section: Start Here
order: 1
summary: Install νMAX and run your first tensor, autodiff, and GPU programs in five minutes.
---

# Quickstart

This guide takes you from a fresh Pixi project to working tensor math, exact forward-mode derivatives, GPU execution, and the seam between `Tensor` and `Array`. Every `mojo` block on this page is compiled in CI by `pixi run doc-check`.

## Install

Add `numax` from [mojo-forge](https://prefix.dev/channels/mojo-forge) to your project's `pixi.toml`:

```toml
[workspace]
channels = [
  "https://prefix.dev/mojo-forge",
  "https://conda.modular.com/max",
  "https://prefix.dev/conda-forge",
]

[dependencies]
numax = ">=0.5.0,<0.6"
```

```bash
pixi install
```

Requires [pixi](https://pixi.sh). `mojo` and `max-core` install as transitive dependencies (`max-core` is governed by the [MAX License](https://www.modular.com/legal/max-license)).

For the latest development version from git (requires `preview = ["pixi-build"]` under `[workspace]`):

```toml
[dependencies]
numax = { git = "https://github.com/ehsanmok/numax.git", branch = "main" }
```

Inside a local clone of `numax` itself, pass `-I .` so Mojo resolves the package from the working tree:

```bash
pixi run mojo -I . examples/basic/npy_interop.mojo
pixi run run examples/basic/npy_interop.mojo   # supplies -I . for you
```

## Your first tensor program

`Static[dtype, *dims]` is a `Tensor` whose shape lives in its type. Factories (`linspace`, `zeros`, `ones`, `eye`) default to the host when you omit the trailing `DeviceContext`.

```mojo
from numax.prelude import *
from numax.stats import sum  # shadows Mojo's builtin sum, so it stays outside prelude


def main() raises:
    var x = linspace[5, f64](0.0, 1.0)
    print(x)

    var y = exp(x) * 2.0 + 1.0
    print(y)
    print(mean(y), sum(y))

    var a = Static[f64, 2, 2]([4.0, 2.0, 2.0, 3.0])
    print(cholesky(a))
    print(a @ a)

    var mask = x > 0.5
    print(mask)
```

When extents are only known at runtime (such as a matrix read from disk), use the `*_dyn` factories to create a `Dynamic[dtype, rank]` tensor:

```mojo
from numax.prelude import *


def main() raises:
    var rows = 3
    var cols = 4
    var m = zeros_dyn[f64, 2](rows, cols)
    print(m.dim[0](), m.dim[1](), m.size())
```

`Tensor` is `Movable`, not `Copyable`. Assigning `var b = a` moves ownership; call `copy(a)` when you want a duplicate buffer.

## Exact derivatives without a second function

Write a function once against the `FloatLike` trait. Calling it with `Float64` computes the value; calling it with `Dual[Float64]` computes both $f(x)$ and $f'(x)$ in one pass using dual-number arithmetic, with no finite-difference step size to tune.

```mojo
from numax import Dual, FloatLike, f64

comptime P = Float64


def f[T: FloatLike](x: T) -> T:
    return x * x.sin()


def main():
    var at = Dual[P].seed(2.0)
    var result = f(at)
    print("f(2)  =", result.value)
    print("f'(2) =", result.deriv)
```

Because `FloatLike` conformers nest, `Gradient[Dual[P], 2]` computes a full $2 \times 2$ Hessian, and `Complex[Dual[P]]` computes holomorphic derivatives.

## Running on a GPU

A `Tensor` owns a MAX `DeviceBuffer` and tracks which device holds it. Pass a `DeviceContext()` as the last argument to any factory, and elementwise math, reductions, `matmul`, `einsum` and FFTs run on that device. Factorizations and solvers need `gpu=True` as well, as in `solve[gpu=True](a, b)`, and raise an error without it.

```mojo
from max.gpu.host import DeviceContext
from numax.prelude import *


def main() raises:
    var gpu = DeviceContext()
    var x = linspace[1024, f32](0.0, 1.0, gpu)
    var y = exp(x)
    var z = y * 2.0
    print(z.on_host(), z.to_host()[1023])
```

Use `f32` (`DType.float32`) on accelerators: Metal has no `float64`, and on CUDA every routine backed by MAX's `matmul` (factorizations, `solve`, `eigh`, `svd`) requires `float32` at MAX 26.8. Calling `to_host()` copies results back to host memory safely on both Metal and CUDA.

## Crossing between `Tensor` and `Array`

Six subpackages (`linalg`, `optimize`, `integrate`, `interpolate`, `fft`, `signal`) overload the same function names across two array types:

- `Tensor` for device-resident arrays and large runtime-shaped problems backed by MAX kernels.
- `Array[T, n]` for small compile-time-sized values in registers that accept any `FloatLike` conformer (`Dual`, `Gradient`, `Compensated`, `Interval`, `Complex`, `Decimal`).

`to_array` and `to_tensor` cross between the two explicitly:

```mojo
from numax.prelude import *

comptime P = Float64


def main() raises:
    var m = eye[3, f64]()
    var lifted = to_array[P](m)
    var chol = cholesky[P, 3](lifted)
    var back = to_tensor[f64, 3, 3](chol)
    print(back)
```

## Choosing imports

- `from numax.prelude import *` brings in `Tensor`, `Static`, `Dynamic`, `f32`/`f64`, the conformers, elementwise math, and the common entry points. It intentionally omits names that shadow Mojo builtins (`sum`, `prod`, `min`, `max`, `abs`, `all`, `any`, `round`, `copysign`) and the distribution namespaces (`norm`, `gamma`, `beta`, and siblings).
- `from numax import ...` reaches the full flat public surface.
- `from numax.linalg import ...` (or any other subpackage) scopes imports to one subsystem.
- `numax.ndimage` is always imported by subpackage (`from numax.ndimage import gaussian_filter`) so its n-d `convolve` and `correlate` never collide with `numax.signal`.

## Next steps

- Want to learn the library in order? Start the [tutorial](tutorial/01-tensors-and-devices.md).
- Coming from Python? Read [Coming from NumPy and SciPy](coming-from-numpy-scipy.md).
- Want to understand memory layouts, views, and `map_blocks`? Read [Tensors and devices](concepts/tensors-and-devices.md).
- Ready to solve domain problems? Jump to [Linear algebra](guides/linear-algebra.md), [Optimization](guides/optimization.md), or [FFTs and signal processing](guides/fft-and-signal-processing.md).
