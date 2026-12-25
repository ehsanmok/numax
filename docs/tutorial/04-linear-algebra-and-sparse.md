---
title: "4. Linear algebra, dense and sparse"
section: Tutorial
order: 4
summary: Solve systems, factor once and reuse, take eigenvalues and SVDs, contract with einsum, and use iterative solvers on sparse matrices.
---

# Linear algebra, dense and sparse

## Solving a system

`solve` handles a general square matrix, `cholesky` a symmetric positive definite one, and `lstsq` a tall one.

```mojo
from numax.prelude import *


def main() raises:
    var a = Static[f64, 3, 3]([4.0, 1.0, 1.0, 1.0, 3.0, 0.5, 1.0, 0.5, 2.0])
    var b = Static[f64, 3]([6.0, 4.5, 3.5])

    var x = solve(a, b)
    print("solve:   ", x)
    print("residual:", nrm2(matvec(a, x) - b))

    # Factor once, then reuse the factor for each right-hand side.
    var factor = cholesky(a)
    print("cholesky:", cholesky_solve(factor, b))
    var other = Static[f64, 3]([1.0, 0.0, 0.0])
    print("again:   ", cholesky_solve(factor, other))

    # A straight-line fit: four observations, two unknowns.
    var design = Static[f64, 4, 2]([1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0])
    var seen = Static[f64, 4]([1.0, 3.0, 5.0, 7.0])
    print("lstsq:   ", lstsq(design, seen))
```

```text
solve:    [1.0, 1.0, 1.0]
residual: 0.0
cholesky: [1.0, 1.0, 1.0]
again:    [0.3026, -0.0789, -0.1316]
lstsq:    [1.0, 2.0]
```

Factoring costs $O(n^3)$ and each solve after it $O(n^2)$, so keep the factor when several right-hand sides share a matrix. Avoid `inverse` for this purpose. It is slower and less accurate.

## Eigenvalues and singular values

`eigh` is for symmetric matrices and returns ascending eigenvalues. `eigvals` accepts any square matrix, so its answers are complex.

```mojo
from numax.prelude import *


def main() raises:
    var a = Static[f64, 3, 3]([2.0, -1.0, 0.0, -1.0, 2.0, -1.0, 0.0, -1.0, 2.0])
    var e = eigh(a)
    print("eigenvalues:", e.values)

    # A V = V diag(w), checked through the reconstruction.
    var rebuilt = e.vectors @ diag(e.values) @ transpose(e.vectors)
    print("max error is small:", allclose(rebuilt, a, atol=1e-12))

    print("singular values:", svdvals(a))
    print("condition number:", cond(a))

    var turn = Static[f64, 2, 2]([0.0, -1.0, 1.0, 0.0])
    var w = eigvals(turn)
    print("rotation:", w.re, w.im)
```

```text
eigenvalues: [0.5858, 2.0, 3.4142]
max error is small: True
singular values: [3.4142, 2.0, 0.5858]
condition number: 5.828427124746192
rotation: [0.0, 0.0] [1.0, -1.0]
```

## Contractions

`einsum` takes the subscripts and the rank of the result at compile time, so a malformed expression does not build. Contractions that amount to a matrix product are handed to MAX's `matmul`.

```mojo
from numax.prelude import *


def main() raises:
    var a = Static[f64, 2, 3]([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    var b = Static[f64, 3, 2]([1.0, 0.0, 0.0, 1.0, 1.0, 1.0])

    print(einsum["ij,jk->ik", 2](a, b))
    print("trace of the product:", einsum["ij,ji->", 1](a, b)[0])
    print("row sums:", einsum["ij->i", 1](a))
```

```text
[[4.0, 5.0],
 [10.0, 11.0]]
trace of the product: 15.0
row sums: [6.0, 15.0]
```

## Large problems on the GPU

The same names run on a device tensor with `gpu=True`. Use `f32`.

```mojo
from max.gpu.host import DeviceContext
from numax.prelude import *


def main() raises:
    comptime n = 512
    var gpu = DeviceContext()

    # Diagonally dominant, so positive definite.
    var a = ones[f32, n, n](gpu) + eye[n, f32](gpu) * Float32(n)
    var b = ones[f32, n](gpu)

    var x = cholesky_solve[gpu=True](cholesky[gpu=True](a), b)
    print("on the host:", x.on_host())
    print("x[0]:", x.to_host()[0], " exact:", 1.0 / Float64(2 * n))
```

```text
on the host: False
x[0]: 0.0009765579  exact: 0.0009765625
```

These factorizations run a small panel at a time and give the rest of the work to `matmul`, so they start to pay at a few hundred rows. Below that, stay on the host, or use the batched kernels from [chapter 3](03-gpu-kernels-and-fusion.md) if there are many. cuSOLVER is still ahead of νMAX on every dense factorization measured on a B200. [Performance](../performance.md) has the numbers.

MAX multiplies `float32` matrices on recent NVIDIA GPUs in a reduced-precision mode (TF32) unless told otherwise. νMAX's factorizations avoid it where accuracy depends on it, but a plain `a @ b` uses it. `matmul[use_tf32=False](a, b)` gives a closer product in three times the time, and `inner` and `einsum` take the same parameter. Setting `NVIDIA_TF32_OVERRIDE=0` in the environment turns TF32 off for the whole process.

## Sparse matrices

A large matrix that is mostly zero belongs in a `CSRMatrix`. This one is the second-difference operator on 200 points.

```mojo
from numax.prelude import *
from numax.sparse import cg, eigsh, spdiags, spmv, spsolve


def main() raises:
    var n = 200
    var below = List[Float64](length=n - 1, fill=-1.0)
    var middle = List[Float64](length=n, fill=2.1)
    var above = List[Float64](length=n - 1, fill=-1.0)
    var a = spdiags[f64]([below^, middle^, above^], [-1, 0, 1], n, n)

    var truth = ones_dyn[f64, 1](n)
    var b = spmv(a, truth)

    var iterative = cg(a, b, tol=1e-10, jacobi=True)
    print("cg converged:", iterative.converged, "in", iterative.iterations)
    print("x[100]:", iterative.x[100])

    var direct = spsolve(a, b)
    print("direct x[100]:", direct[100])

    var top = eigsh(a, k=2, which="LA")
    print("largest eigenvalue:", top.eigenvalues[0], top.converged)
```

```text
cg converged: True in 74
x[100]: 0.9999999999586899
direct x[100]: 1.0
largest eigenvalue: 4.096021086206699 False
```

Use `cg` for symmetric positive definite matrices, `minres` for symmetric indefinite ones, and `gmres` or `bicgstab` for the rest. Always read `converged`. An iterative solver returns its best iterate whether or not it got there.

`eigsh` makes one sweep without restarting, and this spectrum is tightly packed at its upper end. It stopped short of the true value, 4.0998, and `converged` says so. Asking for more eigenvalues gives it a larger subspace to work in.

![Choosing a linear solver from the structure of the matrix](../diagrams/linear-solver-decision.excalidraw.svg)

To pick a solver, ask first whether the matrix is sparse, then what structure it has. The small-matrix branch is the `map_blocks` route from [chapter 3](03-gpu-kernels-and-fusion.md).

## Next

[Chapter 5](05-optimization-ode-and-quadrature.md) uses the derivatives from chapter 2 to minimize, fit and integrate. The [linear algebra guide](../guides/linear-algebra.md) has a table for choosing a solver.
