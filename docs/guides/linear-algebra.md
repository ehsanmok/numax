---
title: Linear algebra (dense and sparse)
section: Use-Case Guides
order: 1
summary: Solving linear systems, spectral decompositions, matrix functions, einsum contractions, GPU sparse Krylov solvers, and batched differentiable solves with full examples.
---

# Linear algebra (dense and sparse)

`numax.linalg` covers dense matrix algebra, factorizations, spectral decompositions, matrix functions, and tensor contractions on MAX `TileTensor`s, alongside differentiable `Array[T, n]` overloads under the same names. `numax.sparse` adds portable CPU and GPU sparse formats (`CSRMatrix`, `CSCMatrix`, `COOMatrix`), SpMV/SpMM, Krylov solvers, sparse eigen/SVD solvers, and direct `spsolve`.

## Choosing the right solver

![Linear solver decision tree](../diagrams/linear-solver-decision.excalidraw.svg)

## Dense linear systems and factorizations

All blocked `Tensor` factorizations route their $O(n^3)$ trailing updates through MAX's `linalg.matmul`, running on CPU or GPU automatically based on operand residency (use `f32` on GPU). Both `Static` and `Dynamic` tensors are supported across the factorization surface.

| Task | Function | Notes |
|---|---|---|
| Solve $Ax = b$ once | `solve(A, b)` | Blocked partial-pivoted LU |
| Factor once, solve many RHS | `var f = lu_factor(A); f.solve(b)` | Avoids re-factoring $A$; `.unpack()` destructures `(P, L, U)` |
| Symmetric positive definite | `cholesky(A)`, `cholesky_solve(L, b)` | Half the work of LU; validates positive definiteness |
| Symmetric indefinite | `ldl(A)` | Blocked Bunch-Kaufman factorization $P A P^T = L D L^T$ |
| Triangular system | `solve_triangular(A, b, lower=...)` | Forward/back substitution on CPU or GPU |
| Overdetermined least squares | `lstsq(A, b)` or `qr_factor(A).solve(b)` | Householder QR; avoids squaring the condition number $\kappa(A)^2$ |
| Determinant without overflow | `slogdet(A)` | Returns `(sign, log_abs_det)` |
| Banded, Toeplitz, circulant | `solve_banded`, `solveh_banded`, `solve_toeplitz`, `solve_circulant` | Uses SciPy's diagonal-ordered `ab` layout; `solve_circulant` runs in $O(n \log n)$ via FFT |

```mojo
from numax.prelude import *

def main() raises:
    var A = Static[f64, 3, 3]([
        4.0, 1.0, 1.0,
        1.0, 3.0, 0.5,
        1.0, 0.5, 2.0,
    ])
    var b = Static[f64, 3]([6.0, 4.5, 3.5])

    var L = cholesky(A)
    var x = cholesky_solve(L, b)
    print("solution:", x)
    print("residual norm:", nrm2(matvec(A, x) - b))
```

You can also factor a sub-block of a larger matrix without copying it by passing a `TensorView` (for example `cholesky(big.block[2, 2](0, 0))`). See [Zero-copy sub-blocks with `TensorView`](../concepts/tensors-and-devices.md#zero-copy-sub-blocks-with-tensorview-and-tensorlike).

## Banded, Toeplitz, and matrix functions

**Source:** [`examples/intermediate/scipy_surface.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/intermediate/scipy_surface.mojo)
**Run:** `pixi run example-scipy-surface`

Structured solvers mirror SciPy's exact layout conventions: `solve_banded[l, u](ab, b)` stores diagonals in $(l + u + 1) \times n$ diagonal-ordered form, `toeplitz(c)` constructs symmetric Toeplitz matrices, and `expm`/`sqrtm`/`logm` work on general nonsymmetric matrices (including complex conjugate eigenvalue pairs) via the real Schur form and block Parlett recurrence:

```mojo
from max.gpu.host import DeviceContext
from numax.core.tensor import Static
from numax.linalg import expm, logm, solve_banded, sqrtm, toeplitz

comptime dtype = DType.float64
comptime n = 5

def main() raises:
    var ctx = DeviceContext.cpu()

    # 1. Tridiagonal solve_banded((1, 1), ab, b) in SciPy's diagonal-ordered layout:
    #    row 0 = superdiagonal, row 1 = main diagonal (4), row 2 = subdiagonal (-1)
    var ab_entries = List[Scalar[dtype]](length=3 * n, fill=0)
    for j in range(n):
        ab_entries[1 * n + j] = 4.0
    for j in range(1, n):
        ab_entries[0 * n + j] = -1.0
    for j in range(n - 1):
        ab_entries[2 * n + j] = -1.0
    var ab = Static[dtype, 3, n](ab_entries^, ctx)
    var rhs = Static[dtype, n]([1.0, 2.0, 3.0, 4.0, 5.0], ctx)
    print("solve_banded:", solve_banded[l=1, u=1](ab, rhs))

    # 2. Symmetric Toeplitz constructor
    var col = Static[dtype, 3]([2.0, 1.0, 0.5], ctx)
    print("toeplitz:\n", toeplitz(col))

    # 3. Matrix exponential of a skew-symmetric rotation generator -> rotation by 0.7 rad
    var gen = Static[dtype, 2, 2]([0.0, -0.7, 0.7, 0.0], ctx)
    print("expm(generator):\n", expm(gen))

    # 4. Real sqrtm and logm on a matrix with complex eigenvalues 1 +- 2.449i
    var m1 = Static[dtype, 2, 2]([1.0, -3.0, 2.0, 1.0], ctx)
    var m2 = Static[dtype, 2, 2]([1.0, -3.0, 2.0, 1.0], ctx)
    print("sqrtm:\n", sqrtm(m1))
    print("logm:\n", logm(m2))
```

## Spectral decompositions, SVD, and matrix functions

| Decomposition | Function | Return structure |
|---|---|---|
| Symmetric eigenvalues/vectors | `eigh(A)`, `eigvalsh(A)` | Ascending eigenvalues; orthonormal eigenvectors $Q$ with $A = Q \Lambda Q^T$ |
| Banded symmetric eigenproblem | `eig_banded(ab)` | Tridiagonal reduction on banded storage |
| General nonsymmetric eigenproblem | `eig(A)`, `eigvals(A)` | Complex eigenvalues and eigenvectors returned as `(re, im)` pairs or `ComplexTensor` |
| Singular value decomposition | `svd(A)`, `svdvals(A)` | Descending singular values $\sigma_1 \ge \dots \ge \sigma_r \ge 0$ (`v` holds right singular vectors as columns, so SciPy's $V^H$ is `transpose(v)`) |
| Real Schur and generalized Schur | `schur(A)`, `qz(A, B)` | Keeps complex conjugate pairs as $2 \times 2$ quasi-triangular diagonal blocks |
| Pseudoinverse, rank, condition | `pinv(A)`, `matrix_rank(A)`, `cond(A)`, `null_space(A)`, `orth(A)` | Built on SVD; `pinv` accepts NumPy's `rcond` |
| Matrix functions & control equations | `expm`, `expm_frechet`, `sqrtm`, `logm`, `cosm`, `sinm`, `tanm`, `fractional_matrix_power`, `funm[f=...]`, `solve_sylvester`, `solve_continuous_lyapunov`, `solve_discrete_lyapunov`, `solve_continuous_are`, `solve_discrete_are` | Schur-Parlett recurrence handles repeated and defective eigenvalues cleanly |

### Worked example: verifying every spectral identity

**Source:** [`examples/advanced/spectral.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/advanced/spectral.mojo)
**Run:** `pixi run example-spectral`

Every `Tensor`-tier spectral solver runs in two phases: a blocked, device-resident band reduction (`sytrd`, `gebrd`, `gehrd`) driven by `linalg.matmul`, followed by a host-orchestrated band iteration (implicit QL, bidiagonal QR, Francis double-shift) whose rotations are batched back into GEMMs for eigenvector accumulation.

The example below checks every decomposition directly against its defining matrix identity: $AV = V\Lambda$, $A = U \operatorname{diag}(s) V^T$, $A^+ A = I$, $A = Z T Z^T$, $\exp(\log(A)) = A$, $\sqrt{A}^2 = A$, and `funm[f=exp_of](A) == expm(A)`:

```mojo
from max.gpu.host import DeviceContext
from numax import FloatLike
from numax.core.tensor import Static, transpose
from numax.linalg import (
    cond, eigh, eigvals, eigvalsh, expm, funm,
    logm, matmul, matrix_rank, pinv, schur, sqrtm, svd, svdvals,
)

comptime dtype = DType.float64
comptime n = 4


def symmetric(ctx: DeviceContext.Optional) raises -> Static[dtype, n, n]:
    return Static[dtype, n, n](
        [7.0, 1.0, -2.0, 2.0, 1.0, 5.0, 0.0, 1.0,
         -2.0, 0.0, 6.0, -2.0, 2.0, 1.0, -2.0, 2.0],
        ctx,
    )


def general(ctx: DeviceContext.Optional) raises -> Static[dtype, n, n]:
    """Nonsymmetric matrix with two complex conjugate pairs: 1 +- 2.449i and 2 +- 2i."""
    return Static[dtype, n, n](
        [1.0, -3.0, 0.5, 0.0, 2.0, 1.0, 0.0, 1.5,
         0.0, 0.0, 2.0, -4.0, 0.0, 0.0, 1.0, 2.0],
        ctx,
    )


def exp_of[T: FloatLike](x: T) -> T:
    """Any FloatLike scalar kernel lifts to a matrix function via funm."""
    return x.exp()


def worst_diff(lhs: Static[dtype, n, n], rhs: Static[dtype, n, n]) raises -> Float64:
    var a = lhs.to_host()
    var b = rhs.to_host()
    var worst = Float64(0)
    for i in range(n * n):
        worst = max(worst, abs(Float64(a[i]) - Float64(b[i])))
    return worst


def main() raises:
    var ctx = DeviceContext.cpu()

    # 1. Symmetric eigenproblem: A V == V diag(w)
    var a = symmetric(ctx)
    var eig_res = eigh(a)
    print("eigh eigenvalues (ascending, sum == trace == 20):", eig_res.values)

    # 2. SVD, conditioning, rank, and Moore-Penrose pseudoinverse
    var b = general(ctx)
    var factored = svd(b)
    var b_cond = general(ctx)
    var b_rank = general(ctx)
    print("cond(A) =", cond(b_cond), " rank(A) =", matrix_rank(b_rank))

    var b_pinv = general(ctx)
    var pseudo = pinv(b_pinv)
    var check_id = matmul(pseudo, general(ctx))
    print("pinv(A) @ A:\n", check_id)

    # 3. Nonsymmetric complex eigenvalues and real Schur form: A == Z T Z^T
    var b_eig = general(ctx)
    var spectrum = eigvals(b_eig)
    var re = spectrum.re.to_host()
    var im = spectrum.im.to_host()
    for i in range(n):
        print("  lambda =", re[i], "+", im[i], "i")

    var b_schur = general(ctx)
    var form = schur(b_schur)
    var rebuilt = matmul(matmul(form.z, form.t), transpose(form.z))
    print("max |Z T Z^T - A| =", worst_diff(rebuilt, general(ctx)))

    # 4. Schur-based matrix functions: logm, expm, sqrtm, and generic funm
    var b_log = general(ctx)
    var exp_log = expm(logm(b_log))
    print("max |expm(logm(A)) - A| =", worst_diff(exp_log, general(ctx)))

    var b_sq1 = general(ctx)
    var b_sq2 = general(ctx)
    var sq = matmul(sqrtm(b_sq1), sqrtm(b_sq2))
    print("max |sqrtm(A)^2 - A|    =", worst_diff(sq, general(ctx)))

    var b_funm = general(ctx)
    var b_expm = general(ctx)
    print("max |funm(exp) - expm|  =", worst_diff(funm[f=exp_of](b_funm), expm(b_expm)))
```

## Tensor contractions and `einsum`

For higher-rank products, `matmul`, `batched_matmul`, `inner`, `outer`, `kron`, `cross`, `tensordot[axes=k]`, `tensorsolve`, `tensorinv`, and `einsum` lower contractions onto MAX's GEMM primitives on CPU and GPU:

```mojo
from numax.prelude import *

def main() raises:
    var A = ones[f32, 8, 16]()
    var B = ones[f32, 16, 4]()
    var C = einsum["ij,jk->ik", 2](A, B)
    print(C.dim[0](), C.dim[1]())
```

For multi-operand contractions, call `einsum_path` to plan the optimal contraction order before executing.

## Large-scale sparse linear algebra (`numax.sparse`)

`numax.sparse` stores sparse matrices in `CSRMatrix`, `CSCMatrix`, and `COOMatrix` formats on host or GPU memory, with zero vendor-library lock-in:

- **Constructors and format conversions:** `CSRMatrix`, `CSCMatrix`, `COOMatrix`, `eye_sparse`, `diags_sparse`, `spdiags`, `random_sparse`, `.to_csr()`, `.to_csc()`, `.to_coo()`, `.gpu(ctx)`, `.cpu()`.
- **Sparse kernels:** parallel CPU and warp-cooperative GPU `spmv`, `spmv_into`, `spmm`, Gustavson `CSR @ CSR`, and level-scheduled `spsolve_triangular`.
- **Matrix-free operators:** `LinearOperator` lets Krylov solvers operate on implicit linear maps without assembling a matrix.
- **Iterative Krylov solvers:** `cg` (device-resident loop on GPU with no per-iteration host sync of the vector), `minres`, `bicgstab`, `gmres`, `lsqr`.
- **Sparse spectral and direct solvers:** `eigsh` (Lanczos), `eigs` (Arnoldi), `svds`, and RCM-ordered `splu` / `spsolve`.

```mojo
from layout import row_major
from max.gpu.host import DeviceContext
from numax.core.tensor import Dynamic, _dyn_shape
from numax.sparse import cg, spdiags, spmv, spsolve

def main() raises:
    var ctx = DeviceContext.cpu()
    var n = 40
    var main_d = List[Float64](length=n, fill=4.0)
    var off_d = List[Float64](length=n - 1, fill=-1.0)
    var diags = List[List[Float64]]()
    diags.append(off_d.copy())
    diags.append(main_d.copy())
    diags.append(off_d.copy())
    var offsets: List[Int] = [-1, 0, 1]

    # Build a 40x40 SPD tridiagonal CSR matrix and solve A x = b two ways
    var A = spdiags[DType.float64](diags, offsets, n, n, ctx)
    var b = spmv(A, Dynamic[DType.float64, 1](
        row_major(_dyn_shape[1](n)), List[Float64](length=n, fill=1.0), ctx
    ))

    var pcg = cg(A, b, tol=1e-10, jacobi=True)
    var direct = spsolve(A, b)
    print("Jacobi-PCG converged:", pcg.converged, "in", pcg.iterations, "iters")
    print("x[0] PCG vs spsolve:", pcg.x[0], direct[0])
```

## Crossing between NumPy, `Tensor`, and `Dual` Cholesky

**Source:** [`examples/intermediate/npy_to_cholesky.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/intermediate/npy_to_cholesky.mojo)
**Run:** `pixi run example-npy-to-cholesky`

When you want exact derivatives through a factorization ($\partial L / \partial A_{ij}$, $\partial x / \partial A_{ij}$, or $\partial \det(A)/\partial A_{00}$), lift a `Tensor` into the `FloatLike` `Array` tier with `to_array`, run the same `cholesky` / `det` / `eigh` name at `Dual[Plain]`, and lower results back to `Tensor` with `to_tensor`:

```mojo
from std.python import Python
from max.gpu.host import DeviceContext

from numax import Dual, Plain
from numax.core.tensor import to_array, to_tensor
from numax.io import numpy
from numax.linalg import cholesky, det

comptime dtype = DType.float64
comptime P = Plain[dtype]
comptime N = 3

def main() raises:
    var ctx = DeviceContext.cpu()
    var np = Python.import_module("numpy")

    # 1. Build and save an SPD matrix in NumPy
    var a = np.array([[4.0, 2.0, 0.6], [2.0, 5.0, 1.2], [0.6, 1.2, 3.0]], dtype="float64")
    np.save("/tmp/numax_spd.npy", a)

    # 2. Load as a Tensor, lift to Array[Plain], factor with Cholesky, and lower back
    var loaded = numpy.load[dtype, N, N]("/tmp/numax_spd.npy", ctx=ctx)
    var lower = cholesky[P, N](to_array[P](loaded))
    var factor = to_tensor[dtype, N, N](lower, ctx)
    numpy.save(factor, "/tmp/numax_spd_chol.npy")

    # Verify NumPy reloads numax's factor and agrees with np.linalg.cholesky
    var diff = np.abs(np.subtract(np.load("/tmp/numax_spd_chol.npy"), np.linalg.cholesky(a))).max()
    print("max |numax - np.linalg.cholesky| =", diff)

    # 3. Lift the same matrix at Dual and seed A[0, 0] to get d(det A)/dA[0, 0]
    var seeded = to_array[Dual[P]](loaded)
    var a00 = seeded[0].value.copy()
    seeded[0] = Dual[P](a00^, P.one())
    var d = det[Dual[P], N](seeded)
    print("det(A) =", d.value, " d(det A)/dA[0, 0] =", d.deriv)
```

For solving **thousands of independent small systems** in parallel on CPU SIMD or GPU (4,096 $4 \times 4$ SPD Cholesky solves + $\partial x / \partial A_{00}$ in a single launch via `map_blocks`), see [Batched GPU solves, softmax, and custom kernels](../examples/batched-gpu-solves.md) and [Quantum harmonic oscillator on CPU and GPU](../examples/quantum-well.md).
