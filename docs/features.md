---
title: Feature inventory
section: Reference
order: 3
summary: Complete inventory of the public νMAX surface organized by subpackage.
---

# Features

Every public name in [`numax/`](../numax/), by subpackage.
`from numax.<subpackage> import <name>` reaches all of them, and most also
import flat from `numax`. The main exceptions are all of `numax.ndimage`, the
kernel helpers of `numax.core`, `numax.stats`'s distributions, and most
routines that exist only over `Array`.

`from numax.prelude import *` brings in the common surface. It omits names
that shadow Mojo builtins (`sum`, `prod`, `min`, `max`, `abs`, `all`, `any`,
`round`, `copysign`) and the distribution namespaces.

Routines come in two forms; a shared name picks its overload from the
argument:

- The `Tensor` form is tier 2: `SIMD` dtypes only, driven from the host. It
  accepts any `TensorLike`, including a `TensorView`, and runs on the host
  unless you pass `gpu=True` (operators follow the tensor's device).
- The `Array` form is generic over `FloatLike`. It is tier 1 (fixed iteration
  count, callable inside a GPU kernel, differentiable) unless a note says
  tier 2.

`matmul` on a GPU is `float32` only, and Apple GPUs have no `float64`. See also
[measured errors](../bench/accuracy/README.md) and [parity](parity.md) with NumPy
and SciPy.

- [numax.core engine](#numax-core-engine)
- [numax.core arrays](#numax-core-arrays)
- [numax.special](#numax-special)
- [numax.linalg](#numax-linalg)
- [numax.sparse](#numax-sparse)
- [numax.optimize](#numax-optimize)
- [numax.integrate](#numax-integrate)
- [numax.interpolate](#numax-interpolate)
- [numax.fft](#numax-fft)
- [numax.signal](#numax-signal)
- [numax.stats](#numax-stats)
- [numax.spatial](#numax-spatial)
- [numax.ndimage](#numax-ndimage)
- [numax.cluster](#numax-cluster)
- [numax.io](#numax-io)

## numax.core engine

The `FloatLike` trait, the types that conform to it, and the primitives that
drive a kernel over tensors. Conformers nest, as in `Gradient[Dual[...], n]`.

| Names | What it does | Notes |
|---|---|---|
| `FloatLike` | Trait a kernel is written against: arithmetic, `exp`, `ln`, `sqrt`, `erf`, `erfc`, `sin`, `cos`, `abs`, `copysign`, `floor`, `ceil`, `trunc`, `one`, `constant` | No comparison or `select`; branch with the blend helpers below |
| `SIMD` | Plain values at hardware speed | `width` defaults to 1, so `Float64` is the scalar |
| `Dual` | Value and first derivative from one call | Start with `Dual[Float64].seed(x)`; nest for second derivatives |
| `Gradient` | Value and all partials | Cost grows with `n_vars`; for the gradient alone, `grad` is faster |
| `Compensated` | Value plus its rounding error, about twice the precision of `dtype` | |
| `Decimal` | Exact base-10 fixed point | Modest magnitudes and single-digit `scale`; transcendentals are rounded to that grid |
| `Complex` | Complex numbers over any other conformer | `Complex[Dual[...]]` differentiates holomorphically |
| `Interval` | Bounds on `f(x)` over `[lo, hi]` | Exact for monotone kernels, loose through polynomials, not an enclosure through `gamma` |
| `deriv`, `value_and_deriv`, `second_deriv` | Derivatives of a one-input kernel | |
| `grad`, `value_and_grad`, `jacobian`, `hvp`, `hessian` | Derivatives of a kernel with several inputs | Reverse mode, resolved at compile time; callable inside a kernel |
| `grad_struct`, `value_and_grad_struct` | The same for a struct of named parameters | Fields that are not `FloatLike` are copied through |
| `pi`, `e`, `pi_at`, `e_at` | Constants; the `_at` forms give them at any conformer | |
| `max_of`, `min_of`, `blend`, `ge_indicator`, `guard_nonzero` | Branchless selection inside a kernel | Both sides are always evaluated |
| `default_erf_approx` | Fallback `erf` for a conformer without its own | About `1.5e-7` absolute |
| `map` | Apply a kernel to a whole tensor (unary, binary, or with one or two scalars) | The run-time-shape overload is CPU only |
| `map_kernel`, `map_deriv` | Apply a `FloatLike` kernel directly; `map_deriv` returns value and derivative in one pass | |
| `map_to`, `zip_to` | Write into a supplied output; combine two inputs elementwise | |
| `map_threaded` | `map` across CPU cores | CPU only |
| `map_blocks` | Solve one small problem per lane; `step` takes and returns an `Array` | Data is laid out `(k, batch)`; `transpose` once if yours is not |
| `map_strided`, `reduce_strided` | `map` and `reduce` over a transposed or sliced view | CPU only |
| `reduce`, `reduce_block_gpu` | Fold a whole tensor with any `combine` | `reduce` on a run-time shape is CPU only |
| `reduce_rows`, `reduce_axis`, `broadcast_op_rows`, `broadcast_op_axis` | Fold rows or an axis, and broadcast the result back | |
| `add_op`, `max_op`, `add_combine`, `max_combine`, `add_step`, `mul_step` | Ready-made steps and combiners | |

Import `map_to`, `zip_to`, `reduce_block_gpu`, `add_op`, `max_op`, `add_step` and
`mul_step` from `numax.core.functional`.

| Names | What it does | Notes |
|---|---|---|
| `reduce_all`, `argmax_all`, `argmin_all`, `sum_axis`, `prod_axis`, `max_axis`, `min_axis` | Reductions through MAX's monoids | Threaded on CPU; the same body runs on a GPU |

## numax.core arrays

`Tensor` and its NumPy-named functions; shapes can be compile-time (`Static`)
or run-time (`Dynamic`), with the rank always fixed at compile time. There is no
dtype promotion and no fancy indexing.

| Names | What it does | Notes |
|---|---|---|
| `Tensor`, `Static`, `Dynamic` | Owning tensor and its two shape forms | The `DeviceContext` given to a factory sets the device. Read and write in bulk with `to_host` and `copy_from_host`; `.tile()` gives MAX's `TileTensor` |
| `TensorView`, `TensorViewOver`, `TensorLike` | Borrowed view, its type in a signature, and the trait both tensors satisfy | |
| `dim`, `is_row_major` | Compile-time extent; `where` guard for routines that flatten | Those routines reject a strided view at compile time |
| `ComplexTensor`, `StaticComplex`, `DynamicComplex` | Complex tensor stored as real and imaginary parts | |
| `complex_zeros`, `complex_zeros_dyn`, `complex_ones`, `complex_from_polar`, `vdot` | Complex factories and the conjugated inner product | |
| `f16`, `bf16`, `f32`, `f64`, `f8e3m4`, `f8e4m3fn`, `f8e4m3fnuz`, `f8e5m2`, `f8e5m2fnuz` | Floating dtype names | Float8 types are storage only |
| `i8`, `i16`, `i32`, `i64`, `u8`, `u16`, `u32`, `u64` | Integer dtype names | |
| `zeros`, `ones`, `full`, `empty`, `zeros_like`, `ones_like`, `full_like`, `empty_like`, `eye`, `identity`, `copy` | Creation | `DeviceContext` is the last, optional argument everywhere |
| `arange`, `arange_n`, `linspace`, `logspace`, `geomspace`, `meshgrid` | Ranges and grids | `arange` returns `Dynamic`; `arange_n` takes a compile-time count |
| `zeros_dyn`, `ones_dyn`, `full_dyn`, `empty_dyn`, `asarray` | Creation at a run-time shape, or from a `List` | `zeros_dyn[f32, 2](r, c)` |
| `a[i]`, `a[r, c]`, `a[i:j, k:l]`, `a.block[m, n](r, c)` | Element access and views without a copy | Element access on a GPU tensor copies one element per call |
| `reshape`, `ravel`, `flatten`, `squeeze`, `expand_dims`, `atleast_1d`, `atleast_2d`, `atleast_3d` | Change shape | `reshape` targets rank 2 or 3; use `reshape_dyn` otherwise |
| `transpose`, `swapaxes`, `moveaxis`, `flip`, `rot90`, `roll`, `tile`, `repeat` | Reorder or repeat | |
| `stack`, `vstack`, `hstack`, `dstack`, `concatenate`, `split`, `array_split` | Join and cut | Pass `axis` for any axis at any rank |
| `reshape_dyn`, `slice`, `concatenate_dyn`, `split_dyn`, `stack_dyn`, `broadcast_to`, `broadcast_arrays`, `broadcast_shapes` | Run-time-shape versions and broadcasting | The tensor results are copies, not views |
| `put`, `put_mask`, `set_at` | Assign in place by index or mask | |
| `diag`, `diagflat`, `diagonal`, `tri`, `tril`, `triu`, `vander` | Matrix builders | |
| `pad`, `pad_constant`, `pad_edge`, `pad_reflect` | Padding and its modes | |
| `to_array`, `to_tensor` | Move between `Tensor` and `Array` | Any built-in conformer except `Decimal` can go back; `to_tensor` returns one tensor per component |
| `print(a)`, `a.format(...)` | Printing, with `precision`, `threshold`, `edge_items` | |
| `add`, `subtract`, `multiply`, `divide`, `power`, `mod`, `floor_divide`, `negative`, `reciprocal` | Arithmetic with broadcasting | Also as operators, on `Tensor` and `TensorView` |
| `astype` | Convert dtype | Always explicit |
| `bitwise_and`, `bitwise_or`, `bitwise_xor`, `invert`, `left_shift`, `right_shift`, `gcd`, `lcm` | Integer operations | |
| `set_fallback`, `fallback_policy` | Set or read what happens when `gpu` does not match the tensor's device: `"warn"` (default), `"raise"`, `"silent"` | Process-wide; also the `NUMAX_FALLBACK` environment variable |
| `exp`, `exp2`, `expm1`, `log`, `log2`, `log10`, `log1p`, `logaddexp`, `logaddexp2`, `sqrt`, `rsqrt`, `cbrt` | Exponentials, logarithms, roots | |
| `sin`, `cos`, `tan`, `arcsin`, `arccos`, `arctan`, `arctan2`, `hypot`, `sinc`, `degrees`, `radians`, `unwrap` | Trigonometry | |
| `sinh`, `cosh`, `tanh`, `arcsinh`, `arccosh`, `arctanh` | Hyperbolic functions | |
| `abs`, `sign`, `copysign`, `floor`, `ceil`, `trunc`, `round`, `rint`, `remainder`, `clip`, `heaviside`, `nan_to_num` | Rounding and sign | |
| `maximum`, `minimum`, `fmax`, `fmin` | Elementwise extremes | `fmax` and `fmin` ignore NaN |
| `diff`, `ediff1d`, `gradient` | Differences | |
| `equal`, `not_equal`, `less`, `less_equal`, `greater`, `greater_equal`, `isclose`, `isnan`, `isinf`, `isfinite`, `isposinf`, `isneginf` | Comparisons and predicates | Return a `bool` tensor |
| `logical_and`, `logical_or`, `logical_not`, `logical_xor` | Logic on masks | |
| `allclose`, `array_equal`, `all`, `any` | Whole-tensor tests | Return a `Bool` |
| `sort`, `argsort`, `partition`, `argpartition`, `top_k` | Ordering | Flat, except `top_k` on a matrix, which works per row |
| `searchsorted`, `unique`, `unique_counts`, `unique_inverse`, `UniqueCountsResult`, `UniqueInverseResult` | Search and distinct values | |
| `isin`, `intersect1d`, `setdiff1d`, `union1d` | Set operations | |
| `nonzero`, `argwhere`, `count_nonzero`, `all_nonzero`, `any_nonzero` | Find nonzero elements | `nonzero` returns flat indices |
| `select`, `extract`, `compress`, `take`, `take_along_axis` | Pick elements by mask or index | `select` is NumPy's `where`, a Mojo keyword |

## numax.special

Special functions, all tier 1 except where noted. Relative error is `1e-15` to
`1e-13` unless a note gives another bound.

| Names | What it does | Notes |
|---|---|---|
| `erf`, `erfc`, `erfinv`, `erfcinv` | Error functions and inverses | |
| `ndtr`, `log_ndtr`, `ndtri` | Normal CDF, its log and its inverse | `log_ndtr` stays finite where `ndtr` underflows |
| `gamma`, `lgamma`, `digamma`, `polygamma`, `gammasgn` | Gamma family | |
| `gammainc`, `gammaincc`, `gammaincinv` | Regularized incomplete gamma and inverse | |
| `factorial`, `comb`, `perm`, `poch` | Combinatorics | |
| `beta`, `betaln`, `betainc`, `betaincc`, `betaincinv` | Beta family | Argument order is `betainc(x, a, b)`; SciPy puts `x` last |
| `wofz` | Faddeeva function | `1.3e-15` per component |
| `exp1`, `expi`, `expn`, `sici`, `fresnel` | Exponential, sine and cosine, Fresnel integrals | |
| `zeta` | Riemann `zeta(s)` and Hurwitz `zeta(s, q)` | Hurwitz needs `s >= -2.5` |
| `hyp1f1`, `hyp2f1` | Hypergeometric functions | Past `x = 0.9`, `hyp2f1` loses digits when `c - a - b` is an integer |
| `xlogy`, `xlog1py`, `entr`, `rel_entr`, `kl_div`, `logit`, `expit`, `log_expit` | Entropy and logistic functions | |
| `logsumexp` | Log of a sum of exponentials | The `Tensor` overload is tier 2 |
| `j0`, `j1`, `y0`, `y1` | Integer-order Bessel | About `5e-8` absolute |
| `jv`, `yv`, `iv`, `kv`, `ive`, `kve`, `spherical_jn`, `spherical_yn` | Bessel functions of real order | Order magnitude up to 30, `0 < x <= 200`; `1e-10` |
| `airy` | `(Ai, Ai', Bi, Bi')` | `x` in `[-44, 44]`; `2e-12` |
| `struve` | Struve `H_v(x)` | `v >= 0` |
| `owens_t` | Owen's `T(h, a)` | |
| `elliptic_k`, `elliptic_e`, `ellipkinc`, `ellipeinc`, `elliprf`, `elliprd` | Elliptic integrals, Carlson forms | `1e-15`; parameter is `m = k^2` |
| `lambertw`, `lambertw_m1` | Two real branches of Lambert W | `1e-12`, worst at the branch point |
| `legendre_p`, `chebyshev_t`, `chebyshev_u`, `hermite_h`, `laguerre_l` | Orthogonal polynomials | |
| `gaussian`, `sigmoid`, `swish`, `tanh`, `relu`, `leaky_relu`, `gelu`, `softmax` | Activations | |

## numax.linalg

Dense linear algebra over `Tensor`, with `Array` overloads for small matrices
inside kernels. Use `Tensor` past roughly 8x8.

| Names | What it does | Notes |
|---|---|---|
| `matmul`, `matvec`, `batched_matmul`, `inner`, `outer`, `matrix_power`, `kron`, `cross`, `tensordot` | Products | `inner`, `kron` and `matrix_power` over `Array` are square only |
| `einsum`, `einsum_path`, `EinsumPath` | Einstein summation and its contraction order | |
| `dot`, `nrm2`, `asum`, `axpy`, `trace` | Vector and scalar operations | |
| `norm`, `NORM_FRO`, `NORM_INF`, `NORM_NEG_INF` | Matrix and vector norms | Selected by rank; the matrix form needs a row-major argument |
| `cholesky`, `cholesky_solve` | Cholesky factor and solve | |
| `lu_factor`, `LU`, `DynamicLU` | Reusable pivoted LU with `solve` and `det` | |
| `lu`, `PLU` | LU as separate factors | The `Array` `lu` does not pivot |
| `PivotedLU` | Pivoted LU over `Array` | `Array` form, tier 2 |
| `ldl`, `LDL`, `DynamicLDL` | Bunch-Kaufman for symmetric indefinite matrices | |
| `qr_factor`, `QR`, `DynamicQR`, `qr` | QR; `QR` has `r`, `q`, `apply_q_transpose`, `solve` | `qr` is the `Array` form |
| `rq`, `RQ`, `polar`, `Polar` | RQ and polar decompositions | `rq` takes a square matrix |
| `solve`, `inverse`, `det`, `slogdet` | Square systems and determinants | Both forms; `slogdet` when `det` overflows |
| `solve_triangular`, `forward_substitution`, `back_substitution` | Triangular solves | The last two are `Array` only |
| `slogdet_cholesky`, `tridiagonal_solve` | Log-determinant from a Cholesky factor; tridiagonal solve | `Array` only |
| `lstsq` | Overdetermined least squares | `method="svd"` gives the minimum-norm answer when rank deficient |
| `tensorsolve`, `tensorinv` | Solve and invert over tensor axes | |
| `eigh`, `eigvalsh`, `Eigh`, `DynamicEigh` | Symmetric eigenproblem, or generalized `(a, b)` with `b` positive definite | Eigenvalues ascend; on a GPU the band iteration stays on the host. For values only, `block=8` is faster |
| `eig`, `EigenResult`, `eigvals`, `Eigenvalues`, `DynamicEigenvalues` | General eigenproblem | `eigvals` over `Tensor` returns a real and imaginary pair |
| `eig_banded` | Eigenproblem of a symmetric banded matrix | |
| `svd`, `svdvals`, `SVD`, `DynamicSVD` | Singular values and vectors | Needs `m >= n`; returns `v`, where SciPy returns its transpose |
| `sytrd`, `Tridiagonal`, `gebrd`, `Bidiagonal`, `hessenberg`, `Hessenberg` | Reductions to tridiagonal, bidiagonal, Hessenberg form | |
| `schur`, `Schur`, `DynamicSchur`, `qz`, `QZResult` | Real Schur form and its generalized form | |
| `pinv`, `cond`, `matrix_rank`, `orth`, `null_space` | Results based on the SVD | `matrix_rank` over `Array` returns `T`, one rank per lane |
| `expm`, `expm_frechet`, `logm`, `sqrtm`, `funm`, `cosm`, `sinm`, `tanm`, `fractional_matrix_power` | Matrix functions | Real only: an eigenvalue on the closed negative real axis can give NaN where SciPy returns complex. `funm` raises on a coupled repeated eigenvalue |
| `solve_sylvester`, `solve_continuous_lyapunov`, `solve_discrete_lyapunov`, `solve_continuous_are`, `solve_discrete_are` | Sylvester, Lyapunov and Riccati equations | |
| `solve_banded`, `solveh_banded`, `cholesky_banded`, `cho_solve_banded` | Banded systems in SciPy's `ab` storage | Host only, except tridiagonal systems; those do not pivot at `gpu=True` |
| `solve_toeplitz`, `solve_circulant` | Structured solves | |
| `toeplitz`, `hankel`, `circulant`, `companion`, `hilbert`, `block_diag`, `khatri_rao`, `convolution_matrix`, `pascal`, `invpascal`, `hadamard`, `helmert`, `fiedler`, `fiedler_companion`, `leslie` | Special matrices | |

## numax.sparse

`scipy.sparse`'s formats and solvers on CPU or GPU, tier 2.

| Names | What it does | Notes |
|---|---|---|
| `CSRMatrix`, `CSCMatrix`, `COOMatrix` | Formats with `tocsr`, `tocsc`, `tocoo`, `todense`, `from_dense`, `transpose`, `diagonal`, `eliminate_zeros`, `sum_duplicates`, `sort_indices` | `+`, `-` and scalar `*`; `@` between two CSR matrices |
| `eye_sparse`, `diags_sparse`, `spdiags`, `random_sparse` | Constructors | |
| `spmv`, `spmv_into`, `spmm`, `spsolve_triangular` | Products and triangular solve | CSR; the device is chosen from the operands |
| `cg`, `minres`, `bicgstab`, `gmres`, `lsqr`, `LinearOperator`, `SparseSolveResult` | Iterative solvers | Jacobi or ILU(0) preconditioning |
| `eigsh`, `eigs`, `svds`, `SparseEighResult`, `SparseEigResult`, `SparseSVDResult` | Partial spectra | |
| `splu`, `SparseLU`, `spsolve` | Direct sparse LU and solve | |

## numax.optimize

The `Tensor` form takes derivatives as arguments; the `Array` form computes
them with automatic differentiation. An unknown `method` raises at run time.

| Names | What it does | Notes |
|---|---|---|
| `minimize`, `MinimizeResult`, `ArrayMinimizeResult` | Multivariate minimization | `Tensor`: `"bfgs"`, `"l-bfgs"`, `"cg"`, `"powell"` (no `jac`), `"slsqp"`, and box bounds by projection. `Array` (tier 2): `"bfgs"`, `"cg"`, `"nelder-mead"` |
| `LinearConstraint`, `NonlinearConstraint`, `Bounds` | Constraints for `"slsqp"`, `linprog` and `milp` | |
| `cobyla` | Constrained minimization without derivatives | |
| `differential_evolution`, `differential_evolution_batched`, `dual_annealing`, `GlobalOptResult` | Global optimization | The batched form evaluates a whole generation in one launch |
| `linprog`, `LinprogResult`, `milp`, `MilpResult` | Linear and mixed-integer programs | SciPy's `status` codes |
| `linear_sum_assignment`, `AssignmentResult` | Assignment problem | |
| `nnls`, `lsq_linear`, `LinearResult` | Bounded linear least squares | |
| `least_squares`, `curve_fit`, `FitResult` | Levenberg-Marquardt fits | Both forms; the `Tensor` form needs `jacobian`, the `Array` form is tier 2 |
| `root`, `RootResult` | Square nonlinear systems | `Tensor`: `"newton"`, `"lm"`. `Array` (tier 2): `"lm"` |
| `root_scalar`, `OptimizeResult` | Scalar root finding by `method` | `Array` form, tier 2; raises if given `x0` where a `bracket` is needed, or the reverse |
| `brentq`, `bisect_tol`, `newton_tol`, `halley_tol`, `secant` | Scalar roots to a tolerance | Tier 2; `secant` uses no derivative |
| `newton`, `halley`, `bisection` | Scalar roots in a fixed number of steps | Tier 1 |
| `minimize_scalar`, `brent`, `golden`, `fminbound` | One-variable minimization | Tier 2; `fminbound` stays in its interval |
| `bfgs`, `cg`, `nelder_mead` | The methods behind the `Array` `minimize` | Tier 2; `nelder_mead` uses no derivative |

## numax.integrate

Quadrature and differential equations. The integrand of a function rule is a
`FloatLike` kernel, so calling it at `Dual` differentiates through the integral.

| Names | What it does | Notes |
|---|---|---|
| `trapezoid`, `simpson` | Integrate samples in a `Tensor`, or a function with fixed nodes | The function form is tier 1 |
| `cumulative_trapezoid`, `cumulative_simpson`, `romb` | Integrate samples | `romb` needs `2^k + 1` samples |
| `gauss_legendre` | Fixed-node rule over a function | Tier 1 |
| `fixed_quad`, `dblquad`, `tplquad` | Gauss-Legendre in one, two or three dimensions | Not adaptive; SciPy's `dblquad` and `tplquad` are |
| `quad`, `quad_vec`, `QuadResult` | Adaptive quadrature | Tier 2, absolute tolerance |
| `solve_ivp`, `IVPResult`, `ScalarIVPResult`, `IVPSolution`, `DenseOutput` | Adaptive RK45 for a scalar or `Tensor` state | `Tensor` state supports `t_eval`, `dense_output` and `event` |
| `solve_ivp_stiff` | Implicit trapezoid for a stiff scalar equation | Tier 2 |
| `solve_ivp_radau`, `solve_ivp_bdf`, `StiffIVPResult` | Stiff systems | Host only, `float64`, state as a `List` |
| `rk4`, `rk4_system`, `dopri5`, `dopri5_step`, `dopri5_with_error`, `Step` | Fixed-step integration | `rk4_system`, `dopri5` and `dopri5_step` also take a `Tensor` state |
| `solve_bvp`, `BVPResult` | Two-point boundary-value problems | `BVPResult.sol(x)` evaluates the solution |

## numax.interpolate

Interpolation and polynomial evaluation, tier 2 over `Tensor`. The `Array`
rows are tier 1, one-dimensional and differentiable.

| Names | What it does | Notes |
|---|---|---|
| `interp` | Linear lookup, as `numpy.interp` | |
| `CubicSpline` | Cubic spline on arbitrary knots | `bc_type`: `"not-a-knot"`, `"natural"`, `"clamped"`; `spline[nu=k](x)` for derivatives |
| `PchipInterpolator`, `Akima1DInterpolator`, `CubicHermiteSpline` | Shape-preserving, Akima and prescribed-slope cubics | Akima returns NaN outside the knots by default |
| `BSpline`, `make_interp_spline` | B-splines, with `derivative`, `antiderivative`, `integrate` | Degree up to 15 |
| `horner`, `polyval`, `polyder`, `polyint`, `polyfit`, `roots` | Polynomials | `horner` takes ascending coefficients, the rest descending; `horner` also has an `Array` form |
| `Chebyshev`, `chebval` | Chebyshev series, and evaluation | `Chebyshev.fit(x, y)` is a least-squares fit to data |
| `RegularGridInterpolator`, `interpn` | Rectilinear grids, linear or nearest | Two dimensions; `interpn` up to eight |
| `griddata`, `NearestNDInterpolator`, `LinearNDInterpolator`, `CloughTocher2DInterpolator` | Scattered data: nearest, linear, cubic | Linear in 2-D or 3-D, cubic in 2-D |
| `RBFInterpolator` | Radial basis interpolation in any dimension | |
| `ArrayCubicSpline`, `cubic_spline_moments`, `cubic_spline_eval` | Natural cubic spline over `Array` | |
| `ArrayChebyshev`, `chebyshev_fit`, `chebyshev_eval` | Chebyshev fit of a function over `Array` | |

## numax.fft

Transforms of any length over `Tensor`, fastest at a power of two; the `Array`
form needs a power of two. Most `Tensor` transforms consume their argument, so
they take an owned tensor and not a `TensorView`.

| Names | What it does | Notes |
|---|---|---|
| `fft`, `ifft`, `Spectrum` | Complex transform; `Spectrum` is the real and imaginary pair | Both forms; every `Tensor` transform takes `norm`: `"backward"`, `"ortho"`, `"forward"` |
| `rfft`, `irfft`, `hfft`, `ihfft` | Real and Hermitian transforms | `irfft` needs `n`. `rfft` and `irfft` have both forms |
| `fft2`, `ifft2`, `rfft2`, `irfft2` | Two-dimensional transforms | Rectangular over `Tensor`; `fft2` and `ifft2` over `Array` are square |
| `fftn`, `ifftn`, `rfftn`, `irfftn` | N-dimensional transforms | `rfftn` and `irfftn` stop at rank 3 |
| `dct`, `idct`, `dst`, `idst`, `dctn`, `idctn`, `dstn`, `idstn` | Cosine and sine transforms, types I to IV | `Tensor` only |
| `fftfreq`, `rfftfreq`, `fftshift`, `ifftshift`, `next_fast_len` | Frequency grids, centring, padding length | `next_fast_len` gives the next power of two |
| `circular_convolve` | Convolution through the transform | `Array` only |

## numax.signal

`scipy.signal` over one-dimensional tensors unless noted, tier 2. The `Array`
tier covers `convolve`, `correlate`, `lfilter`, `firwin`, `hann`, `hamming`,
`blackman` and `apply_window`.

| Names | What it does | Notes |
|---|---|---|
| `convolve`, `correlate`, `MODE_FULL`, `MODE_SAME`, `MODE_VALID` | Direct convolution | |
| `convolve2d`, `correlate2d` | Direct 2-D convolution | Boundaries `"fill"`, `"wrap"`, `"symm"` |
| `fftconvolve`, `oaconvolve` | Convolution by FFT, or by overlap-add | For long kernels |
| `deconvolve`, `DeconvolveResult` | Polynomial long division | |
| `boxcar`, `hann`, `hamming`, `blackman`, `bartlett`, `kaiser`, `tukey`, `gaussian`, `flattop`, `nuttall`, `chebwin`, `get_window`, `apply_window` | Windows | Factories are symmetric by default, `get_window` periodic |
| `sawtooth`, `square`, `chirp` | Waveforms | The root's `square` is `x * x`; import this one from `numax.signal` |
| `lfilter`, `lfilter_zi`, `lfiltic`, `LfilterResult`, `filtfilt`, `sosfilt`, `sosfilt_zi` | Recursive filters and their initial state | At `gpu=True` the recurrence runs in parallel blocks |
| `sosfiltfilt` | Zero-phase filtering by sections | |
| `medfilt`, `detrend`, `savgol_filter` | Smoothing and trend removal | |
| `resample`, `resample_poly`, `upfirdn`, `decimate` | Change the sample rate | |
| `firwin` | FIR design by the window method | |
| `butter`, `cheby1`, `cheby2`, `ellip`, `bessel`, `iirfilter` | IIR design | One `wn` for low or high pass, a `(low, high)` tuple for bandpass or bandstop |
| `OUTPUT_BA`, `OUTPUT_ZPK`, `OUTPUT_SOS`, `TransferFunction`, `ZerosPolesGain` | Design output forms | |
| `buttord`, `cheb1ord`, `cheb2ord`, `ellipord`, `FilterOrder` | Lowest order meeting a specification | The design's `order` is compile-time, so copy the result into it |
| `iirnotch`, `iirpeak`, `bilinear` | Notch, peak and bilinear transform | |
| `tf2zpk`, `zpk2tf`, `zpk2sos`, `tf2sos`, `sos2tf` | Convert between filter forms | |
| `freqz`, `sosfreqz`, `FrequencyResponse`, `group_delay`, `GroupDelay` | Frequency response and delay | |
| `periodogram`, `welch`, `spectrogram`, `Periodogram`, `Spectrogram` | Spectral estimates | |
| `csd`, `coherence`, `CrossSpectrum` | Cross spectra | |
| `stft`, `istft`, `STFT`, `hilbert` | Short-time transform, its inverse, analytic signal | |
| `find_peaks`, `find_peaks_cwt`, `peak_prominences`, `peak_widths`, `PeakWidths` | Peaks and their size | |
| `argrelextrema`, `argrelmax`, `argrelmin` | Relative extrema | |

## numax.stats

`scipy.stats`, NumPy's reductions and random sampling, tier 2. Distributions
are reached as `numax.stats.norm.cdf(...)`.

| Names | What it does | Notes |
|---|---|---|
| `sum`, `prod`, `mean`, `min`, `max`, `argmin`, `argmax`, `cumsum`, `cumprod`, `median`, `mode` | Reductions and running totals | `sum[axis=k](a)` reduces one axis; all but the cumulative pair take `keepdims=True` |
| `variance`, `stddev`, `variance_axis` | Variance and standard deviation | NumPy's `var` and `std`; `variance_axis` returns mean and variance. These, `mean` and `cumsum` also take a `List` of any `FloatLike` type |
| `ptp`, `average`, `moment` | Range, weighted mean, moments | |
| `nansum`, `nanprod`, `nanmean`, `nanvar`, `nanstd`, `nanmin`, `nanmax`, `nanargmin`, `nanargmax`, `nanmedian`, `nanquantile`, `nanpercentile` | The same, ignoring NaN | An all-NaN input to a reduction raises; NumPy warns |
| `quantile`, `percentile`, `iqr` | Order statistics | All thirteen NumPy methods |
| `histogram`, `histogram2d`, `histogramdd`, `Histogram`, `Histogram2D`, `HistogramDD`, `bincount`, `digitize` | Binning | Ten bins by default |
| `cov`, `corrcoef`, `pearsonr`, `spearmanr`, `kendalltau`, `CorrelationResult`, `linregress`, `LinregressResult`, `rankdata`, `zscore` | Correlation, regression, ranks | `kendalltau`'s p-value is asymptotic |
| `skew`, `kurtosis`, `sem`, `gmean`, `hmean`, `entropy`, `trim_mean`, `median_abs_deviation`, `describe`, `Description` | Summary statistics | |
| `ttest_1samp`, `ttest_ind`, `ttest_rel`, `f_oneway`, `chisquare`, `mannwhitneyu`, `wilcoxon`, `kruskal`, `levene`, `bartlett`, `TestResult` | Tests of location and spread | `mannwhitneyu` and `wilcoxon` are asymptotic |
| `ks_1samp`, `ks_2samp`, `shapiro`, `anderson`, `AndersonResult`, `skewtest`, `kurtosistest`, `normaltest`, `jarque_bera` | Goodness of fit and normality | The two-sided `ks_1samp` and `ks_2samp` are asymptotic; `ks_1samp` is host only |
| `fisher_exact`, `binomtest`, `chi2_contingency`, `Chi2ContingencyResult` | Exact and contingency tests | |
| `bootstrap`, `BootstrapResult`, `ConfidenceInterval`, `permutation_test`, `PermutationTestResult` | Resampling | The statistic takes a batch and returns one value per row |
| `norm`, `expon`, `gamma`, `chi2`, `beta`, `t`, `f`, `lognorm`, `weibull_min`, `cauchy`, `laplace`, `rayleigh`, `logistic`, `pareto`, `uniform_dist` | Continuous distributions: `pdf`, `logpdf`, `cdf`, `logcdf`, `sf`, `logsf`, `ppf`, `isf`, `rvs`, `mean`, `var`, `std`, `interval`, `entropy` | `pdf`, `cdf` and `ppf` also take a `Tensor`. `uniform_dist` is SciPy's `uniform` |
| `poisson`, `binom`, `bernoulli`, `geom`, `nbinom`, `hypergeom` | Discrete distributions: the same, with `pmf` and `logpmf` | `ppf` searches up to a compile-time `max_k` |
| `multivariate_normal`, `dirichlet`, `wishart` | Multivariate distributions | |
| `ecdf`, `ECDFResult`, `gaussian_kde`, `gaussian_kde_nd` | Empirical CDF and kernel density | `gaussian_kde` is one-dimensional |
| `uniform`, `normal`, `exponential`, `randint`, `randbool`, `seed` | Sampling from the global stream | |
| `Generator` | Named stream with those draws plus `gamma`, `beta`, `lognormal`, `poisson`, `binomial`, `negative_binomial`, `hypergeometric`, `multivariate_normal`, `permutation`, `shuffle`, `choice`, `spawn` | The same seed gives the same draws on CPU and GPU |

## numax.spatial

`scipy.spatial`, tier 2.

| Names | What it does | Notes |
|---|---|---|
| `cdist`, `pdist`, `squareform` | Pairwise distances | Euclidean, squared Euclidean, cityblock, Chebyshev, Minkowski, cosine, correlation |
| `KDTree`, `KDQuery`, `BallPoints` | Neighbor search: `query`, `query_ball_point`, `query_pairs`, `count_neighbors` | Any Minkowski `p`; built on the host |
| `ConvexHull`, `Delaunay`, `Voronoi` | Computational geometry; `Delaunay` has `find_simplex` | 2-D and 3-D; `Voronoi` is 2-D |
| `Rotation`, `Slerp` | 3-D rotations and interpolation, with `from_quat`, `as_quat`, `from_matrix`, `as_matrix`, `from_euler`, `as_euler`, `from_rotvec`, `as_rotvec`, `inv`, `apply` | |

## numax.ndimage

`scipy.ndimage` for rank 1 to 8, tier 2. Import it as `numax.ndimage`: its
`convolve` and `correlate` differ from `numax.signal`'s, so the root does not
export any of it.

| Names | What it does | Notes |
|---|---|---|
| `correlate`, `convolve`, `correlate1d`, `convolve1d` | Correlation and convolution | Modes `reflect`, `mirror`, `nearest`, `wrap`, `constant` for every filter |
| `uniform_filter`, `gaussian_filter`, `gaussian_filter1d`, `median_filter`, `minimum_filter`, `maximum_filter` | Filters | `gaussian_filter1d` takes derivative order up to 3 |
| `map_coordinates`, `shift`, `zoom`, `rotate`, `affine_transform`, `spline_filter`, `spline_filter1d` | Spline resampling | Order 0 to 5, seven boundary modes |
| `label`, `Labeled`, `find_objects`, `BoundingBox`, `sum_labels`, `center_of_mass` | Connected components and measurements | |
| `binary_erosion`, `binary_dilation`, `binary_opening`, `binary_closing`, `binary_fill_holes`, `grey_erosion`, `grey_dilation` | Morphology | |
| `distance_transform_edt` | Exact Euclidean distance transform | |

## numax.cluster

`scipy.cluster`, tier 2.

| Names | What it does | Notes |
|---|---|---|
| `whiten`, `vq`, `VQResult` | Scale observations; assign them to a codebook | |
| `kmeans`, `KMeansResult`, `kmeans2`, `KMeans2Result` | K-means | `kmeans` drops empty clusters; `kmeans2` keeps their centroid |
| `linkage`, `inconsistent`, `fcluster` | Hierarchical clustering | Seven linkage methods; `fcluster` by `inconsistent`, `distance` or `maxclust` |

## numax.io

File formats, host only and with no Python dependency.

| Names | What it does | Notes |
|---|---|---|
| `numpy.load`, `numpy.load_dyn`, `numpy.save` | `.npy` files | `load` takes the dtype and shape as parameters and raises on a mismatch; `load_dyn` reads the shape. Fortran-ordered and big-endian files raise, as do `bfloat16` and float8 dtypes |
| `savez`, `loadz`, `NpzArchive`, `NpzFile` | `.npz` archives | Uncompressed |
| `savetxt`, `loadtxt`, `loadtxt_1d` | Delimited text | `delimiter`, `comments`, `skiprows`, `fmt` |
| `nmx.save`, `nmx.load` | numax's own `NMX1` binary format | Dtype and shape are checked on load |
