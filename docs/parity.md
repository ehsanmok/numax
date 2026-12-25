---
title: NumPy and SciPy parity
section: Reference
order: 4
summary: Per-area survey of what νMAX delegates to MAX, extends in MAX's idiom, or intentionally leaves out.
---

# NumPy/SciPy parity: what numax absorbs, and what it doesn't

This page records what numax takes from NumPy and SciPy, and the MAX kernel or
the missing kernel each choice rests on. [`features.md`](features.md) lists
every public name and [`performance.md`](performance.md) has the measurements.

| Disposition | Meaning |
|---|---|
| Delegate | MAX has the operation on `TileTensor`, and numax calls it. |
| Extend | MAX lacks it, or ships it in a form numax cannot use. numax writes it in MAX's idiom: `TileTensor` in and out, a CPU/GPU parameter, a `DeviceContext`. |
| Diverge | MAX cannot express it: `FloatLike` kernels on `Array`, and sequential algorithms. |
| SIMD-only surface | MAX has no kernel, and running it at `Dual` or `Interval` would add no meaning, so there is a `Tensor` version only. |
| Out | Not provided, with the reason. |

A routine is absorbed if one `FloatLike` kernel gives it several meanings
(value, derivative, error bound), or if a NumPy or SciPy caller expects the
entry point.

The survey covered the top-level `linalg`, `nn`, `layout` and `algorithm` roots
at `max 26.5`, and was repeated at `max-core ==26.8` with `mojo 1.3.0`. There is
no `max.linalg`, `max.kernels` or `max.random`. Interop is `TileTensor` only, so
a MAX API on the older `LayoutTensor` is denied.

## What MAX actually ships

| Area | Names | Root |
|---|---|---|
| Matmul | `matmul`, `batched_matmul`, `gemv`, `grouped_matmul`; vendor cuBLAS/rocBLAS; Accelerate `cblas_sgemm` on macOS when every operand is `float32` | `linalg` |
| Transpose | `transpose` (n-D, host only), `matrix_band_part` | `linalg` |
| Reductions | `ReduceSum`, `ReduceMax`, `ReduceMin`, `ReduceProduct`, `MinMax`, `ArgMax`, `ArgMin`, `Welford`, `OnlineLogSumExp`, driven by `rowwise` | `algorithm` |
| Drivers | `elementwise`, `parallelize`, `stencil` | `max.algorithm` |
| Shape | `reshape`, `slice`, `concat`, `split`, `tile`, `broadcast`, `pad`, `arange` | `nn`, `nn.pad_gpu` |
| Indexing | `gather`, `scatter_nd`, `index_tensor`, `arg_nonzero` | `nn` |
| Ordering | `argsort` (rank 1), `top_k` (any axis); host `sort` and `partition` | `nn`, `std.builtin.sort` |
| ML | softmax, normalization, convolution, pooling | `nn` |
| Transforms | `irfft` only: inverse, last axis, NVIDIA | `nn` |
| Random | `seed`, `rand`, `randn`, Philox `Random` and `NormalRandom` | `std.random` |
| Scalar math | `exp`, `log`, trig, `pow`, `erf`, `gamma`, `lgamma`, `j0`, `j1`, `y0`, `y1` and others; the gamma and Bessel functions are CPU-only libm | `std.math` |

The NumPy-shaped wrappers in `algorithm.reductions` were 26.6-dev only when
surveyed, so numax composes `rowwise` with a `reduce_op` monoid.

## Core arrays

| Capability | Disposition | MAX kernel, or why not |
|---|---|---|
| Elementwise math, arithmetic, comparison, logic | Extend | `max.algorithm.elementwise` drives numax's bodies; `nn` has no NumPy-named elementwise set |
| `exp`, `log`, `erf`, `log1p`, `log2`, `exp2`, `cosh`, `logaddexp` at `float64` | Extend | `std.math` is far off at `float64`; numax uses its own `numax/core/libm.mojo` |
| Bitwise operators, `gcd`, `lcm` | Extend | no such operator in `nn` or `algorithm`; `gcd` is Euclid at a fixed step count |
| Broadcasting in binary routines, `broadcast_to`, `broadcast_arrays` | Extend | `TileTensor` has in-place operators only and no `broadcast_to` |
| `sum`, `prod`, `min`, `max`, `argmax`, `argmin` | Delegate | `algorithm.reduce_op` monoids under `rowwise`; `nn.argmaxmin.argmin` and `nn.argmaxmin_gpu` were removed in 26.8 |
| `cumsum` | Delegate | `nn.cumsum`, which gained a GPU overload in 26.8 |
| `cumprod`, `unwrap` | Extend | no product scan in MAX; numax's own device scan |
| `transpose`, `swapaxes`, `moveaxis` | Delegate on the host, Extend on a device | `linalg.transpose` is host only, so the device path is an `elementwise` gather |
| `pad` | Delegate | `nn.pad` on the host, `nn.pad_gpu` on a device; the reflect and edge modes on GPU need 26.8 (26.5 to 26.7 had constant only) |
| `tile`, `repeat` | Delegate on the host, Extend on a device | `nn.tile` takes no context and stops at rank 4; `nn.repeat_interleave` launches on the CPU |
| `roll`, `flip`, `expand_dims` | SIMD-only surface | no `nn.roll` or `nn.expand_dims`; an `nn.gather` spelling must materialize the index |
| `arange`, `reshape`, `concat`, `split` | Extend | the `nn` versions are graph operators: `nn.arange` returns one vector, `nn.concat` needs a pre-sized output and one layout type, `nn.reshape` returns a dynamic layout |
| `argsort`, `sort`, `partition`, `argpartition` | Delegate on the host, Extend on a device | `nn.argsort` on the host, with NaN ordered by numax; its GPU kernel is wrong past 256 elements on Metal, so the device path is a bitonic sort |
| `top_k` | Delegate | `nn.top_k`, both targets |
| `take` along an axis | Delegate | `nn.gather`, tensor overload; the closure overload's `input_fn` origins are unreachable |
| `take_along_axis` | Delegate on the host, Extend on a device | `nn.gather_elements` launches on the CPU even when given a device context |
| `put` | Extend | `nn.scatter_elements` and `nn.scatter_nd` want an index tensor shaped like the output slice |
| `searchsorted`, `unique`, `isin`, set operations | Extend | none in MAX; device sort, flags, compaction and binary search |
| Complex arithmetic and `vdot` | Extend | no complex tensor in MAX; `ComplexTensor` holds split `re` and `im` |
| `map_blocks`, a kernel over many small problems | Extend | `linalg.bmm.batched_matmul` is one fixed operation on a raw `dtype`; `nn`, `algorithm` and `layout` have no per-lane block map |

## Linear algebra

| Capability | Disposition | MAX kernel, or why not |
|---|---|---|
| `matmul`, `matvec`, `batched_matmul` | Delegate | `linalg.matmul`, `linalg.bmm` |
| `inner`, `matrix_power`, `tensordot`, `tensorsolve`, `tensorinv` | Delegate underneath | `linalg.matmul`, or numax's `solve` and `inverse`, around a reshape |
| `kron`, `cross` | Extend | none in MAX; `layout.math.outer_product_acc` is `LayoutTensor` and accumulate-only |
| `einsum`, `einsum_path` | Extend | contractions run in `linalg.matmul` or `batched_matmul`; numax gathers operands into order because `linalg.transpose` is host only, has a compile-time rank and cannot walk a diagonal |
| Symmetric update in `cholesky` | Extend | no `syrk`, `symm`, `trmm`, `trsm` or `potrf`; `_cublas` and `_rocblas` hold unwired declarations; `matrix_band_part` is a mask; `grouped_matmul` and `batched_matmul` cannot batch blocks of different shapes |
| `cholesky`, `lu_factor`, `qr_factor`, `solve`, `lstsq`, `lu`, `det`, `slogdet`, `inverse` | Extend | no usable factorization: `linalg.qr_factorization` was `LayoutTensor`-only, CPU-only and removed in 26.8; trailing updates go through `linalg.matmul` |
| `ldl` | Extend | no Bunch-Kaufman; blocked `sytrf` |
| `eigh`, `eigvalsh`, `svd`, `svdvals`, `eig`, `eigvals`, `schur`, `hessenberg`, `sytrd`, `gebrd` | Extend | no spectral routine and no cuSOLVER bridge; reductions are blocked through `matmul`, and the QR and QL iterations run on the host |
| `eigvalsh` above `n = 256`, `svdvals` from `n = 32` | Extend | two-stage reduction through a band, whose second stage is on the host at `float64` |
| `eigh(a, b)`, `eig_banded`, `qz` | Extend | no spectral routine to call; `eigh(a, b)` is LAPACK `sygv` with `itype = 1` |
| `pinv`, `cond`, `matrix_rank`, `orth`, `null_space`, `polar` | Delegate underneath | one numax `svd` each |
| `expm`, `logm`, `sqrtm`, `funm`, `cosm`, `sinm`, `tanm`, `fractional_matrix_power`, `expm_frechet` | Extend | none in MAX; `expm` is scaling and squaring, the others mostly use the real Schur form |
| `solve_sylvester`, Lyapunov and Riccati solvers | Extend | no Schur form or Sylvester solver |
| `solve_banded`, `solveh_banded`, `cholesky_banded`, `solve_toeplitz` | Diverge | a banded elimination is sequential with no GEMM in it, so it runs on the host; tridiagonal systems that need no pivoting have a device path by cyclic reduction |
| `solve_circulant` | Extend | three transforms in `numax.fft` |
| `toeplitz`, `hankel`, `hilbert`, `companion` and other constructors | SIMD-only surface | none in MAX; each entry is a function of its index |
| The same names over `Array[T, n * n]` | Diverge | MAX kernels take a raw `dtype`, so no `FloatLike` conformer passes through |

GPU `linalg.matmul` uses TF32 for `float32` on an NVIDIA B200, and MAX rejects
its own `use_tf32=False` outside a narrow GEMV case. `matmul`, `@` and
`einsum` return that product by default. Factorizations, `solve`, matrix
functions and `corrcoef` split each operand to recover `float32` accuracy, at
three times the inner extent. Passing `use_tf32=False` to `matmul`, `inner` or
`einsum` asks for the closer product, and `NVIDIA_TF32_OVERRIDE=0` turns TF32
off.

## Sparse

| Capability | Disposition | MAX kernel, or why not |
|---|---|---|
| `CSRMatrix`, `CSCMatrix`, `COOMatrix`, conversions, `CSR @ CSR` | Extend | no sparse type or kernel in MAX |
| `spmv`, `spmm`, `spsolve_triangular` | Extend | none; portable `TileTensor` and `DeviceContext` kernels, no vendor library |
| `cg`, `minres`, `bicgstab`, `gmres`, `lsqr`, `LinearOperator` | Extend | none; vectors stay on the device |
| `eigsh`, `eigs`, `svds`, `splu`, `spsolve` | Extend | none; `splu` uses an RCM ordering |

## FFT and signal processing

| Capability | Disposition | MAX kernel, or why not |
|---|---|---|
| Complex, real, n-D and Hermitian transforms, `norm=` | Extend | `nn.irfft` is inverse, last axis, NVIDIA only, over the private `_cufft`; numax runs radix 2 and 4, and Bluestein for other lengths |
| `dct`, `dst` types I to IV and n-D forms | Extend | no cosine or sine transform in MAX |
| FFT over `Array` | Diverge | differentiates at `Complex[Dual]` and runs inside a kernel; powers of two only |
| `convolve`, `correlate` | Extend | `nn.conv` splits into `conv_gpu` and a pre-packed-filter CPU path (`conv_nhwc_direct`), both tiled over channels a signal lacks |
| `convolve2d`, `correlate2d` | Extend | `nn.conv_gpu` covers zero fill on GPU only, without `"wrap"`, `"symm"` or a nonzero `fillvalue`; use `nn.conv` for many channels |
| `fftconvolve`, `oaconvolve`, `deconvolve` | Extend | no transform-domain convolution in MAX |
| `lfilter`, `filtfilt`, `sosfilt`, `sosfiltfilt` | Extend | a recurrence has no GEMM; sequential on the host, block-parallel on a device |
| `medfilt`, `savgol_filter`, `detrend`, `decimate`, peak finding | Extend | none in MAX |
| `butter`, `cheby1`, `cheby2`, `ellip`, `bessel`, `iirfilter`, `firwin`, `freqz`, form conversions | Extend | no filter design in any root; designed on the host in `Float64` |
| `stft`, `istft`, `welch`, `csd`, `coherence` | Extend | no forward transform to build on |
| Windows, `chirp`, `sawtooth`, `square` | Extend | none in MAX |

## Special functions

| Capability | Disposition | MAX kernel, or why not |
|---|---|---|
| `gamma`, `lgamma`, `j0`, `j1`, `y0`, `y1` | Diverge | the `std.math` versions are CPU-only libm and fail to compile in a GPU kernel |
| `softmax` over `Tensor` | Delegate | `nn.softmax`, last axis only |
| `logsumexp` over `Tensor` | Delegate the monoid, Extend the entry point | `OnlineLogSumExp` under `rowwise`; `nn.softmax` with `logsoftmax=True` returns the tensor, not the scalar |
| `ndtr`, `log_ndtr`, `ndtri`, `expit`, `log_expit` | Extend | none in MAX |
| `gammaincinv`, `betaincinv`, `polygamma` | Extend | none in MAX; fixed Halley steps, and an Euler-Maclaurin tail for `polygamma` |
| `ellipkinc`, `ellipeinc`, `elliprf`, `elliprd` | Extend | none in MAX; Carlson duplication at sixteen steps |
| `wofz` | Extend | none in MAX; Weideman's rational approximation over `Complex[T]` |

## Statistics and random numbers

| Capability | Disposition | MAX kernel, or why not |
|---|---|---|
| `mean`, `variance`, `stddev` | Delegate | the `Welford` monoid under `rowwise` |
| The same over `List[T]` | Diverge | `FloatLike`-generic, for example at `Compensated` |
| `median`, `quantile`, `percentile`, `iqr`, `mode` | Extend | no quantile kernel; the cost of `nn.top_k` grows with `k`, and `std.builtin.sort.partition` is quadratic on equal values |
| `histogram`, `bincount`, `digitize` | Extend | `nn.gather_scatter` stores and does not accumulate; host only |
| `cov`, `corrcoef` | Extend around a delegation | no covariance operator; `Welford` means and one `linalg.matmul` |
| `pearsonr`, `spearmanr`, `kendalltau`, `linregress`, `rankdata`, shape statistics | Extend | none; device sums, sorts and ranks |
| Hypothesis tests | Extend | none; statistics on the device except `ks_1samp`, whose `cdf` is a `Float64` function |
| `bootstrap`, `permutation_test` | Extend | neither in MAX |
| Distributions: `pdf`, `cdf`, `ppf`, `rvs`, moments | SIMD-only surface over tier-1 kernels | MAX samples uniform, normal and Gumbel, and has no distribution functions |
| `ecdf`, `gaussian_kde`, `gaussian_kde_nd`, `multivariate_normal`, `dirichlet`, `wishart` | SIMD-only surface | none in MAX |
| `Generator` and samplers | Extend | seeds `std.random.philox.Random` per element; `nn.rand_uniform` and `nn.rand_normal` are graph-fusion entry points |

## Optimization

MAX ships no optimizer or root finder.

| Capability | Disposition | Notes |
|---|---|---|
| Root finding and minimization over `Array` | Diverge | fixed-iteration and to-tolerance versions; Jacobians from `Gradient` |
| `minimize`, `minimize_scalar`, `root_scalar` drivers | SIMD-only surface | the objective is already the generic part |
| `minimize`, `root`, `least_squares`, `curve_fit`, `nnls`, `lsq_linear` over `Tensor` | Extend | host drivers around `matvec`, `solve` and `lstsq` |
| SLSQP, `LinearConstraint`, `NonlinearConstraint`, `Bounds` | Extend | the subproblem is host `Float64` |
| `linprog`, `milp` | Extend | interior point, then branch and bound; normal equations go through `linalg.matmul` |
| `linear_sum_assignment`, `differential_evolution`, `dual_annealing`, `cobyla` | Extend | `differential_evolution_batched` runs the population on CPU or GPU |

## Integration

MAX ships no quadrature or ODE solver.

| Capability | Disposition | Notes |
|---|---|---|
| `trapezoid`, `simpson`, `cumulative_trapezoid` over samples | SIMD-only surface | a weighted sum of samples has no meaning at `Dual` |
| `cumulative_simpson`, `romb` | Extend | rank 1 |
| `quad`, `fixed_quad`, `gauss_legendre`, `dblquad`, `tplquad` over a function | Diverge | the integrand is a `FloatLike` function |
| `rk4_system`, `dopri5`, `solve_ivp` over `Tensor` | Extend | each stage is one `elementwise` launch; methods RK45, Radau and BDF |
| `solve_ivp_stiff` over `Array` | Diverge | `df/dy` comes from `Dual` |
| `solve_bvp` | Extend | SciPy's collocation method with a dense Newton system |

## Interpolation

`nn.resize_linear`, `nn.resize_nearest_neighbor` and `nn.resize_bicubic` resample
a whole image by a scale factor. MAX has nothing that evaluates at given points.

| Capability | Disposition | Notes |
|---|---|---|
| `interp`, `CubicSpline`, `PchipInterpolator`, `Akima1DInterpolator`, `CubicHermiteSpline` | Extend | knots found by bisection inside one launch |
| `BSpline`, `make_interp_spline` | Extend | degree 0 to 15; banded solve on the host, dense on a device |
| `RegularGridInterpolator`, `interpn` | Extend | two dimensions, and up to rank 8 |
| `RBFInterpolator`, `NearestNDInterpolator`, `LinearNDInterpolator`, `CloughTocher2DInterpolator`, `griddata` | Extend | `KDTree` and `Delaunay` from `numax.spatial` |
| `polyval`, `polyfit`, `polyder`, `polyint`, `roots`, `Chebyshev.fit` | Delegate underneath | numax's `lstsq` and `eigvals` |
| Splines over `Array` | Diverge | scan and blend, with no data-dependent branch |

## Spatial, clustering and image processing

| Capability | Disposition | MAX kernel, or why not |
|---|---|---|
| `cdist`, `pdist`, `squareform` | Extend | no pairwise distance kernel; a `linalg.matmul` expansion cancels for nearby points, and is the upgrade where throughput matters more |
| `KDTree`, `ConvexHull`, `Delaunay`, `Voronoi`, `Rotation`, `Slerp` | Extend | none in MAX |
| `whiten`, `vq`, `kmeans`, `kmeans2` | Extend | no kernel combines distance and argmin |
| `linkage`, `inconsistent`, `fcluster` | Extend | none; global minimum pair per step, `O(n^3)` |
| `ndimage` filters, `map_coordinates`, `shift`, `zoom`, `rotate`, `affine_transform` | Extend | the `nn.resize` family takes scale factors only |
| `label`, morphology, `distance_transform_edt`, measurements | Extend | none in MAX |

## Input and output

MAX ships no array I/O.

| Capability | Disposition | Notes |
|---|---|---|
| `NMX1` files | SIMD-only surface | numax's own format |
| `.npy`, `.npz` (`savez`, `loadz`) | SIMD-only surface | written in Mojo, no Python dependency; `.npz` is uncompressed |
| `savetxt`, `loadtxt`, `loadtxt_1d` | SIMD-only surface | `delimiter`, `comments`, `skiprows`, `fmt` |

## Different from SciPy

### Names and signatures

| SciPy or NumPy | numax | Why |
|---|---|---|
| `var`, `std`, `where` | `variance`, `stddev`, `select` | Mojo keywords and the standard library package |
| `inv`, `cho_factor`, `cho_solve` | `inverse`, `cholesky`, `cholesky_solve` | spelled out |
| `qr` returning `(Q, R)` | `qr_factor` returning `QR` | the result object owns `solve`; `numax.linalg.qr` returns the tuple |
| `lu_solve(factor, b)` | `LU.solve(b)`, `PivotedLU.solve(b)` | the factorization owns its solve |
| `lu` | pivoted `PLU(p, l, u)` on `Tensor`; unpivoted packed factor on `Array` | a pivot is a branch on data |
| `res.fun`, `res.nit`, `res.success` | `f_x`, `iterations`, `converged` | says what succeeded |
| `a[[2, 0]]`, `a[mask]` | `take`, `compress`, `extract`, `select` | indexing returns a view, and these return copies |
| `scipy.signal.hilbert` | `numax.signal.hilbert` only | `hilbert` at the root is the Hilbert matrix |
| `scipy.stats.uniform` | `uniform_dist` | `uniform` is the sampler |
| `betaincinv(a, b, y)` | `betaincinv(y, a, b)` | matches numax's `betainc(x, a, b)` |
| `dblquad` integrand `f(y, x)` | `f(x, y)` | the integrand is a compile-time function |
| `output="sos"` | `OUTPUT_BA`, `OUTPUT_ZPK`, `OUTPUT_SOS` | a string cannot select a return type |
| `trapezoid(y, x)`, `simpson(y, x)` | same over samples; `trapezoid[f](a, b)` integrates a function | the second form runs at `Dual` |

### Behavior

- `astype` is explicit. There is no dtype promotion.
- `next_fast_len(n)` returns the next power of two, since numax has no radix for
  other primes.
- `ks_1samp` uses the asymptotic law for its two-sided p-value. `ks_2samp`,
  `mannwhitneyu`, `wilcoxon` and `kendalltau` are asymptotic only.
- `maximum` and `minimum` propagate NaN, while `fmax` and `fmin` skip it. This
  matches NumPy but not Mojo's `max` and `min`.
- Set operations treat each NaN as its own value, like `equal_nan=False`.
- `array_split` follows NumPy. `rot90` takes `k` in 0 to 3 only.
- `polyval` and its family take descending coefficients; `horner` takes ascending.
- `hfft` is strict about its length where NumPy truncates.
- `linprog` has no presolve, so equality rows must be independent. A degenerate
  problem can return a different optimal `x` with the same `fun`.
- `milp` has no cuts or heuristics, so hard instances take many more nodes;
  `node_limit` bounds the run.
- SLSQP stops with `converged=False` on an inconsistent linearization.
- `permutation_test` with `"pairings"` counts `n!` arrangements where SciPy
  counts `(n!)^2`.
- `kmeans` starts are reproducible but are not SciPy's draws.
- `tf2sos` can pair repeated zeros differently, with the same product.
- `hypergeom` sampling is capped at 4096 draws.
- `cumulative_simpson`'s `initial` is a flag that prepends zero.
- `solve_discrete_lyapunov` uses the `"bilinear"` method only.
- `interpn` takes its axes as one concatenated vector.
- `polygamma` stops at order 20. For `m >= 1`, `ellipkinc` and `ellipeinc` need
  an amplitude inside `(-pi/2, pi/2)`.
- A `gpu` argument that disagrees with where the tensor lives runs on the host
  and prints one line on `stderr`. Operators choose the device themselves, except
  at `float64`, which stays on the host.

## Not absorbed

| Name | Reason |
|---|---|
| Implicit dtype promotion | conflicts with parameter inference; use `astype` |
| Distributed execution | a different library's job |
| A `Backend` trait | the `gpu: Bool` parameter covers it with no dispatch |
| ML primitives beyond `softmax` | `nn` ships them tuned |
| A run-time autodiff tape | slower than `Gradient` below about sixteen variables; reverse mode is traced at compile time instead |
| `max.algorithm.dual_elementwise` | fuses independent operations, not chained ones, and its closure origins cannot be inferred |
| `multi_dot` | a tensor's shape is in its type, so a chain cannot be one container |
| `numpy.inner` at rank 1, `norm(v, ord=0)` | already `dot` and `count_nonzero` |
| `resize`, `fromfunction` | use `reshape_dyn` with `tile`, and `map` over `arange_n` |
| `numpy.ma` | use NaN with the `nan*` reductions, or an explicit mask |
| `datetime64`, `timedelta64`, structured and string dtypes | `DType` holds numeric scalars only |
| `numpy.polynomial` classes | the legacy functions and `numax.special` bases cover the need |
| `dft`, `invhilbert` | complex entries, and entries past exact `float64` |
| `odeint` | the name means LSODA; use `solve_ivp` |
| `romberg`, `quadrature` | superseded by `quad` and `fixed_quad` |
| `interp1d`, `splrep`, `splev` | use `interp`, the cubic splines or `BSpline` |
| `BarycentricInterpolator` | use `polyfit` or `Chebyshev` |
| `loadmat`, `savemat` | use `.npy` or `.npz` |
| `gammainccinv` | from `1 - gammainc` it would lose the small values it exists for |
| `erfcx`, `dawsn`, `voigt_profile` | one line each over `wofz` |

## Still missing

Core and device limits:

- `matmul`-backed routines are `float32` only on a device: `float64`
  `linalg.matmul` did not compile there at 26.6 (`warp.shuffle`), and is still
  unsupported on a B200 at 26.8.
- `TileTensor` loads assume vector alignment on CUDA, so blocked factorizations
  check the address at run time.
- `float32` `sin`, `cos` and `log` are approximate forms on NVIDIA.
- `take`, `compress` and `extract` have no indexing syntax.
- `partition` is a full sort, `O(n log n)`.
- `map` and `reduce` at a run-time shape are CPU only; the named routines are not.
- Compile-time gradients fall back to `Gradient` past 512 operations, or when a
  kernel takes `sin`, `cos` or `erfc` of a literal.
- `minimize` over `Tensor` needs an explicit `jac`.

Linear algebra:

- `hessenberg`, `sytrd` and `gebrd` need a compile-time shape.
- `lstsq` at a run-time shape supports `method="qr"` only.
- `svd` and `eigh` still use the one-stage reduction.
- `eigh(a, b)` lacks `type=2` and `3`, `subset_by_index`, `subset_by_value` and
  `driver`.
- `lu` lacks `permute_l=True`.
- `expm_cond` is not provided.
- `solve_discrete_lyapunov` lacks `method="direct"`.

Signal and FFT:

- `rfftn` and `irfftn` stop at rank 3.
- `zpk2sos` lacks `keep_odd`, `minimal` and analog sections.
- `convolution_matrix` has the `"full"` mode only.

Special functions and statistics:

- `elliprc`, `elliprj` and `elliprg` are not provided.
- `fisher_exact` is 2x2 only.
- `bootstrap` and `permutation_test` lack `batch=`, `k`-sample and paired
  bootstrap forms, and non-vectorized statistics.

Optimization and integration:

- `trust-constr` is not provided.
- `milp` lacks semi-continuous and semi-integer variables.
- `nquad` is not provided.
- `solve_bvp` lacks unknown parameters, the singular term and analytic Jacobians; the Newton
  system is dense, and an almost-block-diagonal solver is the upgrade.

Interpolation, spatial and clustering:

- `RegularGridInterpolator` is two-dimensional.
- `interpn` lacks `"slinear"`, `"cubic"` and `"pchip"`.
- `make_interp_spline` lacks `bc_type`, periodic splines and vector-valued `c`.
- `make_lsq_spline` and `make_smoothing_spline` are not provided.
- `cdist` lacks `w=`, the boolean metrics, `mahalanobis`, `seuclidean` and
  callables.
- `kmeans2` lacks `minit="random"` and `"++"`.
- `dendrogram`, `cophenet`, `to_tree`, `optimal_leaf_ordering` and the
  `monocrit` criteria are not provided.

A name absent from both this page and [`features.md`](features.md) is an
oversight worth reporting.
