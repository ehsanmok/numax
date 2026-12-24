---
title: Examples gallery
section: Examples
order: 0
summary: Complete catalog of all 30 runnable examples in examples/ across basic, intermediate, and advanced tiers, with commands and guide links.
---

# Examples gallery

Every example in `examples/` is a standalone, tested Mojo file compiled in CI (`pixi run examples-cpu` executes all 23 CPU examples; `pixi run examples-gpu-build` compiles all 7 GPU examples for `sm_80`; `pixi run examples` runs everything on a machine with Metal or CUDA).

```bash
pixi run example-quantum-well   # run any single example (see table below)
pixi run examples-cpu           # run all 23 CPU examples
pixi run examples               # run all 30 examples (requires Metal or CUDA)
```

Every example below is also walked through with full code and commentary in the corresponding guide or tutorial linked on the right.

## Basic examples (`examples/basic/`)

Single-feature entry points introducing one core idea per file.

| Example | Command | What it demonstrates | Walkthrough |
|---|---|---|---|
| `gaussian.mojo` | `pixi run example-gaussian` | One `FloatLike` kernel (`gaussian`) run three ways via `map`: native-width `SIMD` SIMD, `Dual` derivative, and `Compensated` double-double precision over 4,096 points. | [Composable numeric types](../concepts/composable-types.md#one-kernel-three-meanings-plain-dual-compensated) |
| `array_creation.mojo` | `pixi run example-array-creation` | NumPy-named tensor creation (`zeros`, `ones`, `full`, `eye`, `linspace`, `arange_n`) and manipulation (`transpose`, `squeeze`, `stack`, `reshape`, `ravel`, `concatenate`, `split`). | [Tensors and devices](../concepts/tensors-and-devices.md#creation-and-shape-manipulation) |
| `npy_interop.mojo` | `pixi run example-npy-interop` | Zero-Python `.npy` read/write across `f32`, `f64`, and `i32`, inspecting raw `.npy` headers and compile-time dtype/shape validation. | [Image processing and I/O](../guides/image-processing-and-io.md#byte-identical-npy-round-trips-without-python) |
| `activations.mojo` | `pixi run example-activations` | Differentiating `sigmoid`, `swish`, `tanh`, `relu`, `leaky_relu`, and `gelu` via `Dual` with no separate derivative formulas. | [Special functions and precision](../guides/special-functions-and-precision.md#differentiating-activations-and-special-functions) |
| `complex.mojo` | `pixi run example-complex` | `Complex[Float64]` arithmetic and analytic extensions (`exp`, `ln`, `sin`, `cos`) plus `Complex[Dual[Float64]]` holomorphic differentiation of $z^2$. | [Composable numeric types](../concepts/composable-types.md#complex-arithmetic-and-holomorphic-derivatives) |
| `gradient.mojo` | `pixi run example-gradient` | `Gradient[Float64, 2]` computing both partial derivatives of $f(x, y) = x^2 y + \sin(xy)$ in a single evaluation. | [Composable numeric types](../concepts/composable-types.md#multi-variable-gradients-and-full-hessians) |
| `hessian.mojo` | `pixi run example-hessian` | Nesting `Gradient[Dual[Float64], 2]` for a full $2 \times 2$ Hessian and matrix-free Hessian-vector products $H u$ with zero second-order library code. | [Composable numeric types](../concepts/composable-types.md#multi-variable-gradients-and-full-hessians) |

## Intermediate examples (`examples/intermediate/`)

Multi-feature compositions combining two or more subsystems.

| Example | Command | Device | What it demonstrates | Walkthrough |
|---|---|---|---|---|
| `softmax.mojo` | `pixi run example-softmax` | CPU + GPU | MAX `nn.softmax` on CPU compared element-for-element against a 4-kernel GPU pipeline (`reduce_rows` + `broadcast_op_rows`) with max stabilization. | [Batched GPU solves and kernels](batched-gpu-solves.md#four-step-gpu-softmax-with-reduce-rows) |
| `quadrature.mojo` | `pixi run example-quadrature` | CPU | Derivative-free `newton` on $\cos x - x$, 8-point `gauss_legendre` vs 64-point `simpson`/`trapezoid`, differentiating through $\int_0^b e^{-t^2}\,dt$ at `Dual`, and orthogonal polynomials. | [Integration and ODEs](../guides/differential-equations-and-integration.md#quadrature-and-differentiating-through-an-integral) |
| `special_functions.mojo` | `pixi run example-special-functions` | CPU | Full tour of `gamma`/`lgamma` (including negative $x$), `gammainc`, `j0`/`j1`/`y0`/`y1`, arbitrary-order `jv`/`yv`, `airy` Wronskian, `zeta`, `erfinv`, `lambertw`/`lambertw_m1`, `elliptic_k`/`e`, `exp1`/`expi`, `sici`, `hyp2f1`, and `owens_t`, differentiated via `Dual`. | [Special functions and precision](../guides/special-functions-and-precision.md#special-function-identities-and-dual-derivatives) |
| `statistics.mojo` | `pixi run example-statistics` | CPU | `Tensor` reductions (`sum`, `prod`, `median`, `mode`, `argmax`, `cumprod`) alongside 200,000-sample `float32` `variance`/`stddev` comparing `SIMD` vs `Compensated`. | [Statistics and probability](../guides/statistics-and-probability.md#recovering-precision-in-long-summations-with-compensated) |
| `scipy_surface.mojo` | `pixi run example-scipy-surface` | CPU | Side-by-side SciPy entry points: `minimize` (`bfgs`, `cg`, `nelder-mead`), `minimize_scalar`, `root_scalar` (`brentq`, `halley`), `root` (`lm`), `solve_banded`, `toeplitz`, `expm`, `eigvalsh`, `svdvals`, `sqrtm`, `logm`, and `nnls`. | [Optimization](../guides/optimization.md#scipy-style-entry-points-and-method-selection) & [Linear algebra](../guides/linear-algebra.md#banded-toeplitz-and-matrix-functions) |
| `npy_to_cholesky.mojo` | `pixi run example-npy-to-cholesky` | CPU | Full NumPy round trip (`np.save` $\to$ `numpy.load` $\to$ `to_array` $\to$ `cholesky` $\to$ `to_tensor` $\to$ `np.load`) plus $\partial \det(A)/\partial A_{00}$ via `Dual`. | [Linear algebra](../guides/linear-algebra.md#crossing-between-numpy-tensor-and-dual-cholesky) |
| `wave_packet.mojo` | `pixi run example-wave-packet` | CPU | 2-D Gaussian wave packet $\psi(x, y) = e^{-(x^2+y^2)/(2\sigma^2)} e^{ik_x x}$ on a `meshgrid`, density normalization, carrier sign-change counting, and $\partial \langle x^2 \rangle / \partial \sigma$ via `Dual`. | [Wave packets and interference](physics-wave-and-interference.md#2-d-gaussian-wave-packet-and-spread-sensitivity) |
| `interference.mojo` | `pixi run example-interference` | CPU | Two-source 2-D spherical wave interference in a single binary `map`, far-field fringe peak detection, mean fringe spacing, and $\partial \Delta \phi / \partial d$ via `Dual`. | [Wave packets and interference](physics-wave-and-interference.md#two-source-interference-and-phase-sensitivity) |
| `borrowed_views.mojo` | `pixi run example-borrowed-views` | CPU | Zero-copy `TensorView` sub-blocks (`big.block[2, 2](0, 0)`) passed to `cholesky`, `solve`, `det`, `sum`, `mean`, `exp`, in-place view writes mutating the parent, and generic `TensorLike` functions. | [Tensors and devices](../concepts/tensors-and-devices.md#zero-copy-sub-blocks-with-tensorview-and-tensorlike) |
| `clustering.mojo` | `pixi run example-clustering` | CPU | Three 2-D spiral clouds partitioned by `kmeans2` and Ward `linkage` + `fcluster` (verified to agree up to renaming), condensed `pdist`, and `KDTree` `query` / `query_ball_point`. | [Interpolation, spatial, and clustering](../guides/interpolation-spatial-and-clustering.md#end-to-end-clustering-and-kdtree-queries) |
| `image_processing.mojo` | `pixi run example-image-processing` | CPU | Synthetic striped image with two disks: `gaussian_filter` denoising, thresholding, `label`, `distance_transform_edt` recovering exact radii, `binary_erosion`, and $2\times$ cubic `zoom`. | [Image processing and I/O](../guides/image-processing-and-io.md#end-to-end-image-segmentation-and-measurement) |
| `constrained_optimization.mojo` | `pixi run example-constrained-optimization` | CPU | One production plan solved three ways: `linprog` (fractional LP), `milp` (integer branch-and-bound with node count and gap), and `minimize(method="slsqp")` with a quadratic `NonlinearConstraint`. | [Optimization](../guides/optimization.md#one-production-plan-three-ways-lp-milp-and-slsqp) |
| `stats_surface.mojo` | `pixi run example-stats-surface` | CPU | Whole-tensor `norm.cdf`, scalar `norm.ppf`/`sf`, `quantile`/`percentile`, `histogram`, `corrcoef`, `cov`, `pearsonr`, `linregress`, `ttest_ind`, `describe`, and `zscore`. | [Statistics and probability](../guides/statistics-and-probability.md#end-to-end-statistical-analysis-pipeline) |
| `signal_processing.mojo` | `pixi run example-signal-processing` | CPU | Two-tone 50 Hz + 220 Hz recording: `get_window`, `firwin`, `convolve` vs `fftconvolve`, `lfilter`, 4th-order `butter`, `freqz`, zero-phase `filtfilt`, `medfilt`, `savgol_filter`, `welch`, and `find_peaks`. | [FFTs and signal processing](../guides/fft-and-signal-processing.md#end-to-end-two-tone-signal-processing-pipeline) |
| `enclosures.mojo` | `pixi run example-enclosures` | CPU | `Interval` enclosures on `erf` (exact), `j0` (dependency problem + 4-piece subdivision tightening), `gaussian`, and `gamma` (where Lanczos crosses zero), plus `Decimal[1, 6]` exact arithmetic. | [Special functions and precision](../guides/special-functions-and-precision.md#interval-enclosures-and-exact-decimal-arithmetic) |
| `random_ensemble.mojo` | `pixi run example-random-ensemble` | CPU + GPU | 4,096 Monte Carlo RK4 trajectories initialized by `Generator(seed=2026).uniform[gpu=True]`, verifying bit-for-bit identical Philox draws on host and accelerator. | [Integration and ODEs](../guides/differential-equations-and-integration.md#monte-carlo-ode-ensembles-with-bit-identical-cpu-and-gpu-rng) |

## Advanced examples (`examples/advanced/`)

GPU-accelerated ensembles, batched in-thread decompositions, spectral matrix functions, and numerical comparisons.

| Example | Command | Device | What it demonstrates | Walkthrough |
|---|---|---|---|---|
| `gaussian_gpu.mojo` | `pixi run example-gaussian-gpu` | GPU | `SIMD`, `Dual`, and `Compensated` kernels on GPU via `map[gpu=True]`, rank-1 vs rank-3 `.coalesce()`, binary `map`, and thread coarsening (`width=4`) with odd-length tails. | [Batched GPU solves and kernels](batched-gpu-solves.md#gpu-map-coarsening-binary-kernels-and-compensated-precision) |
| `ode.mojo` | `pixi run example-ode` | CPU + GPU | 1,024 Newton-cooling ODE trajectories integrated in parallel on GPU (one thread per trajectory) with exact $\partial y(1)/\partial y_0 = e^{-1.5}$ sensitivities via `Dual`. | [Integration and ODEs](../guides/differential-equations-and-integration.md#gpu-ode-ensembles-with-exact-sensitivities) |
| `unified_tensor_gpu.mojo` | `pixi run example-unified-tensor-gpu` | CPU + GPU | One `Tensor` type across CPU and GPU, `exp[gpu=True]`, `greater[gpu=True]`, `sum[gpu=True]`, `Dynamic` tensors on GPU, and host fallback verification. | [Tensors and devices](../concepts/tensors-and-devices.md#one-tensor-type-across-cpu-and-gpu) |
| `spectral.mojo` | `pixi run example-spectral` | CPU | Full `Tensor`-tier spectral suite checked against defining identities: `eigh` ($AV = V\Lambda$), `svd` ($U\Sigma V^T = A$), `pinv` ($A^+ A = I$), `eigvals`/`schur` ($ZTZ^T = A$), `logm`/`expm`, `sqrtm`, and `funm`. | [Linear algebra](../guides/linear-algebra.md#spectral-decompositions-svd-and-matrix-functions) |
| `optimize.mojo` | `pixi run example-optimize` | CPU | Rosenbrock evaluated at `SIMD`/`Dual`/`Gradient`, Tier 1 `newton` vs Tier 2 `newton_tol` vs `brentq`, BFGS from $(-1.2, 1)$, and a 12-step central-difference sweep proving exact AD beats every step size $h$. | [Optimization](../guides/optimization.md#exact-gradients-vs-finite-differences) |
| `batched_solve.mojo` | `pixi run example-batched-solve` | CPU + GPU | 4,096 $4 \times 4$ SPD Cholesky solves plus $\partial x / \partial A_{00}$ at `Dual` via `map_blocks` and SoA `(k, batch)` layout on CPU SIMD and GPU. | [Batched GPU solves and kernels](batched-gpu-solves.md#4-096-cholesky-solves-and-dual-sensitivities-with-map-blocks) |
| `quantum_well.mojo` | `pixi run example-quantum-well` | CPU + GPU | Discretized 1-D quantum harmonic oscillator: $E_0$, Hellmann-Feynman $dE_0/d\omega$, Newton frequency inversion, and 256 GPU threads each running a $24 \times 24$ `eigh`, `Dual` derivative, and `newton` solve. | [Quantum harmonic oscillator](quantum-well.md) |
