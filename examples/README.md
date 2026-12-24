# Examples

Runnable examples, tiered by complexity. Each is a single Mojo file
invoked with `mojo -I .`:

```bash
pixi run example-gaussian            # or any single example -- see pixi.toml
pixi run examples-cpu                # every CPU example, in sequence
pixi run examples                    # CPU + GPU examples (needs a GPU)
```

## basic/

Single-feature entry points -- one concept per file.

| File | What it shows |
|---|---|
| [gaussian.mojo](basic/gaussian.mojo) | `SIMD` / `Dual` / `Compensated` three ways, via `numax.core.functional.map` at native SIMD width, checked against a reference. |
| [array_creation.mojo](basic/array_creation.mojo) | `numax.core.tensor`'s NumPy-named creation (`zeros`/`ones`/`full`/`eye`/`linspace`) and manipulation (`transpose`/`squeeze`/`stack`) surface over `TileTensor`. |
| [npy_interop.mojo](basic/npy_interop.mojo) | NumPy `.npy` read and written directly with `numax.io.numpy.load`/`.save` — byte-identical to `numpy.save`, so a ported program can ingest the files it already has. No Python or NumPy involved. |
| [activations.mojo](basic/activations.mojo) | Activations differentiated via `Dual`, checked against their closed-form derivatives. |
| [complex.mojo](basic/complex.mojo) | `Complex[Float64]` arithmetic, plus `Complex[Dual[Float64]]` differentiating `z^2` holomorphically. |
| [gradient.mojo](basic/gradient.mojo) | `Gradient[Float64, 2]` recovering both partial derivatives of a two-variable kernel from one call. |
| [hessian.mojo](basic/hessian.mojo) | `Gradient[Dual[Float64], 2]` producing a full Hessian (and Hessian-vector products) purely by nesting, with no second-order code in either type. |

## intermediate/

Multi-feature compositions -- more than one concept per file.

| File | What it shows |
|---|---|
| [softmax.mojo](intermediate/softmax.mojo) | Row-wise softmax on CPU and GPU, checked against each other and against each row summing to 1. |
| [quadrature.mojo](intermediate/quadrature.mojo) | Root-finding from `f` alone, 8-point Gauss-Legendre against a 64-point uniform grid, and differentiating through an integral. |
| [special_functions.mojo](intermediate/special_functions.mojo) | Every special function (erf, gamma, Bessel, Lambert W, elliptic integrals, orthogonal polynomials) differentiated via `Dual`. |
| [statistics.mojo](intermediate/statistics.mojo) | `numax.stats`'s `SIMD`-only tensor surface (`sum`/`median`/`argmax`/...), plus `variance`/`stddev` at `Compensated` recovering precision a long summation would lose at `SIMD`. |
| [scipy_surface.mojo](intermediate/scipy_surface.mojo) | The SciPy entry points side by side with the SciPy they mirror, `method=` strings included: `minimize` (`nelder-mead`, `l-bfgs` with bounds), `root_scalar`, `minimize_scalar`, `solve_banded`, `expm`, `eigvalsh`/`svdvals`/`sqrtm`, `nnls`. No derivative is ever passed, because the objective is a `FloatLike` kernel the optimizer evaluates at `Dual` or `Gradient` itself. |
| [npy_to_cholesky.mojo](intermediate/npy_to_cholesky.mojo) | The seam between numax's two array types, starting from NumPy itself: a matrix built by `numpy` through `std.python` and saved, loaded back as a `Tensor`, lifted with `to_array` into the `FloatLike` layer, factored by `numax.linalg.cholesky` and checked against `np.linalg.cholesky`, then lowered with `to_tensor` and saved for NumPy to reload. The same lift at `Dual` yields `d(det A)/dA[0,0]`, which is the part NumPy has no answer for. |
| [wave_packet.mojo](intermediate/wave_packet.mojo) | A 2-D Gaussian wave packet on a `meshgrid`: the density along a cut, the carrier recovered by counting sign changes of `Re psi`, and the packet's spread differentiated with respect to its own width -- `d<x^2>/d(sigma)` from the same kernel that computes `<x^2>`. |
| [interference.mojo](intermediate/interference.mojo) | Two-source interference over a coordinate grid in one `map`, with the fringe maxima and their spacing measured down the far column, plus the far-field phase differentiated with respect to the slit separation. |
| [borrowed_views.mojo](intermediate/borrowed_views.mojo) | `Tensor` and `TensorView` behind the one `TensorLike` bound: `cholesky`, `solve` and `det` on a quadrant of a larger matrix through a `TensorView` with no copy, `sum`/`mean` on one row, a write through a `TensorView` landing in the parent, and a routine written once against the bound called with both. |
| [clustering.mojo](intermediate/clustering.mojo) | `numax.cluster` and `numax.spatial` on three blobs of points: `kmeans2` from a rough guess and `linkage("ward")` plus `fcluster` with none, checked to agree up to renaming, then a `KDTree`'s nearest-neighbor and fixed-radius queries against the true centers. |
| [image_processing.mojo](intermediate/image_processing.mojo) | `numax.ndimage` on a synthetic image: `gaussian_filter` washing out stripes, `label` counting the disks in SciPy's numbering, `distance_transform_edt` reading each radius back, `binary_erosion` and a cubic `zoom`. |
| [constrained_optimization.mojo](intermediate/constrained_optimization.mojo) | One production plan three ways: `linprog`'s fractional optimum, `milp`'s whole-unit one with its node count and gap, and `minimize(method="slsqp")` on a diminishing-returns version under a `NonlinearConstraint` budget it ends on. |
| [stats_surface.mojo](intermediate/stats_surface.mojo) | `scipy.stats` and the NumPy statistics over a `Tensor`: `norm.cdf` of a whole tensor in one launch, quantiles, a histogram, the correlation family, a regression and a t-test |
| [signal_processing.mojo](intermediate/signal_processing.mojo) | `scipy.signal` end to end on one two-tone recording: `firwin` and `butter` design, `convolve` against `fftconvolve`, `lfilter`/`filtfilt`, `medfilt`/`savgol_filter`, and `welch` with `find_peaks` recovering both tones |
| [enclosures.mojo](intermediate/enclosures.mojo) | The special functions at `Interval` and `Decimal`: `erf` enclosing its range exactly, `j0` enclosing loosely and tightening under subdivision, the dependency problem on `exp(-x*x)`, `gamma` where an interval stops being an enclosure, and `0.1 + 0.2 == 0.3` exactly with the transcendentals at fixed-point precision. |
| [random_ensemble.mojo](intermediate/random_ensemble.mojo) | `numax.stats.uniform` drawing an ODE ensemble's initial conditions on CPU, versus `std.random.philox.Random` drawing them independently per GPU thread inside a `map[gpu=True]` kernel. Needs a GPU. |

## advanced/

The deep end: GPU kernels, ensembles, and the algorithms with the most
moving parts. The GPU ones need real hardware, and the note below says
which those are.

| File | What it shows |
|---|---|
| [gaussian_gpu.mojo](advanced/gaussian_gpu.mojo) | The same kernel and types as `basic/gaussian.mojo` run on GPU via `numax.core.functional.map[gpu=True]`, no code changes versus the CPU example. |
| [ode.mojo](advanced/ode.mojo) | 1024 ODE trajectories, one GPU thread each, with solution sensitivities from the same integrator. |
| [unified_tensor_gpu.mojo](advanced/unified_tensor_gpu.mojo) | One `numax.core.tensor.Tensor` type on both devices: the `DeviceContext` handed to the factory decides host or accelerator, the `TileTensor` view MAX kernels see is the same either way, and the two results agree to within one float32 ulp. Also the routed NumPy-named surface on the accelerator -- `exp[gpu=True]` and `greater[gpu=True]` instead of a download and a host loop -- and a last section running both over a `Dynamic`, whose extents are run-time values, because `elementwise` computes its grid from a run-time `Coord`. |
| [spectral.mojo](advanced/spectral.mojo) | Eigenvalues, singular values and matrix functions over `Tensor`: `eigvalsh`/`eigh`, `svdvals`/`svd` with `pinv`/`cond`/`matrix_rank`, `eigvals`/`schur` on a matrix with complex pairs, and `logm`/`sqrtm`/`funm` on the Schur form, each checked against the identity that defines it |
| [optimize.mojo](advanced/optimize.mojo) | Minimization and root finding with the derivative exact rather than estimated: the objective is evaluated at `SIMD`, `Dual` and `Gradient` as the optimizer needs, a root is found two ways, Rosenbrock is minimized with `bfgs` from the classic bad start, and the exact gradient is measured against the best finite difference a sweep of step sizes can produce. |
| [batched_solve.mojo](advanced/batched_solve.mojo) | 4096 SPD 4x4 systems solved at once through `numax.core.functional.map_blocks`: one lane gets a whole problem rather than one scalar, so `numax.linalg`'s `Array` tier's `cholesky` and `cholesky_solve` run inside the thread, and `dx/dA00` for every system comes out of the same factorization at `Dual`. Structure-of-arrays `(k, batch)` packing, CPU lanes and GPU, checked by the residual and against a `float64` central difference on the host. |
| [quantum_well.mojo](advanced/quantum_well.mojo) | One discretized Schrodinger operator, four answers from one `FloatLike` function: the ground-state energy, `dE0/dw` by Hellmann-Feynman at `Dual`, the frequency that hits a target energy via `newton`, and a 256-well sweep with the whole 24x24 `eigh` inside a single GPU thread -- then the `Dual` and `newton` answers per thread too, all at `float32` so Metal runs it, agreeing with the CPU path to a few ulp. |

## GPU note

`gaussian_gpu.mojo`, `softmax.mojo`, `ode.mojo`, `random_ensemble.mojo`,
`unified_tensor_gpu.mojo`, `quantum_well.mojo` and `batched_solve.mojo`
launch GPU kernels alongside their CPU paths.
They need a real GPU -- Metal or CUDA, whichever `DeviceContext` finds --
and no GitHub-hosted runner has either, so they're a local-only check;
`pixi run examples-cpu` skips them, `pixi run examples` includes them.
