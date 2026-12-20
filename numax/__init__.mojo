"""numax: one kernel, several meanings.

A numerical computing library built on MAX -- what NumPy and SciPy
provide, on MAX's tensors: special functions, dense linear algebra with
its spectral decompositions (`eigh`, `eig`, `svd`, `schur`, `qz`, `einsum`),
sparse matrices and Krylov/direct solvers (`CSR`, `CSC`, `COO`, SpMV/SpMM,
`cg`, `minres`, `bicgstab`, `gmres`, `lsqr`, `eigsh`, `eigs`, `svds`,
`spsolve`), optimization (constrained, global, assignment and linear
programming too), quadrature and stiff/non-stiff ODE solvers, interpolation,
FFTs at any length with first-class `ComplexTensor`, signal processing,
computational geometry and spatial search, clustering and n-d image
processing, distributions and statistics, and a NumPy-named array surface
with `.npy`, `.npz` and text interchange, written in Mojo against MAX's
`TileTensor` and kernel infrastructure. Tensors know where they live, so
every `Tensor` entry point auto-dispatches to the operand's device when
`gpu` is omitted (and still accepts explicit `gpu=True`/`False`).

Two axes, co-equal: a composable type layer, where one kernel written
against `FloatLike` means several things depending on the type it is
called with, and NumPy/SciPy parity built MAX-first, where every kernel
MAX ships is called rather than rewritten and every one it lacks is
written in MAX's idiom.

**One kernel, several meanings.** Every function is written once against
the `FloatLike` trait. The type you call it with decides what comes back:
a value (`Plain`), a derivative (`Dual`), a full gradient (`Gradient`),
extra precision (`Compensated`), exact base-10 fixed point (`Decimal`), a
complex result (`Complex`), or an interval bound (`Interval`). They nest,
so autodiff, precision and complex arithmetic compose instead of each
needing its own copy of every kernel. Because the decompositions,
quadrature rules, ODE steps and root solvers are themselves written this
way, a whole algorithm -- a 24x24 eigensolve, a Newton iteration over it
-- runs inside one GPU thread at `Dual` as readily as at `Plain`
(`examples/advanced/quantum_well.mojo`). `map_blocks` is the batched entry
point: one small problem per lane or per thread, structure-of-arrays so a
lane load is consecutive (`examples/advanced/batched_solve.mojo`, 4096 SPD
4x4 Cholesky solves plus a derivative through them).

**One tensor, every device.** `Tensor` owns a MAX `DeviceBuffer`, so the
`DeviceContext` passed to a factory decides host or device memory: the
same kernel, any accelerator, unmodified. Nothing else changes, and
`.tile()` yields the `TileTensor` every MAX kernel takes, borrowing the
tensor at the mutability of the binding. `Tensor` and the borrowed `TensorView`
both conform to `TensorLike`, so a routine written once against that bound
runs on a whole tensor or on a sub-block of one without a copy, and a
`Tensor` is `DevicePassable`: `enqueue_function` takes it directly and the
kernel receives the view. Its shape lives
in its layout type, so `Static[f32, 2, 3]` and `Dynamic[f32, 2]` -- extents
compiled in, extents supplied at run time -- are one type, not two.
`to_array` lifts a tensor into the conformer tier and `to_tensor` lowers
the answer back: a `Dual` projects to a `(value, derivative)` pair and a
`Gradient[.., n]` to a value plus its partials, one `dtype` tensor per
conformer field, because a tensor element cannot hold the conformer
itself.

**NumPy and SciPy's ground.** The SciPy entry points are spelled the way
SciPy spells them, method strings included, and `.npy`/`.npz`/text files
round-trip byte for byte with NumPy, so a program ported from NumPy ingests
the files it has and hands results back the same way. The full inventory is
`docs/features.md`; what is routed to MAX, written here, or left out on
purpose -- distributed execution, dtype promotion, reverse-mode autodiff --
is `docs/parity.md`, which carries a disposition for every name left out
rather than only the themes.

**Measured, per processor.** CPU and GPU numbers are never mixed into one
comparison, and `docs/performance.md` carries every figure with the
harness that produced it, on an Apple M3 Pro (Metal), an AMD EPYC +
NVIDIA A10G (CUDA), and an Intel Xeon Platinum 8559C + NVIDIA B200 (SM100),
including where this version is slow: the dense factorizations and spectral
decompositions still trail vendor cuSOLVER/LAPACK on small/medium blocks
because each panel step is host-orchestrated, even as `matmul`, `einsum`,
`map`, BLAS-1, sparse SpMV and CPU `rfft` match or beat CuPy, PyTorch and
SciPy on the same machine.

**Accurate on purpose.** Every approximation documents an error bound,
`pixi run accuracy` checks it against mpmath references at 50 digits, and
`Plain` carries its own one-ulp `exp`, `ln` and `erf` at `float64`.

Young and experimental, so APIs may change. Not here yet, each on purpose:
fancy indexing (`take`, `compress`, `put_mask`, `set_at` and `select` are
the spellings), dtype promotion (`astype` is explicit), reverse-mode
autodiff (`Gradient` is forward and was measured against a tape), and
distributed execution. One hardware/upstream limit is not a decision: on a
device everything routed through `matmul` is `float32` only, since MAX's
GEMV has no `float64` shuffle at the 26.8 pin (and Metal has no `float64`).

```mojo
from numax import Dual, FloatLike, Plain, f32

def g[T: FloatLike](x: T) -> T:              # written once, no `dtype`
    return (-(x * x)).exp()

def main():
    print(g(Plain[f32](0.5)).v)              # 0.7788008  -- just the value
    var d = g(Dual[Plain[f32]].seed(0.5))    # derivative seeded to 1
    print(d.value.v, d.deriv.v)              # 0.7788008 -0.7788008
```

## Layout

Subpackages follow NumPy/SciPy naming, so a NumPy or SciPy import has an
obvious counterpart. Each one re-exports its own public surface, and this
root package re-exports all of them, so both spellings work:

```mojo
from numax.prelude import *                # the common surface, one line
from numax import Dual, cholesky, quad     # flat, everything in one place
from numax.linalg import cholesky          # or by subsystem
from numax.linalg import cholesky
```

`numax.prelude` leaves out the names that would shadow a Mojo builtin
(`sum`, `prod`, `min`, `max`, `abs`, `all`, `any`, `round`, `copysign`) so
that a star import is safe; its own docstring lists them and where to
reach them.

| Subpackage | Contents |
|---|---|
| `numax.core` | `FloatLike` and its conformers, `Tensor` and `ComplexTensor` (SoA `re`/`im` with full arithmetic, `@`, `vdot`) creation and manipulation, fluent `Tensor` methods (`.to`, `.cpu`, `.gpu`, `.T`, `.sum`, `.mean`, `.norm`, `.step_slice`, `a[i, :]`, `a[:, j]`), `broadcast_arrays`/`put_mask`/`set_at`, arithmetic and operators, elementwise math, comparisons and logic, sorting and searching, `pi`/`e`. The tensor engine itself -- `map`/`reduce`/`reduce_axis`/`broadcast_op_rows`/`map_blocks` -- is `numax.core.functional`. The NumPy-named surface shares one residency-aware launcher: omit `gpu` and a device-resident tensor runs on its device automatically |
| `numax.special` | Γ and B with their incomplete forms, `erf`/`erfc`/`erfinv`/`erfcinv`, Bessel at integer (`j0`...`y1`) and arbitrary order (`jv`/`yv`/`iv`/`kv`, `spherical_jn`/`spherical_yn`), Airy, Struve, the exponential integrals `expi`/`exp1`/`expn`, `sici`/`fresnel`, `zeta`, `hyp1f1`/`hyp2f1`, Owen's T, Lambert `W`, elliptic `K`/`E`, orthogonal polynomials, `factorial`/`comb`/`perm`/`poch`, the information-theoretic `xlogy`/`rel_entr`/`kl_div`/`entr`, activations, and `logsumexp` over `Tensor` through MAX's `OnlineLogSumExp` monoid. Every one is tier 1: fixed iteration, launchable inside a kernel, with its error bound checked by `pixi run accuracy` |
| `numax.linalg` | The `Tensor` tier, through MAX: `matmul`/`matvec`/`batched_matmul`/`inner`/`tensordot`/`cross` and comptime/runtime `einsum`/`einsum_path` lowered to MAX GEMM; `cholesky`/`lu_factor`/`lu`/`qr_factor`/`qr`/`ldl` (blocked `sytrf`)/`solve` with `.unpack()` tuple destructuring; `solve_triangular`/`cholesky_solve`/`lstsq`/`inverse`/`det`/`slogdet`/`norm`/`trace`/`tensorsolve`/`tensorinv`; full spectral decompositions (`sytrd`, `eigvalsh`/`eigh`, `eig_banded`, `svdvals`/`svd`, `pinv`/`cond`/`matrix_rank`, `hessenberg`, `eigvals`, full complex `eig`, `schur`, `qz`), matrix equations (`solve_sylvester`, `solve_continuous_lyapunov`, `solve_discrete_lyapunov`, `solve_continuous_are`, `solve_discrete_are`), and matrix functions (`expm`, `expm_frechet`, `sqrtm`, `logm`, `funm`, `cosm`/`sinm`, `fractional_matrix_power`) with `Dynamic` parity; structured constructors (`toeplitz`, `hankel`, `circulant`, `companion`, `hilbert`, `pascal`, `hadamard`, ...) and banded/Toeplitz solves. `numax.linalg`'s `Array` tier shares these names for register-resident `FloatLike` differentiation |
| `numax.sparse` | CPU- and GPU-resident sparse formats (`CSRMatrix`, `CSCMatrix`, `COOMatrix`) with format conversions, sparse arithmetic and Gustavson `CSR @ CSR`; parallel CPU and warp-cooperative GPU `spmv`/`spmv_into`/`spmm` and level-scheduled `spsolve_triangular`; `LinearOperator` and device-resident Krylov solvers (`cg`, `minres`, `bicgstab`, `gmres`, `lsqr`), sparse spectral solvers (`eigsh`, `eigs`, `svds`), and direct RCM-ordered `splu`/`spsolve` |
| `numax.optimize` | `minimize` (`bfgs`, `l-bfgs`, `cg`, `powell`, box bounds, `slsqp` under `LinearConstraint`/`NonlinearConstraint`, and `cobyla`), `linprog` and `milp`, `linear_sum_assignment` (rectangular Jonker-Volgenant Hungarian), global optimizers (`differential_evolution`, GPU-batched `differential_evolution_batched`, `dual_annealing`), `root`, `nnls`/`lsq_linear` and `least_squares`/`curve_fit` over `Tensor`; `numax.optimize`'s `Array` tier holds fixed-iteration `newton`/`halley`/`bisection` and `root_scalar`, `root`, `minimize`, `minimize_scalar` and exact-AD `least_squares`/`curve_fit` |
| `numax.integrate` | `trapezoid`/`simpson`/`cumulative_trapezoid`/`cumulative_simpson`/`romb` over sampled `Tensor`s; adaptive `quad`, `quad_vec`, variable-bound `dblquad` and `tplquad`, `solve_ivp` (`RK45`, `Radau` 3-stage 5th-order implicit RK, variable-order 1–5 `BDF` with dense output), `solve_ivp_stiff`, `solve_bvp`; `numax.integrate`'s `Array` tier holds fixed-node Gauss-Legendre/Simpson/trapezoid and `rk4`/`dopri5` that differentiate at `Dual` |
| `numax.interpolate` | `interp`, `horner`, `BSpline`/`make_interp_spline`, non-uniform cubic splines (`CubicSpline`, `PchipInterpolator`, `Akima1DInterpolator`, `CubicHermiteSpline`), `Chebyshev.fit`/`chebval`, `RegularGridInterpolator`/`interpn`, and scattered-data `RBFInterpolator`, `NearestNDInterpolator`, Delaunay-backed `LinearNDInterpolator`, `CloughTocher2DInterpolator` and `griddata(method="nearest"|"linear"|"cubic")`; plus the `Array` tier's differentiable splines and Chebyshev fits |
| `numax.fft` | `fft`/`ifft`, `rfft`/`irfft`, `hfft`/`ihfft`, `fft2`/`ifft2`/`rfft2`/`fftn`/`ifftn`/`rfftn`/`irfftn`, `fftshift`/`ifftshift`, `fftfreq`/`rfftfreq` over `Tensor` and `ComplexTensor` at any length -- SIMD radix-4/radix-2 on CPU, single-CTA shared-memory GPU FFT up to `n = 4096`, Bluestein for arbitrary lengths; `dct`/`idct`/`dst`/`idst`/`dctn`/`dstn` types I–IV; plus the differentiable `Array` tier |
| `numax.signal` | `convolve`/`correlate`/`convolve2d`/`correlate2d` and `rfft`-backed `fftconvolve`, window factories, `lfilter`/`filtfilt`/`sosfilt`/`sosfiltfilt`/`deconvolve`, `medfilt`, `detrend`, `savgol_filter`, `resample`/`resample_poly`/`upfirdn`, `firwin`, `periodogram`/`welch`/`spectrogram`/`stft`, `hilbert` (`numax.signal.hilbert`), `find_peaks`/`find_peaks_cwt`/`peak_widths`, and IIR design `butter`/`cheby1`/`cheby2`/`ellip`/`bessel`/`iirfilter` with `freqz`/`sosfreqz`/`group_delay` |
| `numax.stats` | NumPy reductions (`sum`/`mean`/`median`/`mode`/`argmax`/`cumsum`/...), `quantile`/`percentile` (13 methods), `nan*` reductions, `histogram`/`histogram2d`/`histogramdd`/`bincount`/`digitize`, correlation/regression (`cov`, `corrcoef`, `pearsonr`, `spearmanr`, `kendalltau`, `linregress`, `rankdata`, `zscore`), shape statistics, hypothesis tests (`ttest_*`, `chisquare`, `ks_1samp`/`ks_2samp`, `f_oneway`, `mannwhitneyu`, `wilcoxon`, `shapiro`, `anderson`, `kruskal`, `levene`, `bartlett`, `fisher_exact`, `chi2_contingency`, `binomtest`, `normaltest`, `jarque_bera`), `ecdf`/`gaussian_kde`/`gaussian_kde_nd`, `bootstrap`/`permutation_test`, `scipy.stats` univariate distributions over scalars and `Tensor`s, multivariate distributions (`multivariate_normal`, `dirichlet`, `wishart`), and Philox `Generator` sampling on host or device |
| `numax.spatial` | `cdist`/`pdist`/`squareform` in seven metrics, `KDTree` (`query`, `query_ball_point`, `query_pairs`, `count_neighbors`, Minkowski `p`-norms), computational geometry (`ConvexHull`, `Delaunay` with `find_simplex`, `Voronoi`), and 3-D `Rotation` (`from_quat`/`from_matrix`/`from_euler`/`from_rotvec`, `.apply` on CPU/GPU) with `Slerp` |
| `numax.cluster` | `kmeans`/`kmeans2`/`vq`/`whiten` and `hierarchy.linkage`/`inconsistent`/`fcluster` |
| `numax.ndimage` | N-d filters (`gaussian_filter`, `uniform_filter`, `median_filter`, `minimum_filter`, `maximum_filter`, `correlate`, `convolve`, per-axis `sigma`/`size`), B-spline `zoom`/`shift`/`map_coordinates`/`affine_transform`/`rotate` (CPU+GPU), `label`, `find_objects`, `sum_labels`, `center_of_mass`, binary (`binary_erosion`/`dilation`/`opening`/`closing`/`fill_holes`) and greyscale (`grey_erosion`/`dilation`) morphology, and exact Euclidean distance transform. Qualified import only (`from numax.ndimage import ...`) |
| `numax.io` | NumPy `.npy` (`numpy.load`/`numpy.save`) and `.npz` archive (`savez`/`loadz`/`NpzArchive`/`NpzFile`) byte-compatible with NumPy, delimited text (`savetxt`/`loadtxt`/`loadtxt_1d`), and numax's `NMX1` (`nmx.save`/`nmx.load`). Printing is `print(a)` |

## The two tiers

**Tier 1** is everything with a fixed iteration count and no per-lane
branching, and therefore launchable inside a GPU thread: the special
functions, `numax.linalg`'s `Array` tier, the fixed-step algorithms. **Tier 2**
is `numax.linalg`'s `Tensor` tier (host-orchestrated, though `gpu=True` still
runs MAX's GPU kernels), `optimize`, the adaptive half of `integrate`,
`sorting` and `io`: `Plain`-only, free to loop or branch on data. `ops`,
`elementwise`, `logic` and the reductions are tier 2 in shape and run
through MAX on either processor, chosen by one `gpu` parameter. Every
subpackage's docstring declares its tier, and tier 1 never calls tier 2.

Design rationale: `docs/architecture.md`. What numax absorbs from
NumPy/SciPy, routes to MAX, or leaves out: `docs/parity.md`.
"""

# Numeric types: the `FloatLike` trait and its conformers, plus the
# `Tensor` surface (creation, arithmetic, elementwise math, comparisons,
# sorting) built over `TileTensor` -- `numax.core`.
from .core.tensor import (
    Dynamic,
    Static,
    Tensor,
    arange,
    arange_n,
    array_split,
    atleast_3d,
    broadcast_shapes,
    broadcast_arrays,
    broadcast_to,
    put_mask,
    set_at,
    asarray,
    atleast_1d,
    atleast_2d,
    concatenate,
    concatenate_dyn,
    copy,
    diag,
    diagflat,
    diagonal,
    dstack,
    empty,
    empty_dyn,
    empty_like,
    expand_dims,
    eye,
    flatten,
    flip,
    full,
    full_dyn,
    full_like,
    geomspace,
    hstack,
    identity,
    linspace,
    logspace,
    meshgrid,
    moveaxis,
    ones,
    ones_dyn,
    ones_like,
    ravel,
    repeat,
    reshape,
    roll,
    reshape_dyn,
    rot90,
    slice,
    split,
    split_dyn,
    stack_dyn,
    squeeze,
    stack,
    swapaxes,
    tile,
    transpose,
    to_array,
    to_tensor,
    tri,
    pad,
    pad_constant,
    pad_edge,
    pad_reflect,
    tril,
    triu,
    vander,
    vstack,
    zeros,
    zeros_dyn,
    zeros_like,
)
from .core._drive import fallback_policy, set_fallback
from .core.compensated import Compensated
from .core.complex import Complex
from .core.complex_tensor import (
    ComplexTensor,
    DynamicComplex,
    StaticComplex,
    complex_from_polar,
    complex_ones,
    complex_zeros,
    complex_zeros_dyn,
    vdot,
)
from .core.constants import e, e_at, pi, pi_at
from .core.decimal import Decimal
from .core.dual import Dual
from .core.elementwise import (
    abs,
    arccos,
    arccosh,
    arcsin,
    arcsinh,
    arctan,
    arctan2,
    arctanh,
    cbrt,
    ceil,
    clip,
    copysign,
    cos,
    cosh,
    degrees,
    diff,
    ediff1d,
    exp,
    exp2,
    expm1,
    floor,
    fmax,
    fmin,
    gradient,
    heaviside,
    hypot,
    log,
    log10,
    log1p,
    log2,
    logaddexp,
    logaddexp2,
    maximum,
    minimum,
    nan_to_num,
    radians,
    reciprocal,
    remainder,
    rint,
    round,
    rsqrt,
    sign,
    sin,
    sinc,
    sinh,
    sqrt,
    square,
    tan,
    trunc,
    unwrap,
)
from .core.gradient import Gradient
from .core.interval import Interval
from .core.logic import (
    all,
    allclose,
    any,
    array_equal,
    equal,
    greater,
    greater_equal,
    isclose,
    isfinite,
    isinf,
    isnan,
    isneginf,
    isposinf,
    less,
    less_equal,
    logical_and,
    logical_not,
    logical_or,
    logical_xor,
    not_equal,
)
from .core.numeric import FloatLike
from .core.tensorlike import (
    TensorLike,
    TensorView,
    TensorViewOver,
    dim,
    is_row_major,
)
from .core.ops import (
    add,
    astype,
    bitwise_and,
    bitwise_or,
    bitwise_xor,
    divide,
    floor_divide,
    gcd,
    invert,
    lcm,
    left_shift,
    mod,
    multiply,
    negative,
    power,
    right_shift,
    subtract,
)
from .core.plain import Plain
from .core.dtypes import (
    bf16,
    bool,
    f8e3m4,
    f8e4m3fn,
    f8e4m3fnuz,
    f8e5m2,
    f8e5m2fnuz,
    f16,
    f32,
    f64,
    i8,
    i16,
    i32,
    i64,
    u8,
    u16,
    u32,
    u64,
)
from .core.sorting import (
    UniqueCountsResult,
    UniqueInverseResult,
    all_nonzero,
    any_nonzero,
    argpartition,
    argsort,
    argwhere,
    compress,
    count_nonzero,
    extract,
    intersect1d,
    isin,
    nonzero,
    partition,
    put,
    searchsorted,
    select,
    setdiff1d,
    sort,
    take,
    take_along_axis,
    top_k,
    union1d,
    unique,
    unique_counts,
    unique_inverse,
)

# Special functions and activations -- `numax.special`.
from .special.activations import (
    gaussian,
    gelu,
    leaky_relu,
    relu,
    sigmoid,
    softmax,
    swish,
    tanh,
)
from .special.airy import airy
from .special.bessel import (
    iv,
    ive,
    j0,
    j1,
    jv,
    kv,
    kve,
    spherical_jn,
    spherical_yn,
    y0,
    y1,
    yv,
)
from .special.beta import beta, betainc, betaincc, betaincinv, betaln
from .special.elliptic import (
    elliprd,
    elliprf,
    ellipeinc,
    ellipkinc,
    elliptic_e,
    elliptic_k,
)
from .special.erf import erf, erfc, erfcinv, erfinv
from .special.gamma import (
    comb,
    digamma,
    factorial,
    gamma,
    gammainc,
    gammaincc,
    gammaincinv,
    gammasgn,
    lgamma,
    perm,
    poch,
)
from .special.faddeeva import wofz
from .special.expint import exp1, expi, expn, fresnel, sici
from .special.hyper import hyp1f1, hyp2f1
from .special.zeta import polygamma, zeta
from .special.information import (
    entr,
    expit,
    kl_div,
    log_expit,
    logit,
    rel_entr,
    xlog1py,
    xlogy,
)
from .special.normal import log_ndtr, ndtr, ndtri
from .special.logsumexp import logsumexp
from .special.lambertw import lambertw, lambertw_m1
from .special.legendre import legendre_p
from .special.orthopoly import chebyshev_t, chebyshev_u, hermite_h, laguerre_l
from .special.owens import owens_t
from .special.struve import struve

# Dense linear algebra over `Tensor` -- `numax.linalg`. The `Array` tier is
# `numax.linalg`'s `Array` tier and shares these names, so it is not re-exported.
from .linalg import (
    Polar,
    RQ,
    asum,
    axpy,
    batched_matmul,
    block_diag,
    cho_solve_banded,
    cholesky,
    cholesky_banded,
    cholesky_solve,
    circulant,
    companion,
    cond,
    convolution_matrix,
    cosm,
    cross,
    det,
    dot,
    eigh,
    eigvals,
    eigvalsh,
    expm,
    fractional_matrix_power,
    NORM_FRO,
    funm,
    hankel,
    hessenberg,
    hilbert,
    NORM_INF,
    inner,
    inverse,
    khatri_rao,
    kron,
    logm,
    lstsq,
    ldl,
    lu,
    lu_factor,
    matmul,
    matrix_power,
    matrix_rank,
    matvec,
    NORM_NEG_INF,
    norm,
    nrm2,
    null_space,
    orth,
    outer,
    pinv,
    polar,
    qr_factor,
    rq,
    schur,
    sinm,
    slogdet,
    solve,
    solve_banded,
    solve_circulant,
    solve_continuous_are,
    solve_continuous_lyapunov,
    solve_discrete_lyapunov,
    solve_sylvester,
    solve_toeplitz,
    DynamicLDL,
    EigenResult,
    EinsumPath,
    QZResult,
    eig,
    eig_banded,
    einsum,
    einsum_path,
    expm_frechet,
    qz,
    solve_discrete_are,
    solve_triangular,
    solveh_banded,
    sqrtm,
    svd,
    svdvals,
    sytrd,
    Bidiagonal,
    tanm,
    tensordot,
    Eigh,
    DynamicEigenvalues,
    DynamicEigh,
    DynamicSchur,
    DynamicSVD,
    tensorinv,
    LU,
    DynamicLU,
    QR,
    DynamicQR,
    tensorsolve,
    SVD,
    Tridiagonal,
    toeplitz,
    trace,
)

# Minimization and least-squares fitting -- `numax.optimize`, the `Tensor`
# tier. The scalar root finders and minimizers, the vector `root`,
# `nelder_mead` and the `Gradient`-exact fits are `numax.optimize`'s `Array` tier.
from .optimize.least_squares import FitResult, curve_fit, least_squares
from .optimize.linear import LinearResult, lsq_linear, nnls
from .optimize.linprog import Bounds, LinprogResult, linprog
from .optimize.assignment import AssignmentResult, linear_sum_assignment
from .optimize.global_opt import (
    GlobalOptResult,
    cobyla,
    differential_evolution,
    differential_evolution_batched,
    dual_annealing,
)
from .optimize.milp import LinearConstraint, MilpResult, milp
from .optimize.slsqp import NonlinearConstraint
from .optimize.minimize import MinimizeResult, minimize
from .optimize.root import RootResult, root

# Quadrature and ODE solvers -- `numax.integrate`.
from .integrate.integrate import (
    ScalarIVPResult,
    DenseOutput,
    IVPSolution,
    QuadResult,
    IVPResult,
    dblquad,
    fixed_quad,
    quad,
    quad_vec,
    solve_ivp,
    solve_ivp_stiff,
    tplquad,
)
from .integrate.stiff import StiffIVPResult, solve_ivp_bdf, solve_ivp_radau
from .integrate.bvp import BVPResult, solve_bvp
from .spatial.distance import cdist, pdist, squareform
from .spatial.geometry import ConvexHull, Delaunay, Voronoi
from .spatial.kdtree import BallPoints, KDQuery, KDTree
from .spatial.transform import Rotation, Slerp
from .cluster.hierarchy import fcluster, inconsistent, linkage
from .cluster.vq import (
    KMeans2Result,
    KMeansResult,
    VQResult,
    kmeans,
    kmeans2,
    vq,
    whiten,
)
from .integrate.ode import Step, dopri5, dopri5_step, rk4_system
from .integrate.quadrature import (
    cumulative_simpson,
    cumulative_trapezoid,
    romb,
    simpson,
    trapezoid,
)

# Interpolation -- `numax.interpolate`. `horner` carries both tiers'
# overloads; the `FloatLike` spline and Chebyshev fit are `numax.interpolate`
# names rather than flat ones.
from .interpolate.interp import (
    horner,
    interp,
    polyder,
    polyfit,
    polyint,
    polyval,
    roots,
)
from .interpolate.bspline import BSpline, make_interp_spline
from .interpolate.spline import (
    Akima1DInterpolator,
    CubicHermiteSpline,
    CubicSpline,
    PchipInterpolator,
)
from .interpolate.chebyshev import Chebyshev, chebval
from .interpolate.grid import RegularGridInterpolator, interpn
from .interpolate.scattered import (
    CloughTocher2DInterpolator,
    LinearNDInterpolator,
    NearestNDInterpolator,
    RBFInterpolator,
    griddata,
)

# Discrete Fourier transforms -- `numax.fft`, the `Tensor` tier.
# `circular_convolve` is `Array`-tier only, one import away at
# `numax.fft`'s `Array` tier.
from .fft.fft import (
    Spectrum,
    fft,
    fft2,
    fftfreq,
    fftn,
    fftshift,
    hfft,
    ifft,
    ifft2,
    ifftn,
    ifftshift,
    ihfft,
    irfft,
    irfft2,
    irfftn,
    next_fast_len,
    rfft,
    rfft2,
    rfftfreq,
    rfftn,
)
from .fft.trig import dct, dctn, dst, dstn, idct, idctn, idst, idstn

# Convolution, correlation, windows -- `numax.signal`, the `Tensor` tier;
# the `FloatLike` half is `numax.signal`'s `Array` tier.
from .signal.convolution import (
    MODE_FULL,
    MODE_SAME,
    MODE_VALID,
    convolve,
    convolve2d,
    correlate,
    correlate2d,
    fftconvolve,
)

# The square *wave* is `numax.signal.square`; `square` here is `x * x`.
from .signal.waveforms import chirp, sawtooth
from .signal.windows import (
    bartlett,
    blackman,
    boxcar,
    chebwin,
    flattop,
    get_window,
    hamming,
    hann,
    kaiser,
    nuttall,
    tukey,
)
from .signal.filters import (
    DeconvolveResult,
    deconvolve,
    detrend,
    filtfilt,
    firwin,
    LfilterResult,
    lfilter,
    lfilter_zi,
    lfiltic,
    medfilt,
    resample,
    resample_poly,
    upfirdn,
    savgol_filter,
    sosfilt,
    sosfilt_zi,
    sosfiltfilt,
)

# `hilbert` the transform stays at `numax.signal.hilbert`: the flat surface
# already owns `hilbert` the matrix from `numax.linalg`, and one name is
# exported from one module here, as everywhere.
from .signal.spectral import (
    STFT,
    Periodogram,
    Spectrogram,
    periodogram,
    spectrogram,
    stft,
    welch,
)
from .signal.peaks import (
    PeakWidths,
    argrelextrema,
    argrelmax,
    argrelmin,
    find_peaks,
    find_peaks_cwt,
    peak_widths,
)
from .signal.design import (
    OUTPUT_BA,
    OUTPUT_SOS,
    OUTPUT_ZPK,
    FilterOrder,
    FrequencyResponse,
    GroupDelay,
    TransferFunction,
    ZerosPolesGain,
    bessel,
    bilinear,
    butter,
    buttord,
    cheb1ord,
    cheb2ord,
    cheby1,
    cheby2,
    ellip,
    ellipord,
    freqz,
    group_delay,
    iirfilter,
    iirnotch,
    iirpeak,
    sos2tf,
    sosfreqz,
    tf2sos,
    tf2zpk,
    zpk2sos,
)

# Statistics, distributions, sampling -- `numax.stats`. The nine
# distribution namespaces stay behind `numax.stats.`: `gamma` and `beta`
# would collide with the special functions, and a root `t` or `f` names
# nothing a reader could guess.
from .stats.random import (
    Generator,
    exponential,
    normal,
    randbool,
    randint,
    seed,
    uniform,
)
from .stats.quantiles import (
    iqr,
    nanmedian,
    nanpercentile,
    nanquantile,
    percentile,
    quantile,
)
from .stats.histograms import (
    Histogram,
    Histogram2D,
    HistogramDD,
    bincount,
    digitize,
    histogram,
    histogram2d,
    histogramdd,
)
from .stats.correlation import (
    CorrelationResult,
    LinregressResult,
    corrcoef,
    cov,
    kendalltau,
    linregress,
    pearsonr,
    rankdata,
    spearmanr,
    zscore,
)
from .stats.descriptive import (
    Description,
    describe,
    entropy,
    gmean,
    hmean,
    kurtosis,
    sem,
    skew,
    trim_mean,
)
from .stats.hypothesis import (
    AndersonResult,
    TestResult,
    anderson,
    chisquare,
    f_oneway,
    ks_1samp,
    ks_2samp,
    mannwhitneyu,
    shapiro,
    ttest_1samp,
    ttest_ind,
    ttest_rel,
    wilcoxon,
)
from .stats.density import ECDFResult, ecdf, gaussian_kde, gaussian_kde_nd
from .stats.multivariate import dirichlet, multivariate_normal, wishart
from .stats.nanfunctions import (
    nanargmax,
    nanargmin,
    nanmax,
    nanmean,
    nanmin,
    nanprod,
    nanstd,
    nansum,
    nanvar,
)
from .stats.statistics import (
    average,
    moment,
    ptp,
    argmax,
    argmin,
    cumprod,
    cumsum,
    max,
    mean,
    median,
    min,
    mode,
    prod,
    stddev,
    sum,
    variance,
)

# Tensor I/O -- `numax.io`.
from .io.io import nmx
from .io.npz import NpzArchive, NpzFile, loadz, savez
from .io.text import loadtxt, loadtxt_1d, savetxt
from .sparse import (
    COOMatrix,
    CSCMatrix,
    CSRMatrix,
    LinearOperator,
    SparseEigResult,
    SparseEighResult,
    SparseLU,
    SparseSVDResult,
    SparseSolveResult,
    bicgstab,
    cg,
    diags_sparse,
    eigs,
    eigsh,
    eye_sparse,
    gmres,
    lsqr,
    minres,
    random_sparse,
    spdiags,
    splu,
    spmm,
    spmv,
    spmv_into,
    spsolve,
    spsolve_triangular,
    svds,
)
from .io.npy import numpy
