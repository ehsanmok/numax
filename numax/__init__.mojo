"""`numax`: numerical computing for Mojo on MAX.

One kernel, several meanings, any device.

νMAX (`numax`) brings NumPy and SciPy's numerical computing surface to Mojo on
MAX.

`Tensor` owns a MAX `DeviceBuffer` and exposes MAX's `TileTensor`. Elementwise
math, reductions, `matmul`, `einsum`, and FFTs run on the operand's device;
factorizations and solvers take `gpu=True`. νMAX calls MAX kernels where MAX
ships them and extends the rest in MAX's idiom with zero per-vendor code.

Kernels, decompositions, quadrature rules, ODE steps, and root finders written
against `FloatLike` run unchanged at native `SIMD`/`Float32`/`Float64`
(via Mojo 1.3's retroactive `__extension SIMD(FloatLike)`), `Dual` (exact
forward-mode derivatives), `Gradient` (full gradients), `Compensated`
(extended precision), `Complex`, `Interval`, or `Decimal`, and they nest.
`grad`, `jacobian`, `hvp`, and `hessian` go further: the compiler traces the
kernel, differentiates it in reverse, and unrolls the result, so a gradient is
plain arithmetic a GPU thread can run.

Subpackages cover dense and sparse linear algebra, FFTs with `ComplexTensor`,
signal processing, special functions, statistics and distributions,
optimization, ODEs and quadrature, interpolation, spatial geometry,
clustering, n-d image processing, arbitrary-precision integers, and
`.npy`/`.npz`/text I/O.

```mojo
from numax import Dual, FloatLike

def g[T: FloatLike](x: T) -> T:
    return (-(x * x)).exp()

def main():
    print(g(Float32(0.5)))                   # 0.7788008  value
    var d = g(Dual[Float32].seed(0.5))       # derivative seeded to 1
    print(d.value, d.deriv)                  # 0.7788008 -0.7788008
```

## Layout

Subpackages follow NumPy and SciPy naming. Each re-exports its own public
surface, and this root package re-exports all of them (except `numax.ndimage`,
which stays a qualified import so its n-d `convolve`/`correlate` never collide
with `numax.signal`).

```mojo
from numax.prelude import *                # common surface in one line
from numax import Dual, cholesky, quad     # flat root surface
from numax.linalg import cholesky          # single subsystem
```

`numax.prelude` omits names that shadow Mojo builtins (`sum`, `prod`, `min`,
`max`, `abs`, `all`, `any`, `round`, `copysign`) and the distribution
namespaces (`norm`, `gamma`, `beta`, and siblings) so a star import stays safe.

| Subpackage | Domain |
|---|---|
| `numax.core` | `FloatLike` and its seven conformers, `Tensor`, `ComplexTensor`, `TensorView`, elementwise math, comparisons, sorting, and `numax.core.functional` (`map`, `reduce`, `map_blocks`) |
| `numax.linalg` | Dense BLAS, `einsum`, factorizations (`cholesky`, `lu`, `qr`, `ldl`), spectral decompositions (`eigh`, `eig`, `svd`, `schur`, `qz`), matrix functions, control equations, and differentiable `Array` overloads |
| `numax.sparse` | CPU and GPU `CSRMatrix`/`CSCMatrix`/`COOMatrix`, `spmv`/`spmm`, `LinearOperator`, Krylov solvers (`cg`, `minres`, `bicgstab`, `gmres`, `lsqr`), `eigsh`/`eigs`/`svds`, and `splu`/`spsolve` |
| `numax.optimize` | `minimize` (`bfgs`, `l-bfgs`, `cg`, `powell`, `slsqp`, `cobyla`), `linprog`, `milp`, `linear_sum_assignment`, global optimizers, `root`, `nnls`/`lsq_linear`, `least_squares`, and exact-AD `Array` overloads |
| `numax.integrate` | Sampled quadrature, adaptive `quad`/`dblquad`/`tplquad`, `solve_ivp` (`RK45`, `Radau`, `BDF`), `solve_bvp`, and Tier-1 `gauss_legendre`/`rk4`/`dopri5` |
| `numax.interpolate` | `interp`, `CubicSpline`, `PchipInterpolator`, `Akima1DInterpolator`, `BSpline`, `Chebyshev`, `RegularGridInterpolator`, `RBFInterpolator`, Delaunay `griddata` |
| `numax.fft` | Arbitrary-length 1-D/2-D/N-D FFTs, `rfft`/`irfft`, `dct`/`dst` (Types I-IV), `ComplexTensor` native, and differentiable `Array` FFT |
| `numax.signal` | Convolution (`convolve`, `fftconvolve`), windows, FIR/IIR design (`firwin`, `butter`, `cheby1`/`cheby2`, `ellip`, `bessel`), `lfilter`/`filtfilt`/`sosfilt`, spectral estimators (`welch`, `stft`), and `find_peaks` |
| `numax.stats` | Reductions, NaN-safe stats, 13-method quantiles, histograms, correlation/regression, univariate and multivariate distributions, KDE/ECDF, hypothesis tests, resampling, and Philox `Generator` |
| `numax.special` | Tier-1 gamma/beta, error/Faddeeva, Bessel/Airy/Struve, exponential/elliptic/hypergeometric/zeta, orthogonal polynomials, information theory, activations, and `logsumexp` |
| `numax.spatial` | Pairwise distances (`cdist`/`pdist`), Minkowski `KDTree`, `ConvexHull`, `Delaunay`, `Voronoi`, 3-D `Rotation`, and `Slerp` |
| `numax.cluster` | `kmeans`/`kmeans2`, `vq`/`whiten`, and hierarchical `linkage`/`inconsistent`/`fcluster` |
| `numax.ndimage` | Rank 1-8 filters, CPU/GPU B-spline `zoom`/`rotate`/`affine_transform`, labeling, binary/greyscale morphology, and `distance_transform_edt` (qualified import only) |
| `numax.io` | Byte-compatible `.npy` and `.npz` interchange with NumPy, delimited text (`loadtxt`/`savetxt`), and `NMX1` |
| `numax.mp` | Host-only arbitrary-precision integer arithmetic (`BigInt`) |

## Execution tiers and limits

**Tier 1** (`FloatLike`-generic) runs a fixed iteration count with no per-lane
branching, so it launches inside a GPU thread unmodified. **Tier 2**
(`SIMD`-only) may loop to a tolerance or branch on data; `Tensor` routines
still dispatch MAX GPU kernels on device buffers. Tier 1 never calls Tier 2.

Every special function carries an error bound checked against 50-digit `mpmath`
references (`pixi run accuracy`). Fancy indexing, implicit dtype promotion,
reverse-mode autodiff through whole tensors, and distributed execution are
intentionally omitted. On GPUs, `matmul`-backed routines are `float32` only at
MAX 26.8.

See the user guides in `docs/` for walkthroughs, [Why νMAX](../docs/why/index.html),
[Architecture](../docs/architecture/index.html), [Parity](../docs/parity/index.html),
and [Performance](../docs/performance/index.html).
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
from .core.autodiff import (
    deriv,
    grad,
    grad_struct,
    hessian,
    hvp,
    jacobian,
    second_deriv,
    value_and_deriv,
    value_and_grad,
    value_and_grad_struct,
)
from .core.compensated import Compensated
from .core.complex import Complex
from .core.functional import map_deriv, map_kernel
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
