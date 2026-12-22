"""The names most programs need, in one import.

```mojo
from numax.prelude import *
```

brings the conformers, `Tensor` and its creation and manipulation surface
-- including the rank-generic half, `transpose`/`swapaxes`/`moveaxis`,
`expand_dims`/`roll`/`tile`/`repeat`, `broadcast_shapes` and
`take_along_axis` -- the elementwise math, the comparisons, the constants,
the seam to the `Array` layer, and the entry points of `numax.special`,
`numax.linalg` (factorizations, spectra, matrix functions, the structured
constructors), `numax.optimize`, `numax.integrate`, `numax.interpolate`,
`numax.fft`, `numax.signal`, `numax.stats` and `numax.io` that a program
reaches for first.

This module declares no tier of its own -- it re-exports, and each name
carries the tier of the module that defines it.

**What is deliberately not here.** `numax.stats`'s `sum`, `prod`, `min`,
`max`, and `numax.core`'s `abs`, `all`, `any`, `round` and `copysign` all
share a name with a Mojo builtin. A module-level definition *replaces* that
builtin for the rest of the importing file rather than overloading it, so a
star-import carrying them would silently break `min(1, 2)` in the caller's
own code. They are one qualified import away -- `from numax import abs`,
`from numax.stats import sum` -- and that import is then the caller's
explicit choice.

The nine `scipy.stats` distribution namespaces are not here either:
`gamma` and `beta` would collide with the special functions of those names.
Reach for them as `numax.stats.norm`, `numax.stats.chi2`, and so on.
`numax.core.tensor.slice` stays out on the same principle, since `slice` is
what a reader expects to mean Mojo's own slicing. And `hilbert` is here as
the `scipy.linalg` matrix only; the `scipy.signal` transform of the same
name is `numax.signal.hilbert`, because one name means one thing on the
flat surface.

Import the subpackage instead when you want everything: `from numax import
...` is the full flat surface, and `from numax.linalg import ...` is one
subsystem.
"""

# Not exported here, and where each one is (so `grep` finds the answer):
#   sum       from numax.stats import sum        (shadows the builtin)
#   prod      from numax.stats import prod       (shadows the builtin)
#   min       from numax.stats import min        (shadows the builtin)
#   max       from numax.stats import max        (shadows the builtin)
#   abs       from numax import abs              (shadows the builtin)
#   all       from numax import all              (shadows the builtin)
#   any       from numax import any              (shadows the builtin)
#   round     from numax import round            (shadows the builtin)
#   copysign  from numax import copysign         (shadows the builtin)
#   norm, expon, gamma, chi2, beta, t, f, poisson, binom
#             from numax.stats import norm, ...  (distribution namespaces)
#   slice     from numax.core.tensor import slice  (Mojo's own slicing)
#   hilbert   from numax.signal import hilbert   (the transform; the
#             prelude's `hilbert` is the scipy.linalg matrix)

# The trait and its conformers.
from .core.numeric import FloatLike
from .core.tensorlike import (
    TensorLike,
    TensorView,
    TensorViewOver,
    dim,
    is_row_major,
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
from .core.dual import Dual
from .core.gradient import Gradient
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
from .core.decimal import Decimal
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
from .core.interval import Interval
from .core.constants import e, e_at, pi, pi_at

# The tensor, its creation and manipulation surface, and the seam to
# `Array[T, n]`.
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
    reshape_dyn,
    roll,
    rot90,
    split,
    split_dyn,
    stack_dyn,
    squeeze,
    stack,
    swapaxes,
    tile,
    to_array,
    to_tensor,
    transpose,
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

# Arithmetic and elementwise math.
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
from .core.elementwise import (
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

# Comparisons, masks, sorting.
from .core.logic import (
    allclose,
    array_equal,
    equal,
    greater,
    greater_equal,
    isclose,
    isfinite,
    isinf,
    isnan,
    less,
    less_equal,
    logical_and,
    logical_not,
    logical_or,
    logical_xor,
    not_equal,
)
from .core.sorting import (
    UniqueCountsResult,
    UniqueInverseResult,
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

# The special functions reached for first.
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
from .special.erf import erf, erfc, erfcinv, erfinv
from .special.gamma import digamma, gamma, lgamma
from .special.expint import exp1, expi, expn, fresnel, sici
from .special.hyper import hyp1f1, hyp2f1
from .special.zeta import polygamma, zeta
from .special.airy import airy
from .special.bessel import iv, jv, kv, yv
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
from .special.beta import beta, betaln

# Dense linear algebra over `Tensor`. The `Array` tier is
# `numax.linalg`'s `Array` tier and shares these names, so it stays out of the
# prelude for the same reason the builtin-shadowing reductions do.
from .linalg import (
    Polar,
    DynamicEigenvalues,
    DynamicEigh,
    DynamicSchur,
    DynamicSVD,
    LU,
    DynamicLU,
    QR,
    DynamicQR,
    RQ,
    asum,
    axpy,
    batched_matmul,
    block_diag,
    cholesky,
    cholesky_solve,
    circulant,
    companion,
    cond,
    cosm,
    cross,
    det,
    eigh,
    eigvals,
    eigvalsh,
    expm,
    fractional_matrix_power,
    funm,
    hankel,
    hessenberg,
    hilbert,
    null_space,
    orth,
    polar,
    rq,
    schur,
    dot,
    NORM_FRO,
    NORM_INF,
    inner,
    inverse,
    kron,
    logm,
    lu,
    lu_factor,
    matmul,
    matrix_power,
    matrix_rank,
    matvec,
    norm,
    nrm2,
    outer,
    lstsq,
    pinv,
    qr_factor,
    sinm,
    slogdet,
    solve,
    solve_banded,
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
    sqrtm,
    svd,
    svdvals,
    sytrd,
    tanm,
    tensordot,
    tensorinv,
    tensorsolve,
    toeplitz,
    trace,
)

# Statistics and sampling. The builtin-shadowing reductions are excluded --
# see this module's docstring.
from .stats.quantiles import (
    iqr,
    nanmedian,
    nanpercentile,
    nanquantile,
    percentile,
    quantile,
)
from .stats.histograms import (
    bincount,
    digitize,
    histogram,
    histogram2d,
    histogramdd,
)
from .stats.correlation import (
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
    chisquare,
    f_oneway,
    ks_1samp,
    ks_2samp,
    mannwhitneyu,
    ttest_1samp,
    ttest_ind,
    ttest_rel,
    wilcoxon,
)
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
    mean,
    median,
    mode,
    stddev,
    variance,
)
from .stats.random import (
    Generator,
    exponential,
    normal,
    randbool,
    randint,
    seed,
    uniform,
)

# Algorithms.
from .optimize.least_squares import curve_fit, least_squares
from .optimize.linear import lsq_linear, nnls
from .optimize.minimize import minimize
from .optimize.root import root
from .integrate.integrate import dblquad, fixed_quad, quad, quad_vec, solve_ivp
from .integrate.quadrature import (
    cumulative_simpson,
    cumulative_trapezoid,
    romb,
    simpson,
    trapezoid,
)
from .integrate.ode import dopri5, rk4_system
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

# Signal processing. `hilbert` the transform is not here -- see the
# docstring.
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
    detrend,
    filtfilt,
    firwin,
    lfilter,
    medfilt,
    resample,
    resample_poly,
    upfirdn,
    savgol_filter,
    sosfilt,
    sosfilt_zi,
    sosfiltfilt,
)
from .signal.spectral import periodogram, spectrogram, stft, welch
from .signal.peaks import (
    PeakWidths,
    argrelextrema,
    argrelmax,
    argrelmin,
    find_peaks,
    peak_widths,
)
from .signal.design import (
    OUTPUT_BA,
    OUTPUT_SOS,
    OUTPUT_ZPK,
    FilterOrder,
    GroupDelay,
    ZerosPolesGain,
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

# I/O.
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
