"""`numax.core`: the numeric types and the tensor engine.

`FloatLike` and its conformers, the `Tensor` that owns its storage, the
walks that drive a kernel over one, and the NumPy-named surface over them.

```mojo
from numax.core import Dual, Tensor, linspace, sqrt, allclose
from numax.core.functional import map, reduce, reduce_axis   # the engine
```

| Module | Contents |
|---|---|
| `numeric` | The `FloatLike` trait, retroactive `__extension SIMD(FloatLike)` conformance for hardware scalars/vectors, and the branchless helpers (`max_of`, `blend`, `ge_indicator`) every conformer-generic kernel is built from |
| `dual`, `gradient`, `compensated`, `decimal`, `interval`, `complex` | The conformers: forward-mode autodiff, multi-variable gradients, error-compensated arithmetic, exact base-10 fixed point, interval enclosures, complex over any of them |
| `autodiff` | `deriv`, `grad`, `value_and_grad`, `jacobian`, `hvp`, `hessian` and `grad_struct`: derivatives of a kernel without naming a conformer, those of several inputs traced and differentiated in reverse at compile time (`_trace`, private) |
| `functional` | `map`/`reduce`/`reduce_axis`/`reduce_rows`/`broadcast_op_rows` -- one `gpu: Bool` parameter picks CPU or GPU, comptime and runtime shapes under one name, plus `map_strided`/`reduce_strided` for a transposed or sliced view and `map_blocks` for one whole small problem per lane |
| `rowwise` | `reduce_all`/`argmax_all`/`argmin_all` over a whole tensor and `sum_axis`/`prod_axis`/`max_axis`/`min_axis` along one -- reductions delegated to MAX's `algorithm.rowwise` scaffolder and `reduce_op` monoids, one body for both targets, threaded on CPU and tiered on GPU. The monoid is a `StaticString` parameter dispatched by `comptime if`; `tensor`'s `reduce`/`reduce_axis` remain for a fold outside MAX's monoid set |
| `tensorlike` | `TensorLike`, the bound every routine below takes its tensors through, with `Tensor` (owned) and `TensorView` (a borrowed `TileTensor` plus its device) as the conformers; `dim[T, i]` and `is_row_major[T]` for signatures |
| `tensor` | `Tensor`, the creation surface (`zeros`/`ones`/`full`/`eye`/`linspace`/..., each taking its `DeviceContext` last and optional), manipulation (`reshape`/`transpose`/`stack`/`split`/...), and `to_array`/`to_tensor`, the seam to the `Array[T, n]` half of the library |
| `ops`, `elementwise`, `logic`, `sorting` | Arithmetic and operators over any `TensorLike`, the elementwise math surface, comparisons returning `Static[DType.bool]`, and sort/search/mask |
| `_drive` | Private: the one launch policy behind `ops`, `elementwise` and `logic` -- flatten, pick a target from `gpu: Bool`, and either launch `max.algorithm.elementwise` or walk serially below `1 << 16` elements. Its two public names, `set_fallback` and `fallback_policy`, set and read what a residency mismatch does (`"warn"`, `"raise"`, `"silent"`) |
| `constants` | `pi` and `e` at any conformer |

The conformers and `functional` are tier 1: fixed iteration counts, no
per-lane branching, launchable inside a GPU thread. `ops`, `elementwise`,
`logic` and `sorting` are tier 2: `SIMD`-only. `ops`, `elementwise` and
`logic` are tier 2 in shape only -- like `rowwise`, one body serves both
targets through `_drive`, and every routine in them takes `gpu: Bool = False`
as its last compile-time parameter. The operators on `Tensor` cannot spell
it, so on a build with an accelerator they follow the tensor: `a + b` on a
device tensor runs `add[gpu=True]`, below `float64` (which Metal cannot
compile a kernel for). `logic`'s `all`/`any` return a `Bool`
and stay host reads, and so does the fold half of `allclose`/`array_equal`.
`numax.stats`' `sum`/`prod`/`min`/`max`/`argmax`/`argmin` take the same
`gpu: Bool` and route through `rowwise` rather than `_drive`, since a
reduction is a monoid MAX already ships rather than a body numax supplies.
`sorting` is still host-side.
"""

from .tensor import (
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
from ._drive import fallback_policy, set_fallback
from .autodiff import (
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
from .compensated import Compensated
from .complex import Complex
from .functional import map_deriv, map_kernel
from .complex_tensor import (
    ComplexTensor,
    DynamicComplex,
    StaticComplex,
    complex_from_polar,
    complex_ones,
    complex_zeros,
    complex_zeros_dyn,
    vdot,
)
from .constants import e, e_at, pi, pi_at
from .decimal import Decimal
from .dual import Dual
from .elementwise import (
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
    tanh,
    trunc,
    unwrap,
)
from .gradient import Gradient
from .interval import Interval
from .logic import (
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
from .numeric import (
    FloatLike,
    blend,
    default_erf_approx,
    ge_indicator,
    guard_nonzero,
    max_of,
    min_of,
)
from .ops import (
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
from .tensorlike import (
    TensorLike,
    TensorView,
    TensorViewOver,
    dim,
    is_row_major,
)
from .dtypes import (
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
from .rowwise import (
    argmax_all,
    argmin_all,
    max_axis,
    min_axis,
    prod_axis,
    reduce_all,
    sum_axis,
)
from .functional import (
    add_combine,
    broadcast_op_axis,
    broadcast_op_rows,
    map,
    map_blocks,
    map_strided,
    map_threaded,
    max_combine,
    reduce,
    reduce_axis,
    reduce_rows,
    reduce_strided,
)
from .sorting import (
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
