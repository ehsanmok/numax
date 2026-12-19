"""Elementwise comparison, predicates and boolean reduction over `Tensor`.

**Tier 2 in shape, both targets in fact**, on the same terms as
`numax.core.ops`, `numax.core.elementwise` and `numax.core.rowwise`. These
are `Plain`-only -- a comparison returns truth, not a number, so there is
nothing for a `Dual` derivative or a `Compensated` error term to carry --
but they are not host-only. Every comparison and every predicate runs
through `numax.core._drive`, which launches one capturing body on the target
its `gpu: Bool` parameter names: `max.algorithm.elementwise` on the device,
the same threaded walk on a large host tensor, a serial SIMD loop on a small
one.

`gpu: Optional[Bool] = None` is the last compile-time parameter of every elementwise
routine here, so `greater(a, b)` is the host spelling and
`greater[gpu=True](a, b)` the device one. Asking for a target the tensor's
memory does not live on is not an error: the call falls back to a host walk
and prints one line on `stderr` naming the spelling that would not have.

`all` and `any` stay host reads. They return a `Bool`, so the answer has to
cross back over the launch boundary whatever the mask cost, and both
short-circuit on the first element that decides the question -- data
dependent control flow, which is what tier 2 means in the strict sense.
`allclose` and `array_equal` are a device comparison followed by that host
read, so they take `gpu` and pass it down.

Truth is a `Static[DType.bool, *dims]`, not a same-dtype tensor of 0/1. That
is what makes `greater(a, b)` compose with `logical_and`, and it is the type
`numax.core.sorting.extract`/`select` take, so `select(a > b, x, y)` needs
nothing in between. A tensor of values becomes a mask with
`numax.core.ops.astype[DType.bool]`, which is where nonzero-means-true lives.

Each comparison and each `logical_*` has a second overload taking two
shapes NumPy would broadcast, returning a `Dynamic[DType.bool]` mask --
still truth, so it still composes with `logical_and` and still feeds
`select`.

Names: `where` is a Mojo keyword, so the selection stays
`numax.core.sorting.select`. `all` and `any` shadow the builtins of those
names in an importing file, which is the price `numpy`'s own spelling
charges in Python too.
"""

from std.math import (
    isfinite as _std_isfinite,
    isinf as _std_isinf,
    isnan as _std_isnan,
)

from .rowwise import RowCoord
from layout import Coord, coord_to_index_list
from layout.layout import row_major
from ._drive import elementwise
from layout.layout import TensorLayout

from .tensorlike import TensorLike, is_row_major
from .rowwise import reduce_all
from .tensor import Dynamic, Static, Tensor, _dyn_shape
from ._drive import (
    _BroadcastRank,
    _can_auto_gpu,
    _check_device,
    _flat,
    _flat_out,
    _flat_unchecked,
    _launch,
    _notice,
    _width,
    binary,
    binary_scalar_to,
    binary_to,
    broadcast_binary,
    broadcast_binary_to,
    unary_to,
)


# Comparisons are spelled as methods (`a.lt(b)`), not operators: `a < b` on
# a SIMD vector is "Strict inequality is only defined for Scalars", and
# `a == b` above width one returns one `Bool`, splatting a lane's answer
# across the vector. The methods are the ordered comparisons; see `_ne_op`.


def _eq_op[
    dtype: DType, w: Int
](a: SIMD[dtype, w], b: SIMD[dtype, w]) -> SIMD[DType.bool, w]:
    return a.eq(b)


def _ne_op[
    dtype: DType, w: Int
](a: SIMD[dtype, w], b: SIMD[dtype, w]) -> SIMD[DType.bool, w]:
    # `~a.eq(b)` rather than `a.ne(b)`: `SIMD.ne` is the *ordered*
    # comparison, so it answers false for a NaN against anything, including
    # another NaN. NumPy's `not_equal` and Mojo's own scalar `!=` are
    # unordered -- true whenever the two are not equal, NaN included -- and
    # the complement of ordered equality is exactly that.
    return ~a.eq(b)


def _lt_op[
    dtype: DType, w: Int
](a: SIMD[dtype, w], b: SIMD[dtype, w]) -> SIMD[DType.bool, w]:
    return a.lt(b)


def _le_op[
    dtype: DType, w: Int
](a: SIMD[dtype, w], b: SIMD[dtype, w]) -> SIMD[DType.bool, w]:
    return a.le(b)


def _gt_op[
    dtype: DType, w: Int
](a: SIMD[dtype, w], b: SIMD[dtype, w]) -> SIMD[DType.bool, w]:
    return a.gt(b)


def _ge_op[
    dtype: DType, w: Int
](a: SIMD[dtype, w], b: SIMD[dtype, w]) -> SIMD[DType.bool, w]:
    return a.ge(b)


def _isnan_op[
    dtype: DType, w: Int
](x: SIMD[dtype, w]) -> SIMD[DType.bool, w] where dtype.is_floating_point():
    return _std_isnan(x)


def _isinf_op[
    dtype: DType, w: Int
](x: SIMD[dtype, w]) -> SIMD[DType.bool, w] where dtype.is_floating_point():
    return _std_isinf(x)


def _isfinite_op[
    dtype: DType, w: Int
](x: SIMD[dtype, w]) -> SIMD[DType.bool, w] where dtype.is_floating_point():
    return _std_isfinite(x)


def _isposinf_op[
    dtype: DType, w: Int
](x: SIMD[dtype, w]) -> SIMD[DType.bool, w] where dtype.is_floating_point():
    return _std_isinf(x) & x.gt(0)


def _isneginf_op[
    dtype: DType, w: Int
](x: SIMD[dtype, w]) -> SIMD[DType.bool, w] where dtype.is_floating_point():
    return _std_isinf(x) & x.lt(0)


# Spelled over a `dtype` parameter rather than `DType.bool` so they type
# against a `T: TensorLike` whose `dtype` the `where` clause pins to bool:
# the checker does not rewrite `T.dtype` into `DType.bool` from the clause.
def _and_op[
    dtype: DType, w: Int
](a: SIMD[dtype, w], b: SIMD[dtype, w]) -> SIMD[dtype, w]:
    return a & b


def _or_op[
    dtype: DType, w: Int
](a: SIMD[dtype, w], b: SIMD[dtype, w]) -> SIMD[dtype, w]:
    return a | b


def _xor_op[
    dtype: DType, w: Int
](a: SIMD[dtype, w], b: SIMD[dtype, w]) -> SIMD[dtype, w]:
    return a ^ b


def _not_op[dtype: DType, w: Int](x: SIMD[dtype, w]) -> SIMD[DType.bool, w]:
    return (~x).cast[DType.bool]()


def equal[
    T: TensorLike, gpu: Optional[Bool] = None
](a: T, b: T) raises -> Tensor[DType.bool, T.LayoutType] where is_row_major[T]:
    """`a == b`, elementwise. `numpy.equal`.

    Parameters:
        T: The `TensorLike` type of both operands; it fixes the dtype and the
            row-major layout they share.
        gpu: `True` runs on the tensors' device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: Left-hand side of `==`.
        b: Right-hand side of `==`, at `a`'s shape.

    Returns:
        A new `Tensor` at `a`'s layout and `DType.bool` holding `a == b` per
        element.

    Raises:
        If allocating the result or launching the walk fails, or on a residency
        mismatch under the `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    return binary_to[
        T,
        DType.bool,
        op=_eq_op[dtype, _],
        gpu=gpu,
        name="equal",
    ](a, b)


def not_equal[
    T: TensorLike, gpu: Optional[Bool] = None
](a: T, b: T) raises -> Tensor[DType.bool, T.LayoutType] where is_row_major[T]:
    """`a != b`, elementwise. `numpy.not_equal`.

    Parameters:
        T: The `TensorLike` type of both operands; it fixes the dtype and the
            row-major layout they share.
        gpu: `True` runs on the tensors' device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: Left-hand side of `!=`.
        b: Right-hand side of `!=`, at `a`'s shape.

    Returns:
        A new `Tensor` at `a`'s layout and `DType.bool` holding `a != b` per
        element.

    Raises:
        If allocating the result or launching the walk fails, or on a residency
        mismatch under the `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    return binary_to[
        T,
        DType.bool,
        op=_ne_op[dtype, _],
        gpu=gpu,
        name="not_equal",
    ](a, b)


def less[
    T: TensorLike, gpu: Optional[Bool] = None
](a: T, b: T) raises -> Tensor[DType.bool, T.LayoutType] where is_row_major[T]:
    """`a < b`, elementwise. `numpy.less`.

    Parameters:
        T: The `TensorLike` type of both operands; it fixes the dtype and the
            row-major layout they share.
        gpu: `True` runs on the tensors' device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: Left-hand side of `<`.
        b: Right-hand side of `<`, at `a`'s shape.

    Returns:
        A new `Tensor` at `a`'s layout and `DType.bool` holding `a < b` per
        element.

    Raises:
        If allocating the result or launching the walk fails, or on a residency
        mismatch under the `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    return binary_to[T, DType.bool, op=_lt_op[dtype, _], gpu=gpu, name="less"](
        a, b
    )


def less_equal[
    T: TensorLike, gpu: Optional[Bool] = None
](a: T, b: T) raises -> Tensor[DType.bool, T.LayoutType] where is_row_major[T]:
    """`a <= b`, elementwise. `numpy.less_equal`.

    Parameters:
        T: The `TensorLike` type of both operands; it fixes the dtype and the
            row-major layout they share.
        gpu: `True` runs on the tensors' device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: Left-hand side of `<=`.
        b: Right-hand side of `<=`, at `a`'s shape.

    Returns:
        A new `Tensor` at `a`'s layout and `DType.bool` holding `a <= b` per
        element.

    Raises:
        If allocating the result or launching the walk fails, or on a residency
        mismatch under the `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    return binary_to[
        T,
        DType.bool,
        op=_le_op[dtype, _],
        gpu=gpu,
        name="less_equal",
    ](a, b)


def greater[
    T: TensorLike, gpu: Optional[Bool] = None
](a: T, b: T) raises -> Tensor[DType.bool, T.LayoutType] where is_row_major[T]:
    """`a > b`, elementwise. `numpy.greater`.

    Parameters:
        T: The `TensorLike` type of both operands; it fixes the dtype and the
            row-major layout they share.
        gpu: `True` runs on the tensors' device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: Left-hand side of `>`.
        b: Right-hand side of `>`, at `a`'s shape.

    Returns:
        A new `Tensor` at `a`'s layout and `DType.bool` holding `a > b` per
        element.

    Raises:
        If allocating the result or launching the walk fails, or on a residency
        mismatch under the `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    return binary_to[
        T,
        DType.bool,
        op=_gt_op[dtype, _],
        gpu=gpu,
        name="greater",
    ](a, b)


def greater_equal[
    T: TensorLike, gpu: Optional[Bool] = None
](a: T, b: T) raises -> Tensor[DType.bool, T.LayoutType] where is_row_major[T]:
    """`a >= b`, elementwise. `numpy.greater_equal`.

    Parameters:
        T: The `TensorLike` type of both operands; it fixes the dtype and the
            row-major layout they share.
        gpu: `True` runs on the tensors' device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: Left-hand side of `>=`.
        b: Right-hand side of `>=`, at `a`'s shape.

    Returns:
        A new `Tensor` at `a`'s layout and `DType.bool` holding `a >= b` per
        element.

    Raises:
        If allocating the result or launching the walk fails, or on a residency
        mismatch under the `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    return binary_to[
        T,
        DType.bool,
        op=_ge_op[dtype, _],
        gpu=gpu,
        name="greater_equal",
    ](a, b)


def equal[
    T: TensorLike, gpu: Optional[Bool] = None
](a: T, b: Scalar[T.dtype]) raises -> Tensor[
    DType.bool, T.LayoutType
] where is_row_major[T]:
    """`a == b` against one scalar `b`, elementwise. `numpy.equal(a, b)`.

    Parameters:
        T: The `TensorLike` type of `a`; it fixes the dtype and the row-major
            layout.
        gpu: `True` runs on the tensor's device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: Left-hand side of `==`.
        b: Scalar right-hand side, compared against every element of `a`.

    Returns:
        A new `Tensor` at `a`'s layout and `DType.bool` holding `a == b` per
        element.

    Raises:
        If allocating the result or launching the walk fails, or on a residency
        mismatch under the `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    return binary_scalar_to[
        T, DType.bool, op=_eq_op[dtype, _], gpu=gpu, name="equal"
    ](a, b)


def not_equal[
    T: TensorLike, gpu: Optional[Bool] = None
](a: T, b: Scalar[T.dtype]) raises -> Tensor[
    DType.bool, T.LayoutType
] where is_row_major[T]:
    """`a != b` against one scalar `b`, elementwise. `numpy.not_equal(a, b)`.

    Parameters:
        T: The `TensorLike` type of `a`; it fixes the dtype and the row-major
            layout.
        gpu: `True` runs on the tensor's device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: Left-hand side of `!=`.
        b: Scalar right-hand side, compared against every element of `a`.

    Returns:
        A new `Tensor` at `a`'s layout and `DType.bool` holding `a != b` per
        element.

    Raises:
        If allocating the result or launching the walk fails, or on a residency
        mismatch under the `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    return binary_scalar_to[
        T, DType.bool, op=_ne_op[dtype, _], gpu=gpu, name="not_equal"
    ](a, b)


def less[
    T: TensorLike, gpu: Optional[Bool] = None
](a: T, b: Scalar[T.dtype]) raises -> Tensor[
    DType.bool, T.LayoutType
] where is_row_major[T]:
    """`a < b` against one scalar `b`, elementwise. `numpy.less(a, b)`.

    Parameters:
        T: The `TensorLike` type of `a`; it fixes the dtype and the row-major
            layout.
        gpu: `True` runs on the tensor's device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: Left-hand side of `<`.
        b: Scalar right-hand side, compared against every element of `a`.

    Returns:
        A new `Tensor` at `a`'s layout and `DType.bool` holding `a < b` per
        element.

    Raises:
        If allocating the result or launching the walk fails, or on a residency
        mismatch under the `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    return binary_scalar_to[
        T, DType.bool, op=_lt_op[dtype, _], gpu=gpu, name="less"
    ](a, b)


def less_equal[
    T: TensorLike, gpu: Optional[Bool] = None
](a: T, b: Scalar[T.dtype]) raises -> Tensor[
    DType.bool, T.LayoutType
] where is_row_major[T]:
    """`a <= b` against one scalar `b`, elementwise. `numpy.less_equal(a, b)`.

    Parameters:
        T: The `TensorLike` type of `a`; it fixes the dtype and the row-major
            layout.
        gpu: `True` runs on the tensor's device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: Left-hand side of `<=`.
        b: Scalar right-hand side, compared against every element of `a`.

    Returns:
        A new `Tensor` at `a`'s layout and `DType.bool` holding `a <= b` per
        element.

    Raises:
        If allocating the result or launching the walk fails, or on a residency
        mismatch under the `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    return binary_scalar_to[
        T, DType.bool, op=_le_op[dtype, _], gpu=gpu, name="less_equal"
    ](a, b)


def greater[
    T: TensorLike, gpu: Optional[Bool] = None
](a: T, b: Scalar[T.dtype]) raises -> Tensor[
    DType.bool, T.LayoutType
] where is_row_major[T]:
    """`a > b` against one scalar `b`, elementwise. `numpy.greater(a, b)`.

    Parameters:
        T: The `TensorLike` type of `a`; it fixes the dtype and the row-major
            layout.
        gpu: `True` runs on the tensor's device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: Left-hand side of `>`.
        b: Scalar right-hand side, compared against every element of `a`.

    Returns:
        A new `Tensor` at `a`'s layout and `DType.bool` holding `a > b` per
        element.

    Raises:
        If allocating the result or launching the walk fails, or on a residency
        mismatch under the `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    return binary_scalar_to[
        T, DType.bool, op=_gt_op[dtype, _], gpu=gpu, name="greater"
    ](a, b)


def greater_equal[
    T: TensorLike, gpu: Optional[Bool] = None
](a: T, b: Scalar[T.dtype]) raises -> Tensor[
    DType.bool, T.LayoutType
] where is_row_major[T]:
    """`a >= b` against one scalar `b`, elementwise. `numpy.greater_equal(a, b)`.

    Parameters:
        T: The `TensorLike` type of `a`; it fixes the dtype and the row-major
            layout.
        gpu: `True` runs on the tensor's device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: Left-hand side of `>=`.
        b: Scalar right-hand side, compared against every element of `a`.

    Returns:
        A new `Tensor` at `a`'s layout and `DType.bool` holding `a >= b` per
        element.

    Raises:
        If allocating the result or launching the walk fails, or on a residency
        mismatch under the `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    return binary_scalar_to[
        T, DType.bool, op=_ge_op[dtype, _], gpu=gpu, name="greater_equal"
    ](a, b)


def isnan[
    T: TensorLike, gpu: Optional[Bool] = None
](a: T) raises -> Tensor[DType.bool, T.LayoutType] where (
    is_row_major[T] and T.dtype.is_floating_point()
):
    """Which elements are NaN. `numpy.isnan`.

    Parameters:
        T: The `TensorLike` type of `a`, a row-major layout over a
            floating-point dtype.
        gpu: `True` runs on the tensor's device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: Tensor whose elements are classified.

    Returns:
        A new `Tensor` at `a`'s layout and `DType.bool` holding `True` where an
        element is NaN.

    Raises:
        If allocating the result or launching the walk fails, or on a residency
        mismatch under the `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    return unary_to[
        T,
        DType.bool,
        op=_isnan_op[dtype, _],
        gpu=gpu,
        name="isnan",
    ](a)


def isinf[
    T: TensorLike, gpu: Optional[Bool] = None
](a: T) raises -> Tensor[DType.bool, T.LayoutType] where (
    is_row_major[T] and T.dtype.is_floating_point()
):
    """Which elements are an infinity of either sign. `numpy.isinf`.

    Parameters:
        T: The `TensorLike` type of `a`, a row-major layout over a
            floating-point dtype.
        gpu: `True` runs on the tensor's device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: Tensor whose elements are classified.

    Returns:
        A new `Tensor` at `a`'s layout and `DType.bool` holding `True` where an
        element is `+inf` or `-inf`.

    Raises:
        If allocating the result or launching the walk fails, or on a residency
        mismatch under the `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    return unary_to[
        T,
        DType.bool,
        op=_isinf_op[dtype, _],
        gpu=gpu,
        name="isinf",
    ](a)


def isfinite[
    T: TensorLike, gpu: Optional[Bool] = None
](a: T) raises -> Tensor[DType.bool, T.LayoutType] where (
    is_row_major[T] and T.dtype.is_floating_point()
):
    """Which elements are neither NaN nor infinite. `numpy.isfinite`.

    Parameters:
        T: The `TensorLike` type of `a`, a row-major layout over a
            floating-point dtype.
        gpu: `True` runs on the tensor's device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: Tensor whose elements are classified.

    Returns:
        A new `Tensor` at `a`'s layout and `DType.bool` holding `True` where an
        element is neither NaN nor infinite.

    Raises:
        If allocating the result or launching the walk fails, or on a residency
        mismatch under the `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    return unary_to[
        T,
        DType.bool,
        op=_isfinite_op[dtype, _],
        gpu=gpu,
        name="isfinite",
    ](a)


def isposinf[
    T: TensorLike, gpu: Optional[Bool] = None
](a: T) raises -> Tensor[DType.bool, T.LayoutType] where (
    is_row_major[T] and T.dtype.is_floating_point()
):
    """Which elements are `+inf`. `numpy.isposinf`.

    Parameters:
        T: The `TensorLike` type of `a`, a row-major layout over a
            floating-point dtype.
        gpu: `True` runs on the tensor's device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: Tensor whose elements are classified.

    Returns:
        A new `Tensor` at `a`'s layout and `DType.bool` holding `True` where an
        element is `+inf`.

    Raises:
        If allocating the result or launching the walk fails, or on a residency
        mismatch under the `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    return unary_to[
        T,
        DType.bool,
        op=_isposinf_op[dtype, _],
        gpu=gpu,
        name="isposinf",
    ](a)


def isneginf[
    T: TensorLike, gpu: Optional[Bool] = None
](a: T) raises -> Tensor[DType.bool, T.LayoutType] where (
    is_row_major[T] and T.dtype.is_floating_point()
):
    """Which elements are `-inf`. `numpy.isneginf`.

    Parameters:
        T: The `TensorLike` type of `a`, a row-major layout over a
            floating-point dtype.
        gpu: `True` runs on the tensor's device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: Tensor whose elements are classified.

    Returns:
        A new `Tensor` at `a`'s layout and `DType.bool` holding `True` where an
        element is `-inf`.

    Raises:
        If allocating the result or launching the walk fails, or on a residency
        mismatch under the `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    return unary_to[
        T,
        DType.bool,
        op=_isneginf_op[dtype, _],
        gpu=gpu,
        name="isneginf",
    ](a)


def logical_and[
    T: TensorLike, gpu: Optional[Bool] = None
](a: T, b: T) raises -> Tensor[T.dtype, T.LayoutType] where (
    T.dtype == DType.bool and is_row_major[T]
):
    """`a and b`, elementwise. `numpy.logical_and`.

    Parameters:
        T: The `TensorLike` type of the operands, row-major over `DType.bool`.
        gpu: `True` runs on the tensors' device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: First boolean mask.
        b: Second boolean mask, at `a`'s shape.

    Returns:
        A new `Tensor` at `a`'s layout and `DType.bool` holding `a and b` per
        element.

    Raises:
        If allocating the result or launching the walk fails, or on a residency
        mismatch under the `"raise"` fallback policy.
    """
    comptime LayoutType = T.LayoutType
    return binary[T, op=_and_op[T.dtype, _], gpu=gpu, name="logical_and"](a, b)


def logical_or[
    T: TensorLike, gpu: Optional[Bool] = None
](a: T, b: T) raises -> Tensor[T.dtype, T.LayoutType] where (
    T.dtype == DType.bool and is_row_major[T]
):
    """`a or b`, elementwise. `numpy.logical_or`.

    Parameters:
        T: The `TensorLike` type of the operands, row-major over `DType.bool`.
        gpu: `True` runs on the tensors' device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: First boolean mask.
        b: Second boolean mask, at `a`'s shape.

    Returns:
        A new `Tensor` at `a`'s layout and `DType.bool` holding `a or b` per
        element.

    Raises:
        If allocating the result or launching the walk fails, or on a residency
        mismatch under the `"raise"` fallback policy.
    """
    comptime LayoutType = T.LayoutType
    return binary[T, op=_or_op[T.dtype, _], gpu=gpu, name="logical_or"](a, b)


def logical_xor[
    T: TensorLike, gpu: Optional[Bool] = None
](a: T, b: T) raises -> Tensor[T.dtype, T.LayoutType] where (
    T.dtype == DType.bool and is_row_major[T]
):
    """`a xor b`, elementwise. `numpy.logical_xor`.

    Parameters:
        T: The `TensorLike` type of the operands, row-major over `DType.bool`.
        gpu: `True` runs on the tensors' device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: First boolean mask.
        b: Second boolean mask, at `a`'s shape.

    Returns:
        A new `Tensor` at `a`'s layout and `DType.bool` holding `a xor b` per
        element.

    Raises:
        If allocating the result or launching the walk fails, or on a residency
        mismatch under the `"raise"` fallback policy.
    """
    comptime LayoutType = T.LayoutType
    return binary[T, op=_xor_op[T.dtype, _], gpu=gpu, name="logical_xor"](a, b)


def logical_not[
    T: TensorLike, gpu: Optional[Bool] = None
](a: T) raises -> Tensor[DType.bool, T.LayoutType] where (
    T.dtype == DType.bool and is_row_major[T]
):
    """`not a`, elementwise. `numpy.logical_not`.

    Parameters:
        T: The `TensorLike` type of `a`, row-major over `DType.bool`.
        gpu: `True` runs on the tensor's device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: Boolean mask to negate.

    Returns:
        A new `Tensor` at `a`'s layout and `DType.bool` holding `not a` per
        element.

    Raises:
        If allocating the result or launching the walk fails, or on a residency
        mismatch under the `"raise"` fallback policy.
    """
    comptime LayoutType = T.LayoutType
    return unary_to[
        T, DType.bool, op=_not_op[T.dtype, _], gpu=gpu, name="logical_not"
    ](a)


def _count_nonzero_device[T: TensorLike](a: T) raises -> Int:
    """How many elements of a GPU-context `a` are nonzero, where it lives.

    One launch writes `1` or `0` per element as `int32` and MAX's
    `ReduceSum` folds them, so a single scalar crosses back rather than the
    tensor; the device path of `all`, `any`, `count_nonzero`,
    `any_nonzero` and `all_nonzero`. It gives up the host loop's early
    exit, which a reduction has no use for. A NaN counts as nonzero, as in
    NumPy.
    """
    var ctx = a.context()
    var n = a.size()
    if n == 0:
        return 0
    var flags = Dynamic[DType.int32, 1]._uninitialized(
        ctx, row_major(_dyn_shape[1](n))
    )
    var src = _flat_unchecked(a)
    var dst = _flat_out(flags)

    @always_inline
    def flag[width: Int, alignment: Int = 1](coord: Coord) {var src, var dst}:
        var x = src[coord][0]
        comptime if T.dtype == DType.bool:
            dst.store[1](coord, Int32(1) if x else Int32(0))
        else:
            dst.store[1](coord, Int32(0) if x == 0 else Int32(1))

    elementwise[simd_width=1, target="gpu"](flag, Coord(n), ctx)
    var total = Static[DType.int32, 1](ctx)

    @always_inline
    def identity[
        w: Int
    ](tile: SIMD[DType.int32, w], idx: RowCoord[1]) {} -> SIMD[DType.int32, w]:
        return tile

    reduce_all[monoid="sum", gpu=True](
        _flat_unchecked(flags), total.tile(), identity, n, Optional(ctx)
    )
    return Int(total.to_host()[0])


def _all_impl[
    T: TensorLike, gpu: Bool
](a: T) raises -> Bool where T.dtype == DType.bool:
    if _check_device[T, gpu](a):
        comptime if gpu:
            return _count_nonzero_device(a) == a.size()
    else:
        _notice[gpu]("all")
    var values = a.to_host()
    for i in range(a.size()):
        if not values[i]:
            return False
    return True


def all[
    T: TensorLike, gpu: Optional[Bool] = None
](a: T) raises -> Bool where T.dtype == DType.bool:
    """Whether every element is true. `numpy.all`.

    Parameters:
        T: The `TensorLike` type of `a`, a `DType.bool` mask at any layout.
        gpu: `None` (default) follows `a`'s residency; `True` forces GPU,
            `False` forces host.

    Args:
        a: Boolean mask to test.

    Returns:
        `True` when every element of `a` is true, including when `a` is empty.

    Raises:
        If reading `a` back or the device count fails, or on a residency
        mismatch under the `"raise"` fallback policy.
    """
    comptime if gpu:
        return _all_impl[T, gpu.value()](a)
    else:
        comptime if _can_auto_gpu[T.dtype]():
            if not a.on_host():
                return _all_impl[T, True](a)
        return _all_impl[T, False](a)


def _any_impl[
    T: TensorLike, gpu: Bool
](a: T) raises -> Bool where T.dtype == DType.bool:
    if _check_device[T, gpu](a):
        comptime if gpu:
            return _count_nonzero_device(a) > 0
    else:
        _notice[gpu]("any")
    var values = a.to_host()
    for i in range(a.size()):
        if values[i]:
            return True
    return False


def any[
    T: TensorLike, gpu: Optional[Bool] = None
](a: T) raises -> Bool where T.dtype == DType.bool:
    """Whether any element is true. `numpy.any`.

    Parameters:
        T: The `TensorLike` type of `a`, a `DType.bool` mask at any layout.
        gpu: `None` (default) follows `a`'s residency; `True` forces GPU,
            `False` forces host.

    Args:
        a: Boolean mask to test.

    Returns:
        `True` when at least one element of `a` is true; `False` for an empty
        `a`.

    Raises:
        If reading `a` back or the device count fails, or on a residency
        mismatch under the `"raise"` fallback policy.
    """
    comptime if gpu:
        return _any_impl[T, gpu.value()](a)
    else:
        comptime if _can_auto_gpu[T.dtype]():
            if not a.on_host():
                return _any_impl[T, True](a)
        return _any_impl[T, False](a)


def _isclose_impl[
    T: TensorLike, gpu: Bool
](
    a: T,
    b: T,
    rtol: Scalar[T.dtype],
    atol: Scalar[T.dtype],
) raises -> Tensor[
    DType.bool, T.LayoutType
] where (is_row_major[T] and T.dtype.is_floating_point()):
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    if not _check_device[gpu=gpu](a) or not _check_device[gpu=gpu](b):
        _notice[gpu]("isclose")
        var n = a.size()
        var a_values = a.to_host()
        var b_values = b.to_host()
        var walked = List[Scalar[DType.bool]](length=n, fill=False)
        for i in range(n):
            var diff = abs(a_values[i] - b_values[i])
            walked[i] = diff <= atol + rtol * abs(b_values[i])
        return Tensor[DType.bool, LayoutType](
            a.tile().layout, walked^, a.context()
        )

    var ctx = a.context()
    var out = Tensor[DType.bool, LayoutType]._uninitialized(
        ctx, a.tile().layout
    )
    var xs = _flat(a)
    var zs = _flat(b)
    var ys = _flat_out(out)

    @always_inline
    def body[
        width: Int, alignment: Int = 1
    ](coord: Coord) {var xs, var zs, var ys, var rtol, var atol}:
        var av = xs.load[width](coord)
        var bv = zs.load[width](coord)
        ys.store[width](
            coord,
            abs(av - bv).le(
                SIMD[dtype, width](atol) + SIMD[dtype, width](rtol) * abs(bv)
            ),
        )

    _launch[gpu=gpu, lanes=_width[dtype, gpu]()](body, a.size(), ctx)
    return out^


def isclose[
    T: TensorLike, gpu: Optional[Bool] = None
](
    a: T,
    b: T,
    rtol: Scalar[T.dtype] = 1e-5,
    atol: Scalar[T.dtype] = 1e-8,
) raises -> Tensor[DType.bool, T.LayoutType] where (
    is_row_major[T] and T.dtype.is_floating_point()
):
    """Which elements are within `atol + rtol * abs(b)`. `numpy.isclose`.

    Parameters:
        T: The `TensorLike` type of both operands, a row-major layout over a
            floating-point dtype.
        gpu: `None` (default) follows operands' residency; `True` forces GPU,
            `False` forces host.

    Args:
        a: Tensor of values under test.
        b: Reference tensor at `a`'s shape; the relative tolerance scales with
            `abs(b)`.
        rtol: Relative tolerance; defaults to `1e-5`.
        atol: Absolute tolerance; defaults to `1e-8`.

    Returns:
        A new `Tensor` at `a`'s layout and `DType.bool` holding `True` where
        `abs(a - b) <= atol + rtol * abs(b)`.

    Raises:
        If allocating the result or launching the walk fails, or on a residency
        mismatch under the `"raise"` fallback policy.
    """
    comptime if gpu:
        return _isclose_impl[T, gpu.value()](a, b, rtol, atol)
    else:
        comptime if _can_auto_gpu[T.dtype]():
            if not a.on_host() and not b.on_host():
                return _isclose_impl[T, True](a, b, rtol, atol)
        return _isclose_impl[T, False](a, b, rtol, atol)


def allclose[
    T: TensorLike, gpu: Optional[Bool] = None
](
    a: T,
    b: T,
    rtol: Scalar[T.dtype] = 1e-5,
    atol: Scalar[T.dtype] = 1e-8,
) raises -> Bool where (T.dtype.is_floating_point() and is_row_major[T]):
    """Whether every element is within tolerance. `numpy.allclose`.

    Both halves run where `gpu` says: the comparison, and the fold back to
    one `Bool` through `all`, so only that `Bool` crosses back.

    Parameters:
        T: The `TensorLike` type of both operands, a row-major layout over a
            floating-point dtype.
        gpu: `True` runs on the tensors' device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: Tensor of values under test.
        b: Reference tensor at `a`'s shape; the relative tolerance scales with
            `abs(b)`.
        rtol: Relative tolerance; defaults to `1e-5`.
        atol: Absolute tolerance; defaults to `1e-8`.

    Returns:
        `True` when every element pair satisfies `isclose`; a NaN anywhere gives
        `False`.

    Raises:
        If allocating the result or launching the walk fails, or on a residency
        mismatch under the `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    var close = isclose[T, gpu=gpu](a, b, rtol, atol)
    return all[gpu=gpu](close)


def array_equal[
    T: TensorLike, gpu: Optional[Bool] = None
](a: T, b: T) raises -> Bool where is_row_major[T]:
    """Whether every element is exactly equal. `numpy.array_equal`.

    Exact, so NaN compares unequal to itself and two tensors of NaN are not
    equal -- matching NumPy. The comparison and the fold through `all` both
    run where `gpu` says.

    Parameters:
        T: The `TensorLike` type of both operands; it fixes the dtype and the
            row-major layout they share.
        gpu: `True` runs on the tensors' device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: First tensor compared.
        b: Second tensor compared, at `a`'s shape.

    Returns:
        `True` when every element of `a` equals the matching element of `b`; a
        NaN anywhere gives `False`.

    Raises:
        If allocating the result or launching the walk fails, or on a residency
        mismatch under the `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    var same = equal[T, gpu=gpu](a, b)
    return all[gpu=gpu](same)


# The broadcasting forms, matching `numax.core.ops` and
# `numax.core.elementwise`: the same comparison at two shapes NumPy would
# broadcast, returning a `Dynamic` mask because the broadcast extents are
# run-time values.


def equal[
    A: TensorLike,
    B: TensorLike,
    gpu: Optional[Bool] = None,
](a: A, b: B) raises -> Dynamic[
    DType.bool, _BroadcastRank[A.LayoutType, B.LayoutType]
] where (A.dtype == B.dtype and is_row_major[A] and is_row_major[B]):
    """`a == b` at two broadcastable shapes. `numpy.equal`.

    Parameters:
        A: The `TensorLike` type of `a`, row-major.
        B: The `TensorLike` type of `b`, row-major, with `A`'s dtype.
        gpu: `True` runs on the tensors' device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: Left-hand side of `==`; read through stride 0 on any axis it
            stretches.
        b: Right-hand side of `==`, at a shape that broadcasts against `a`'s.

    Returns:
        A new run-time-shaped `Dynamic` tensor of `DType.bool` at the broadcast
        shape of `a` and `b`, holding `a == b`.

    Raises:
        If the two shapes do not broadcast, if allocating the result or
        launching the walk fails, or on a residency mismatch under the `"raise"`
        fallback policy.
    """
    comptime dtype = A.dtype
    comptime ALayout = A.LayoutType
    comptime BLayout = B.LayoutType
    return broadcast_binary_to[
        A,
        B,
        DType.bool,
        op=_eq_op[dtype, _],
        gpu=gpu,
        name="equal",
    ](a, b)


def not_equal[
    A: TensorLike,
    B: TensorLike,
    gpu: Optional[Bool] = None,
](a: A, b: B) raises -> Dynamic[
    DType.bool, _BroadcastRank[A.LayoutType, B.LayoutType]
] where (A.dtype == B.dtype and is_row_major[A] and is_row_major[B]):
    """`a != b` at two broadcastable shapes. `numpy.not_equal`.

    Parameters:
        A: The `TensorLike` type of `a`, row-major.
        B: The `TensorLike` type of `b`, row-major, with `A`'s dtype.
        gpu: `True` runs on the tensors' device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: Left-hand side of `!=`; read through stride 0 on any axis it
            stretches.
        b: Right-hand side of `!=`, at a shape that broadcasts against `a`'s.

    Returns:
        A new run-time-shaped `Dynamic` tensor of `DType.bool` at the broadcast
        shape of `a` and `b`, holding `a != b`.

    Raises:
        If the two shapes do not broadcast, if allocating the result or
        launching the walk fails, or on a residency mismatch under the `"raise"`
        fallback policy.
    """
    comptime dtype = A.dtype
    comptime ALayout = A.LayoutType
    comptime BLayout = B.LayoutType
    return broadcast_binary_to[
        A,
        B,
        DType.bool,
        op=_ne_op[dtype, _],
        gpu=gpu,
        name="not_equal",
    ](a, b)


def less[
    A: TensorLike,
    B: TensorLike,
    gpu: Optional[Bool] = None,
](a: A, b: B) raises -> Dynamic[
    DType.bool, _BroadcastRank[A.LayoutType, B.LayoutType]
] where (A.dtype == B.dtype and is_row_major[A] and is_row_major[B]):
    """`a < b` at two broadcastable shapes. `numpy.less`.

    Parameters:
        A: The `TensorLike` type of `a`, row-major.
        B: The `TensorLike` type of `b`, row-major, with `A`'s dtype.
        gpu: `True` runs on the tensors' device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: Left-hand side of `<`; read through stride 0 on any axis it
            stretches.
        b: Right-hand side of `<`, at a shape that broadcasts against `a`'s.

    Returns:
        A new run-time-shaped `Dynamic` tensor of `DType.bool` at the broadcast
        shape of `a` and `b`, holding `a < b`.

    Raises:
        If the two shapes do not broadcast, if allocating the result or
        launching the walk fails, or on a residency mismatch under the `"raise"`
        fallback policy.
    """
    comptime dtype = A.dtype
    comptime ALayout = A.LayoutType
    comptime BLayout = B.LayoutType
    return broadcast_binary_to[
        A,
        B,
        DType.bool,
        op=_lt_op[dtype, _],
        gpu=gpu,
        name="less",
    ](a, b)


def less_equal[
    A: TensorLike,
    B: TensorLike,
    gpu: Optional[Bool] = None,
](a: A, b: B) raises -> Dynamic[
    DType.bool, _BroadcastRank[A.LayoutType, B.LayoutType]
] where (A.dtype == B.dtype and is_row_major[A] and is_row_major[B]):
    """`a <= b` at two broadcastable shapes. `numpy.less_equal`.

    Parameters:
        A: The `TensorLike` type of `a`, row-major.
        B: The `TensorLike` type of `b`, row-major, with `A`'s dtype.
        gpu: `True` runs on the tensors' device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: Left-hand side of `<=`; read through stride 0 on any axis it
            stretches.
        b: Right-hand side of `<=`, at a shape that broadcasts against `a`'s.

    Returns:
        A new run-time-shaped `Dynamic` tensor of `DType.bool` at the broadcast
        shape of `a` and `b`, holding `a <= b`.

    Raises:
        If the two shapes do not broadcast, if allocating the result or
        launching the walk fails, or on a residency mismatch under the `"raise"`
        fallback policy.
    """
    comptime dtype = A.dtype
    comptime ALayout = A.LayoutType
    comptime BLayout = B.LayoutType
    return broadcast_binary_to[
        A,
        B,
        DType.bool,
        op=_le_op[dtype, _],
        gpu=gpu,
        name="less_equal",
    ](a, b)


def greater[
    A: TensorLike,
    B: TensorLike,
    gpu: Optional[Bool] = None,
](a: A, b: B) raises -> Dynamic[
    DType.bool, _BroadcastRank[A.LayoutType, B.LayoutType]
] where (A.dtype == B.dtype and is_row_major[A] and is_row_major[B]):
    """`a > b` at two broadcastable shapes. `numpy.greater`.

    Parameters:
        A: The `TensorLike` type of `a`, row-major.
        B: The `TensorLike` type of `b`, row-major, with `A`'s dtype.
        gpu: `True` runs on the tensors' device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: Left-hand side of `>`; read through stride 0 on any axis it
            stretches.
        b: Right-hand side of `>`, at a shape that broadcasts against `a`'s.

    Returns:
        A new run-time-shaped `Dynamic` tensor of `DType.bool` at the broadcast
        shape of `a` and `b`, holding `a > b`.

    Raises:
        If the two shapes do not broadcast, if allocating the result or
        launching the walk fails, or on a residency mismatch under the `"raise"`
        fallback policy.
    """
    comptime dtype = A.dtype
    comptime ALayout = A.LayoutType
    comptime BLayout = B.LayoutType
    return broadcast_binary_to[
        A,
        B,
        DType.bool,
        op=_gt_op[dtype, _],
        gpu=gpu,
        name="greater",
    ](a, b)


def greater_equal[
    A: TensorLike,
    B: TensorLike,
    gpu: Optional[Bool] = None,
](a: A, b: B) raises -> Dynamic[
    DType.bool, _BroadcastRank[A.LayoutType, B.LayoutType]
] where (A.dtype == B.dtype and is_row_major[A] and is_row_major[B]):
    """`a >= b` at two broadcastable shapes. `numpy.greater_equal`.

    Parameters:
        A: The `TensorLike` type of `a`, row-major.
        B: The `TensorLike` type of `b`, row-major, with `A`'s dtype.
        gpu: `True` runs on the tensors' device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: Left-hand side of `>=`; read through stride 0 on any axis it
            stretches.
        b: Right-hand side of `>=`, at a shape that broadcasts against `a`'s.

    Returns:
        A new run-time-shaped `Dynamic` tensor of `DType.bool` at the broadcast
        shape of `a` and `b`, holding `a >= b`.

    Raises:
        If the two shapes do not broadcast, if allocating the result or
        launching the walk fails, or on a residency mismatch under the `"raise"`
        fallback policy.
    """
    comptime dtype = A.dtype
    comptime ALayout = A.LayoutType
    comptime BLayout = B.LayoutType
    return broadcast_binary_to[
        A,
        B,
        DType.bool,
        op=_ge_op[dtype, _],
        gpu=gpu,
        name="greater_equal",
    ](a, b)


def logical_and[
    A: TensorLike, B: TensorLike, gpu: Optional[Bool] = None
](a: A, b: B) raises -> Dynamic[
    A.dtype, _BroadcastRank[A.LayoutType, B.LayoutType]
] where (
    A.dtype == DType.bool
    and B.dtype == DType.bool
    and is_row_major[A]
    and is_row_major[B]
):
    """`a and b` at two broadcastable shapes. `numpy.logical_and`.

    Parameters:
        A: The `TensorLike` type of `a`, row-major over `DType.bool`.
        B: The `TensorLike` type of `b`, row-major over `DType.bool`.
        gpu: `True` runs on the tensors' device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: First boolean mask; read through stride 0 on any axis it stretches.
        b: Second boolean mask, at a shape that broadcasts against `a`'s.

    Returns:
        A new run-time-shaped `Dynamic` tensor of `DType.bool` at the broadcast
        shape of `a` and `b`, holding `a and b`.

    Raises:
        If the two shapes do not broadcast, if allocating the result or
        launching the walk fails, or on a residency mismatch under the `"raise"`
        fallback policy.
    """
    return broadcast_binary[
        A, B, op=_and_op[A.dtype, _], gpu=gpu, name="logical_and"
    ](a, b)


def logical_or[
    A: TensorLike, B: TensorLike, gpu: Optional[Bool] = None
](a: A, b: B) raises -> Dynamic[
    A.dtype, _BroadcastRank[A.LayoutType, B.LayoutType]
] where (
    A.dtype == DType.bool
    and B.dtype == DType.bool
    and is_row_major[A]
    and is_row_major[B]
):
    """`a or b` at two broadcastable shapes. `numpy.logical_or`.

    Parameters:
        A: The `TensorLike` type of `a`, row-major over `DType.bool`.
        B: The `TensorLike` type of `b`, row-major over `DType.bool`.
        gpu: `True` runs on the tensors' device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: First boolean mask; read through stride 0 on any axis it stretches.
        b: Second boolean mask, at a shape that broadcasts against `a`'s.

    Returns:
        A new run-time-shaped `Dynamic` tensor of `DType.bool` at the broadcast
        shape of `a` and `b`, holding `a or b`.

    Raises:
        If the two shapes do not broadcast, if allocating the result or
        launching the walk fails, or on a residency mismatch under the `"raise"`
        fallback policy.
    """
    return broadcast_binary[
        A, B, op=_or_op[A.dtype, _], gpu=gpu, name="logical_or"
    ](a, b)


def logical_xor[
    A: TensorLike, B: TensorLike, gpu: Optional[Bool] = None
](a: A, b: B) raises -> Dynamic[
    A.dtype, _BroadcastRank[A.LayoutType, B.LayoutType]
] where (
    A.dtype == DType.bool
    and B.dtype == DType.bool
    and is_row_major[A]
    and is_row_major[B]
):
    """`a xor b` at two broadcastable shapes. `numpy.logical_xor`.

    Parameters:
        A: The `TensorLike` type of `a`, row-major over `DType.bool`.
        B: The `TensorLike` type of `b`, row-major over `DType.bool`.
        gpu: `True` runs on the tensors' device, `False` on the host; a
            residency mismatch falls back to the host with a `stderr` notice.

    Args:
        a: First boolean mask; read through stride 0 on any axis it stretches.
        b: Second boolean mask, at a shape that broadcasts against `a`'s.

    Returns:
        A new run-time-shaped `Dynamic` tensor of `DType.bool` at the broadcast
        shape of `a` and `b`, holding `a xor b`.

    Raises:
        If the two shapes do not broadcast, if allocating the result or
        launching the walk fails, or on a residency mismatch under the `"raise"`
        fallback policy.
    """
    return broadcast_binary[
        A, B, op=_xor_op[A.dtype, _], gpu=gpu, name="logical_xor"
    ](a, b)
