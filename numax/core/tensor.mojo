"""`Tensor`, its factories, and the NumPy-named manipulation surface.

**The tensor is tier-agnostic; the manipulation walks are tier 2.** `Tensor`
is storage, host or device. `transpose`, `tril`, `triu` and constant-mode
`pad` launch on the tensor's device; the factories and the other
manipulations walk a host copy of the elements, and several raise on a
shape the compiler cannot check. `numax.core.functional` holds the
GPU-launchable walks.

`docs/parity.md` picks array creation/manipulation as a genuine
`numax` gap: MAX's `layout` package ships `TileTensor` itself (slicing,
tiling, reshaping, coalescing) but no NumPy-named *factory* functions --
`TileTensor.zeros`/`.ones`/`.full`/`.arange` all fail to resolve (verified
directly against `~/workspace/modular/max/kernels/src/layout/tile_tensor.mojo`),
and no top-level kernel root supplies them either -- `algorithm` is a
reduction library (`reduce_op` monoids over the `rowwise` scaffolder), not an
array library. This module adds
**only** those factory/manipulation names, comptime-shape, as a thin layer
over `TileTensor` -- not a competing array type. Any array-level work in
numax builds as a thin layer over `TileTensor`, because that is what every
MAX kernel already takes.

**One tensor type, CPU and GPU.** `Tensor` is the only owning tensor in
`numax` -- `Static[dtype, *dims]` and `Dynamic[dtype, rank]` are its
compile-time- and run-time-shaped spellings -- and it works on either kind of device because its storage
is a MAX `DeviceBuffer` obtained from a `DeviceContext`: pass
`DeviceContext.cpu()` and the buffer is host memory, pass
`DeviceContext()` and it is device memory. Nothing else about the type
changes between the two, and `.tile()` hands back the same
`TileTensor[dtype, LayoutType, origin_of(self)]` either way -- a tile that
borrows the tensor at the mutability of the binding, which MAX's implicit
origin cast turns into the `MutAnyOrigin` spelling `numax.core.functional.map`/
`reduce` and every MAX kernel take, on both paths (`map[gpu=False]` walks the
host view, `map[gpu=True]` launches on the device view through
`enqueue_function`). `Tensor` is also `DevicePassable`, with that erased
view as its device type, so the tensor itself can be the argument to
`enqueue_function` and the kernel receives the tile.

**One argument order for everything that creates a tensor.** Parameters
first, then values, then the device, which is optional everywhere and
means the host when absent:

| Creates | Spelling |
|---|---|
| a shape of zeros | `zeros[f32, 2, 3](ctx)`, `Static[f32, 2, 3](ctx)` |
| a shape from values | `Static[f32, 3]([1.0, 2.0, 3.0], ctx)`, `Tensor[f32, L](layout, values, ctx)` |
| a 1-D sequence | `linspace[5, f32](0, 1, ctx)`, `arange(0.0, 1.0, 0.25, ctx)` |
| a copy of host data | `asarray(values, ctx)` |

Dtype comes before the extents in the shape factories because `*dims` has
to be last; the count comes first for the 1-D generators. Leaving `ctx`
out is always the host.

**Owned or borrowed, one bound.** `Tensor` conforms to `TensorLike`
(`numax.core.tensorlike`), as does `TensorView`, which wraps a `TileTensor` someone
else owns. Every public routine in the `Tensor` tier takes its tensors
through that trait, so `cholesky(a)` and `cholesky(a.block[4, 4](0, 0))`
are one `cholesky`: the second factors a quadrant in place, no copy, no
second kernel.

**Why a `Tensor` wrapper, not a bare `TileTensor`.** `TileTensor` is a
*view*: a pointer plus a layout, not the memory itself, under every engine
MAX ships (`DefaultEngine`, `DevicePointerEngine`, `StaticOffsetEngine` --
all non-owning). Confirmed directly: a function
that builds a local buffer, wraps it in a `TileTensor`, and returns the
`TileTensor` alone produces a dangling pointer the instant the function
returns; a stress test that allocated 2000 more buffers between the call and
first read corrupted 100% of the "returned" tensor's elements. `Tensor` owns
the `DeviceBuffer` alongside a compile-time row-major layout, so the value
`zeros[dtype, 4, 4](ctx)` returns can safely outlive the call that built it.
The view is valid only as long as the owning `Tensor` is.

The seam runs one way cheaply and the other way at a cost, and that
asymmetry is inherent rather than an omission: `tile()` hands out a pointer
and a layout for free, while `from_tile` has to *copy*, because a
`TileTensor` owns nothing that could be adopted. There is deliberately no
constructor taking a `TileTensor`, `DeviceBuffer` or raw pointer.

**Host access goes through `to_host`/`copy_from_host`, never a raw
pointer.** `DeviceBuffer.unsafe_ptr()` is not a safe way to read a tensor's
elements on the host: on CUDA it does not raise, it returns a *device*
pointer, and the host read segfaults the process (verified on an A10G --
a crash, not a catchable error). The two methods below are one
`enqueue_copy` in the direction they name, which is correct on both devices.
`map_to_host` is correct too but costs double: it copies the buffer out on
entry and back on exit, whichever way the caller meant. Scalar `a[i]` and
`a[r, c]` copy one element: a round trip per access on a GPU.

**Compile-time and run-time shapes.** A `Static` carries `row_major[*dims]()`,
which satisfies `numax.core.functional`'s `where all_dims_known and
is_row_major` clause and so reaches `map[gpu=True]`. A `Dynamic` carries
`row_major(Coord)`, built by the `_dyn` factories (`zeros_dyn` and
siblings) or by `as_dynamic()`; the NumPy-named surface reaches the device
from it through `elementwise`, and `as_static[*dims]()` checks the extents
once to cross back.

**Two parameter shapes, and why.** The fixed-arity factories put the count
first with `dtype` defaulted -- `linspace[5](0, 1)`, `eye[3]()`, and
`linspace[5, f32](0, 1)` when the dtype is not `float64`. The variadic ones
cannot: `*dims` has to come last, so `zeros`/`ones`/`full`/`empty` keep
`zeros[f32, 2, 3]()`. That is the whole of the inconsistency, and it is a
language constraint rather than a choice. The fixed-arity group also takes
its endpoints as `Float64` rather than `Scalar[dtype]`: a `Scalar[dtype]`
argument lets the *literals* infer `dtype`, and inference outranks a
default, so `linspace[5](0, 1)` would quietly hand back an integer tensor.

**Where the factories fill.** `zeros`, `ones`, `full` and `empty` are
one `enqueue_memset` on either device. `eye`, `identity`, `tri`,
`linspace`, `logspace`, `arange` and `arange_n` fill on a GPU context
where the buffer lives, one launch each, on a build with an accelerator
and below `float64`; elsewhere they fill a host `List` and upload it.
`geomspace` always fills on the host: its values are successive products,
which a per-element kernel would reproduce only to rounding.

**Which functions need a `DeviceContext`.** The root factories (`zeros`,
`ones`, `full`, `empty`, `eye`, `linspace`, `logspace`, `arange_n`) take one,
because they allocate with no input tensor to inherit a device from.
Everything derived from an existing tensor (`*_like`, `transpose`,
`squeeze`, `stack`, `reshape`, `ravel`, `concatenate`, `split`) allocates on
the *input's* device via `DeviceBuffer.context()`, so those signatures are
unchanged and a derived tensor can never silently land on the wrong device.

**What MAX's own `nn` versions are, and why these are written here.**
`nn` does ship `arange`, `reshape`, `concat`, `split`, `slice`, `tile`,
`broadcast`, `cumsum`, `argsort` and `argmax`/`argmin` over `TileTensor`,
but they are graph-operator kernels, not array functions: `nn.arange`
returns one SIMD vector for a given index rather than filling a tensor, and
`nn.concat` wants a pre-sized output tensor plus a `DeviceContext`. So the
four below are written against this module's own `Tensor` instead.

Their outputs are consumable, which they were not while every shape here
was compile-time: `nn.reshape` returns a `TileTensor` whose extents are
run-time values and whose strides are not the row-major pattern a static
walk requires, and `numax.core.functional.map_strided` walks exactly that (see
`tests/core/test_bridge.mojo`). `numax.stats.argmax`/`argmin` already route
into `nn.argmaxmin`.

**Static and run-time forms side by side.** `TileTensor.transpose()` already
gives a zero-copy *view* with every axis reversed; `transpose` here is an
owned copy, for a result that must outlive its source. `squeeze` and
`stack` each have fixed-shape overloads that keep the extents in the type
(`(1, n) -> (n,)`, two vectors to a `(2, n)`) beside a general form taking
an `axis` and returning a `Dynamic`, since Mojo cannot build a new shape
pack from an arbitrary subset of an existing one.

**Where the element walks run.** The order-preserving routines
(`reshape`, `ravel`, `squeeze`, `expand_dims`, the `atleast_*` family,
`copy`) are one device-to-device copy on a GPU tensor, with no `gpu`
parameter, since a copy is a driver call rather than a kernel. The
reordering ones take `gpu: Bool = False` like the rest of numax, and at
`gpu=True` are one gather launch each: `transpose`, `tril`, `triu`,
constant-mode `pad`, `roll`, `flip`, `rot90`, `repeat`, `tile`, `slice`,
and every
join and split (`concatenate`, `stack`, `split`, `array_split`, `vstack`,
`hstack`, `dstack` and the `_dyn` forms), `broadcast_to`, the `diag`
family, `vander` and `meshgrid`. A residency mismatch prints
the one-line `stderr` notice and takes the host walk.
"""

from std.collections import Array

from max.gpu.host import DeviceBuffer, DeviceContext
from std.sys import has_accelerator
from std.sys.defines import is_defined

comptime _HAS_AUTO_GPU = has_accelerator() and not is_defined[
    "NUMAX_CPU_ONLY"
]()
from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.memory import MutOpaquePointer, unsafe_memcpy, unsafe_memset_zero
from layout import Coord, TileTensor, coord_to_index_list
from layout.coord import DynamicCoord
from layout.layout import Layout, row_major, TensorLayout
from ._drive import _max_matmul
from linalg.matrix_band_part import matrix_band_part as _max_band_part
from ._drive import elementwise
from linalg.transpose import transpose as _max_transpose
from nn.repeat_interleave import repeat_interleave as _nn_repeat
from nn.tile import tile as _nn_tile
from nn.pad import (
    pad_constant as _max_pad_constant,
    pad_reflect as _max_pad_reflect,
    pad_repeat as _max_pad_repeat,
)
from nn.pad_gpu import (
    pad_constant as _max_pad_constant_gpu,
    pad_reflect as _max_pad_reflect_gpu,
    pad_repeat as _max_pad_repeat_gpu,
)
from std.math import sqrt as _sqrt
from std.utils import IndexList

from .compensated import Compensated
from .complex import Complex
from .dual import Dual
from .gradient import Gradient
from .interval import Interval
from .numeric import FloatLike
from .rowwise import RowCoord, reduce_all
from .tensorlike import (
    TensorLike,
    TensorView,
    TensorViewOver,
    dim,
    is_row_major,
)
from ._drive import (
    _dtype_mismatch,
    _shapes_broadcast,
    _BroadcastRank,
    _check_device,
    _flat_out,
    _flat_unchecked,
    _notice,
    _require_contiguous,
)
from .ops import (
    _reflected,
    _rpower,
    add as _add,
    divide as _divide,
    multiply as _multiply,
    negative as _negative,
    power as _power,
    subtract as _subtract,
)
from .logic import (
    equal as _equal,
    greater as _greater,
    greater_equal as _greater_equal,
    less as _less,
    less_equal as _less_equal,
    not_equal as _not_equal,
)


def _product[*dims: Int]() -> Int:
    """The element count of a compile-time shape -- the product of `dims`."""
    var p = 1
    comptime for i in range(dims.__len__()):
        p *= dims[i]
    return p


comptime _LayoutOf[*dims: Int] = type_of(row_major[*dims]())
"""The row-major layout type of a compile-time shape."""

comptime _BlockLayout[m: Int, n: Int, L: TensorLayout] = Layout[
    shape_types=_LayoutOf[m, n]._shape_types, stride_types=L._stride_types
]
"""The layout of an `m x n` block of a tensor laid out as `L`: the block's
compile-time extents over the parent's strides, which is what
`Tensor.block` returns and MAX's own `tile[m, n]` produces."""


comptime _DynLayoutOf[rank: Int] = type_of(
    row_major(DynamicCoord[DType.int64, rank]())
)
"""The row-major layout type of a rank-`rank` shape carried at run time.

Static and dynamic are two spellings rather than one with a sentinel extent
because a sentinel makes staticness depend on a parameter's *value*: under a
generic `*dims` the compiler cannot decide whether `dims[i] >= 0`, so every
generic wrapper -- `zeros_like`, and any caller's own -- would have to
restate a `where` clause to say so. Keeping the two apart makes the answer
structural, and a shape that is static in some axes and dynamic in others is
still expressible by naming its layout type directly.
"""


def _dyn_shape[rank: Int](*extents: Int) -> DynamicCoord[DType.int64, rank]:
    """A rank-`rank` shape coordinate holding `extents`."""
    var shape = DynamicCoord[DType.int64, rank]()
    comptime for i in range(rank):
        shape[i] = rebind[DynamicCoord[DType.int64, rank].Ts[i]](
            Scalar[DType.int64](extents[i])
        )
    return shape


def _dyn_shape_from[
    rank: Int
](extents: List[Int]) -> DynamicCoord[DType.int64, rank]:
    """`_dyn_shape` for extents held in a list rather than a pack, which is
    what a rank-generic computation produces."""
    var shape = DynamicCoord[DType.int64, rank]()
    comptime for i in range(rank):
        shape[i] = rebind[DynamicCoord[DType.int64, rank].Ts[i]](
            Scalar[DType.int64](extents[i])
        )
    return shape


struct Tensor[dtype_: DType, LayoutType_: TensorLayout](
    DevicePassable, Movable, TensorLike, Writable
):
    """An owned `DeviceBuffer` paired with a row-major layout.

    The one owning tensor type in `numax`, on CPU and GPU alike -- see this
    module's docstring for why the wrapper exists and how the device is
    chosen. The shape lives in `LayoutType`, one dimension at a time: an
    extent compiled in as a `ComptimeInt` is known to every `where` clause
    and every kernel launch, one carried as a `Scalar` is read at run time.
    `Static[dtype, 4, 4]` names the fully-static case and
    `Dynamic[dtype, 2]` a matrix whose extents arrive at run time, both of
    them this same type.

    `num_elements` is the compile-time element count and is only meaningful
    when `LayoutType.all_dims_known`; `size()` is the run-time count and is
    correct either way.

    The parameters are spelled `dtype_` and `LayoutType_` and re-exposed as
    `dtype` and `LayoutType` because that is how a struct satisfies a
    trait's associated members in Mojo 1.1: a parameter of the same name
    does not count (`required member 'dtype' is not specified`), and MAX's
    own `TensorLike`-shaped conformers spell it the same way. Positional
    use, `Tensor[dtype, LayoutType]`, is unaffected.

    Conforms to `TensorLike`, so every `Tensor`-tier routine takes one, and
    `tile()` hands out a `TileTensor` that borrows `self` at the mutability
    of the binding. Conforms to `DevicePassable` with the `MutAnyOrigin`
    view as its device type, so a tensor can be passed straight to
    `DeviceContext.enqueue_function` and the kernel receives the tile.
    Conforms to `Writable`, so `print(a)` works; `a.format(precision=8)`
    is the same output with the precision and truncation under the
    caller's control.

    Parameters:
        dtype_: The element type, re-exposed as `dtype`.
        LayoutType_: The layout type, carrying each extent as a compile-time or
            run-time value; re-exposed as `LayoutType`.
    """

    comptime dtype = Self.dtype_
    comptime LayoutType = Self.LayoutType_
    comptime rank = Self.LayoutType.rank
    comptime num_elements = Self.LayoutType.static_product

    var _buffer: DeviceBuffer[Self.dtype]
    var _layout: Self.LayoutType
    var _ctx: DeviceContext.Unknown
    var host_addressable: Bool
    """Whether this tensor's storage can be read through a plain host
    pointer -- true on a CPU context, false on a discrete GPU.

    Recorded once at construction rather than asked per access, because
    `DeviceContext.api()` builds a `String` every call. A GPU whose memory
    *is* host-addressable (Apple's unified memory) is treated as if it were
    not: the mapping path is correct there too, just slower, and this way
    the fast path is only ever taken where it is unconditionally safe.
    """

    @staticmethod
    def _static_layout() raises -> Self.LayoutType:
        """The layout of a fully compile-time shape, which needs nothing at
        run time to build.

        Raises on a run-time-shaped `LayoutType`, where the extents are not
        in the type to read: those tensors are built from a layout, which is
        what `zeros_dyn` and its siblings pass. The check is a comptime
        constant folded away in either case, and is a raise rather than a
        `where` clause because a constraint on `all_dims_known` cannot be
        discharged from inside a function generic over the shape -- every
        wrapper up the call chain would have to restate it.
        """
        if not Self.LayoutType.all_dims_known:
            raise Error(
                "Tensor: the shape is not compile-time; build this tensor from"
                " a layout"
            )
        return rebind[Self.LayoutType](
            row_major(Coord[*Self.LayoutType._shape_types]())
        )

    def __init__(
        out self, ctx: DeviceContext.Optional = DeviceContext.NoneValue
    ) raises:
        """A zero-filled tensor at a compile-time shape, on `ctx`'s device or
        the host. See the layout-taking form below.

        Args:
            ctx: The device to allocate on; the host when absent.

        Raises:
            If the shape is not compile-time, or if allocating or zeroing the
            buffer fails.
        """
        self = Self(Self._static_layout(), ctx)

    def __init__(
        out self,
        var values: List[Scalar[Self.dtype]],
        ctx: DeviceContext.Optional = DeviceContext.NoneValue,
    ) raises:
        """A tensor holding `values`, row-major, at a compile-time shape, on
        `ctx`'s device or the host: `Static[f32, 3]([1.0, 2.0, 3.0], gpu)`.

        Args:
            values: The elements in row-major order, one per element of the
                shape.
            ctx: The device to allocate on; the host when absent.

        Raises:
            If the shape is not compile-time, if `values` does not hold one
            entry per element, or if allocation fails.
        """
        self = Self(Self._static_layout(), values^, ctx)

    def __init__(
        out self,
        layout: Self.LayoutType,
        ctx: DeviceContext.Optional = DeviceContext.NoneValue,
    ) raises:
        """A zero-filled tensor with the given layout, on `ctx`'s device or
        the host.

        Zeroing is `ctx.enqueue_memset`, which runs on the device rather
        than staging a host write, so this is the cheap constructor on both
        paths.

        `ctx` comes **last and optional**, as in every factory, and its
        absence means the host -- one ordering for the whole creation
        surface, so `Static[f32, 3](values, gpu)` and `zeros[f32, 3](gpu)`
        read the same way.

        Not available at `DType.bool`: `enqueue_memset` on a `bool` buffer
        fails to compile under the pinned toolchain ("failed to run the
        pass manager"), and neither does a `comptime if` around it, since
        both branches are still type-checked and `Scalar[bool](0)` is
        rejected on its own. Build a boolean mask from a `List` through the
        constructor below, or get one from a `numax.core.logic` comparison,
        which is where masks come from in practice.

        The host is filled directly. `enqueue_memset` there only *queues* the
        fill, so it needs a `synchronize` before `__getitem__`'s
        host-pointer path can read it, and the pair wakes a thread: 17 us an
        allocation against 0.7. A device fill stays queued and is not waited
        for, since every launch and every host read on its context is
        ordered behind it.

        Args:
            layout: The layout giving the tensor's shape and strides.
            ctx: The device to allocate on; the host when absent.

        Raises:
            If allocating or zeroing the buffer on the device fails.
        """
        var device = _context(ctx)
        self._layout = layout
        self._ctx = device
        self._buffer = device.enqueue_create_buffer[Self.dtype](layout.size())
        self.host_addressable = device.api() == "cpu"
        if self.host_addressable:
            unsafe_memset_zero(self._buffer.unsafe_ptr(), count=layout.size())
        else:
            device.enqueue_memset(self._buffer, Scalar[Self.dtype](0))

    @staticmethod
    def _uninitialized(
        ctx: DeviceContext, layout: Self.LayoutType
    ) raises -> Self:
        """The allocation above with the zeroing taken out: a tensor whose
        elements are whatever was already in the memory.

        **Kernel-author only, and sound under one precondition:** the next
        thing to touch this buffer must be work enqueued on `ctx` that
        writes *every* element. An `elementwise` pass over the whole shape
        qualifies. A partial write does not, and neither does a host read
        through `__getitem__` or `to_host`, nor a launch on a different
        context -- `enqueue_create_buffer` is itself queued and nothing
        here synchronizes it.

        Private for that reason. Public `empty` zero-initializes and says
        so, and the precondition is one a call site inside `numax` can
        check and a caller of `empty` cannot.

        What it saves is the fill the constructor above ends with: a full
        pass over a buffer the kernel is about to overwrite.

        Unlike the zeroing constructor this works at `DType.bool`, which
        `enqueue_memset` cannot compile for. Nothing relies on that yet.
        """
        var device = rebind_var[DeviceContext.Unknown](ctx)
        return Self(
            device.enqueue_create_buffer[Self.dtype](layout.size()),
            layout,
            device,
            device.api() == "cpu",
        )

    @staticmethod
    def _uninitialized(ctx: DeviceContext) raises -> Self:
        """`_uninitialized` at a compile-time shape. See above."""
        return Self._uninitialized(ctx, Self._static_layout())

    def __init__(
        out self,
        layout: Self.LayoutType,
        var values: List[Scalar[Self.dtype]],
        ctx: DeviceContext.Optional = DeviceContext.NoneValue,
    ) raises:
        """A tensor holding `values`, row-major, on `ctx`'s device or the
        host.

        `values` must have exactly `layout.size()` entries, and a list of
        any other length raises rather than reading past its end; this is
        the escape hatch the factory functions below fall back to on a host
        context (and at `float64` or `bool`, where they cannot fill on the
        device).

        Args:
            layout: The layout giving the tensor's shape and strides.
            values: The elements in row-major order, `layout.size()` of them.
            ctx: The device to allocate on; the host when absent.

        Raises:
            If `len(values)` differs from `layout.size()`, or if allocation
            fails.
        """
        if len(values) != layout.size():
            raise Error(
                "Tensor: ",
                len(values),
                " values for ",
                layout.size(),
                " elements",
            )
        var device = _context(ctx)
        self._layout = layout
        self._ctx = device
        self._buffer = device.enqueue_create_buffer[Self.dtype](layout.size())
        self.host_addressable = device.api() == "cpu"
        self._write_host(values)

    def __init__(
        out self,
        var buffer: DeviceBuffer[Self.dtype],
        layout: Self.LayoutType,
        ctx: DeviceContext.Unknown,
        host_addressable: Bool,
    ):
        """Take ownership of an existing buffer and describe it with
        `layout`.

        The retyping constructor, which is what `as_dynamic` and `as_static`
        hand the buffer to: the elements do not move, only the type saying
        what shape they are. `DeviceBuffer` is a reference-counted handle,
        so this shares the allocation rather than copying it, and both
        callers consume their source so only one tensor is left holding it.

        Unchecked: both callers have already established that
        `layout.size()` matches the buffer.

        Args:
            buffer: The buffer to adopt; shared by reference, not copied.
            layout: The layout describing the buffer's elements; unchecked
                against its size.
            ctx: The device context that owns `buffer`.
            host_addressable: Whether the buffer can be read through a plain
                host pointer.
        """
        self._buffer = buffer^
        self._layout = layout
        self._ctx = ctx
        self.host_addressable = host_addressable

    def context(self) raises -> DeviceContext.Unknown:
        """The device this tensor's storage lives on.

        What the derived manipulations use to allocate their result next to
        their input rather than on a device the caller has to name again.

        Returns:
            The `DeviceContext` that owns this tensor's buffer.

        Raises:
            If the buffer's context cannot be retrieved.
        """
        return self._ctx

    def on_host(self) -> Bool:
        """`host_addressable`, as the `TensorLike` method.

        Returns:
            `True` when the storage is host-addressable, which is exactly a CPU
            context.
        """
        return self.host_addressable

    def size(self) -> Int:
        """The element count, read from the layout.

        Correct whether or not the shape is fully compile-time; the
        `num_elements` alias is the comptime answer and is only meaningful
        when `LayoutType.all_dims_known`.

        Returns:
            The number of elements, the product of the extents.
        """
        return self._layout.size()

    def dim[i: Int](self) -> Int:
        """The extent of axis `i`.

        Parameters:
            i: The axis to read, in `[0, rank)`.

        Returns:
            The extent of axis `i`.
        """
        return Int(self._layout.shape[i]().value())

    def dim_at(self, axis: Int) -> Int:
        """The extent of `axis`, chosen at run time.

        `dim` takes its axis as a parameter, which is what a caller writing
        `a.dim[0]()` wants and what a loop over a computed axis cannot use.
        This walks the compile-time axis list and picks one, so an axis
        outside the rank returns `0` rather than failing to compile.

        Args:
            axis: The axis to read.

        Returns:
            The extent of `axis`, or `0` when `axis` is outside the rank.
        """
        var extent = 0
        comptime for i in range(Self.rank):
            if i == axis:
                extent = self.dim[i]()
        return extent

    def stride_at(self, axis: Int) -> Int:
        """The stride of `axis` in elements, chosen at run time.

        The distance in memory between neighbors along `axis`. Row-major
        for every tensor this module builds, but read from the layout
        rather than assumed, so it stays correct for a layout that is not.

        Args:
            axis: The axis to read.

        Returns:
            The stride of `axis` in elements, or `0` when `axis` is outside the
            rank.
        """
        var stride = 0
        comptime for i in range(Self.rank):
            if i == axis:
                stride = Int(self._layout.stride[i]().value())
        return stride

    def tile(
        ref self,
    ) -> TileTensor[Self.dtype, Self.LayoutType, origin_of(self)]:
        """A `TileTensor` view over this tensor's storage, borrowing `self`.

        The type every `numax.core.functional` entry point and every MAX kernel
        takes, on CPU and GPU alike. The tile's origin is this borrow of
        `self`: on a `var` or `mut` binding it is writable, on an immutable
        one it is read-only, and either way it cannot outlive `self`. Where
        a kernel spells `MutAnyOrigin`, MAX's implicit origin cast erases the
        origin at the call site with parameter inference intact, so
        `map(a.tile(), b.tile())` reads as it always did. `store` on a
        read-only tile, or handing one to a `MutAnyOrigin` parameter, is a
        compile error rather than a write through a borrow.

        Built from the buffer's pointer rather than the buffer itself,
        because MAX's `DeviceBuffer` constructor pins the tile to the
        buffer field's origin, which is narrower than `self`'s and not what
        `TensorLike.view` promises.

        Returns:
            A `TileTensor` over this tensor's buffer at its layout, carrying the
            origin of this borrow of `self`.
        """
        return TileTensor[Self.dtype, Self.LayoutType, origin_of(self)](
            ptr=self._buffer.unsafe_ptr()
            .unsafe_mut_cast[origin_of(self).mut]()
            .unsafe_origin_cast[origin_of(self)](),
            layout=self._layout,
        )

    # ------------------------------------------------------------------ #
    # DevicePassable: the kernel receives the `MutAnyOrigin` view. This is
    # the projection `DeviceBuffer` itself makes to a `Pointer`; the owner
    # never crosses the launch boundary, its tile does.
    # ------------------------------------------------------------------ #

    comptime device_type: AnyType = TileTensor[
        Self.dtype, Self.LayoutType, MutAnyOrigin
    ]
    """What a GPU kernel receives when a `Tensor` is passed to
    `enqueue_function`: the same tile `tile()` yields, origin erased, which
    is the type `numax.core.functional`'s kernels declare."""

    def _to_device_type(
        self, mut encoder: Some[DeviceTypeEncoder], target: MutOpaquePointer[_]
    ):
        var v = Self.device_type(
            ptr=self._buffer.unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutAnyOrigin](),
            layout=self._layout,
        )
        v._to_device_type(encoder, target)

    @staticmethod
    def get_type_name() -> String:
        """The type's name for diagnostics, with its dtype and rank.

        Returns:
            A string of the form `Tensor[<dtype>, rank=<rank>]`.
        """
        return String(t"Tensor[{Self.dtype}, rank={Self.rank}]")

    @staticmethod
    def from_tile(
        v: TileTensor[Self.dtype, Self.LayoutType, _],
        ctx: DeviceContext.Optional = DeviceContext.NoneValue,
    ) raises -> Self:
        """A new owning tensor holding a **copy** of `v`'s elements.

        The way back up from the view layer, and the name says copy because
        that is the only thing it can be: a `TileTensor` is a pointer plus a
        layout in every storage policy MAX ships, so there is no buffer to
        adopt and no way to take ownership of one. `tile()` down is free;
        this direction costs an allocation and an element walk.

        Reach for it when a kernel wrote into a view over borrowed storage
        (a `List`, another tensor's slice) and the result has to outlive it.

        **Host-resident views only.** All this has to work with is a pointer
        and a layout -- there is no `DeviceBuffer` behind a `TileTensor` to
        `map_to_host`, so the element walk is a plain host read and a view
        over device memory would segfault it on CUDA, exactly as this
        module's docstring describes for `unsafe_ptr()`. When the source is
        already an owning device-resident `Tensor`, `to_host()` plus a
        factory is the route; `from_tile` is for the borrowed-storage case,
        which is a host case by construction.

        Args:
            v: The host-resident view to copy from, at this tensor's dtype and
                layout type.
            ctx: The device to allocate on; the host when absent.

        Returns:
            A new tensor owning a row-major copy of `v`'s elements.

        Raises:
            If the host context cannot be created or allocation fails.
        """
        var device = _context(ctx)
        var src = v.ptr_at_offset(Coord(0))
        var n = v.layout.size()
        var values = List[Scalar[Self.dtype]](capacity=n)
        for i in range(n):
            values.append(src[unsafe_offset=i])
        return Self(v.layout, values^, device)

    def as_dynamic(var self) raises -> Dynamic[Self.dtype, Self.rank]:
        """The same storage, with the shape moved out of the type and into
        the value.

        The S-to-R direction, and it costs nothing: the buffer is handed
        over rather than copied, and the extents this reads out of the
        compile-time layout are the ones the run-time layout then carries.
        Consumes `self`, since a `Tensor` owns its buffer and two tensors
        cannot own one.

        What it buys is a single type for a variable that is sometimes one
        shape and sometimes another, at the price of the `where` clauses a
        static shape satisfies -- no `coalesce`, and no `enqueue_function`
        launch, which is what `map[gpu=True]` is. The NumPy-named surface
        and `numax.stats`'s distributions still reach the device from here:
        they launch through `max.algorithm.elementwise`, whose grid comes
        from a run-time `Coord`. Going back is `as_static`.

        Returns:
            A `Dynamic` tensor of the same rank sharing this buffer, its extents
            carried at run time.

        Raises:
            Never in practice: the buffer is handed over and no extent is
            checked.
        """
        var extents = List[Int](capacity=Self.rank)
        for d in range(Self.rank):
            extents.append(self.dim_at(d))
        return Dynamic[Self.dtype, Self.rank](
            self._buffer,
            row_major(_dyn_shape_from[Self.rank](extents)),
            self._ctx,
            self.host_addressable,
        )

    def as_static[
        *dims: Int
    ](var self) raises -> Static[Self.dtype, *dims] where (
        _LayoutOf[*dims].rank == Self.rank
    ):
        """The same storage at a compile-time shape, checked once.

        The R-to-S direction: a run-time extent becomes a compile-time fact
        by asserting it, which is the only way that crossing can happen.
        The check is one comparison per axis and raises on a mismatch
        rather than reading past the end of the buffer; past it the result
        is an ordinary static tensor, GPU launch and all.

        Consumes `self` for the same reason `as_dynamic` does. Naming a shape
        the tensor does not have is a run-time error, not a compile-time
        one -- that is the whole point, since the compiler is exactly what
        cannot see the extent being checked.

        Parameters:
            dims: The compile-time extents to assert, one per axis.

        Returns:
            A `Static` tensor of shape `dims` sharing this buffer.

        Raises:
            If any axis's extent differs from the matching entry of `dims`.
        """
        comptime for i in range(Self.rank):
            if self.dim_at(i) != dims[i]:
                raise Error(
                    "as_static: axis ",
                    i,
                    " is ",
                    self.dim_at(i),
                    ", not ",
                    dims[i],
                )
        return Static[Self.dtype, *dims](
            self._buffer,
            rebind[_LayoutOf[*dims]](row_major[*dims]()),
            self._ctx,
            self.host_addressable,
        )

    def to_host[dtype: DType = Self.dtype](self) raises -> List[Scalar[dtype]]:
        """A host copy of every element, row-major.

        The bulk read path: one copy out, whatever the size -- see this
        module's docstring for why `DeviceBuffer.unsafe_ptr()` alone is not
        a safe substitute. `dtype`
        is the `TensorLike` escape for a two-conformer body and defaults to
        this tensor's own; the cast is the identity there.

        Parameters:
            dtype: The element type of the returned list; this tensor's own by
                default, and each element is cast to it.

        Returns:
            Every element in row-major order, as a host `List`.

        Raises:
            If the copy to the host fails.
        """
        var n = self.size()
        if n == 0:
            return List[Scalar[dtype]]()
        var own = List[Scalar[Self.dtype]](unsafe_uninit_length=n)
        if self.host_addressable:
            # Drain whatever is queued, then copy without the queue: on a
            # CPU context an enqueued copy wakes a thread.
            self._ctx.synchronize()
            unsafe_memcpy(
                dest=own.unsafe_ptr(), src=self._buffer.unsafe_ptr(), count=n
            )
        else:
            self._ctx.enqueue_copy(own.unsafe_ptr(), self._buffer)
            self._ctx.synchronize()
        comptime if dtype == Self.dtype:
            return rebind_var[List[Scalar[dtype]]](own^)
        else:
            var out = List[Scalar[dtype]](capacity=n)
            for i in range(n):
                out.append(own[i].cast[dtype]())
            return out^

    def _write_host(mut self, values: List[Scalar[Self.dtype]]) raises:
        """Overwrite the buffer with `values`, whose length the caller has
        checked. Waits for the copy, since `values` is only borrowed."""
        if len(values) == 0:
            return
        if self.host_addressable:
            self._ctx.synchronize()
            unsafe_memcpy(
                dest=self._buffer.unsafe_ptr(),
                src=values.unsafe_ptr(),
                count=len(values),
            )
        else:
            self._ctx.enqueue_copy(self._buffer, values.unsafe_ptr())
            self._ctx.synchronize()

    def __getitem__(self, i: Int) raises -> Scalar[Self.dtype]:
        """Flat (row-major) element read.

        On a CPU context this is a direct pointer read. On a GPU it copies
        that one element back and waits, about 10 us an access -- take one
        `to_host()` copy and index that instead when reading more than a
        handful of elements off a device tensor.

        An index outside `[0, size())` raises rather than reading past the
        buffer.

        Args:
            i: The flat row-major index, in `[0, size())`.

        Returns:
            The element at flat index `i`.

        Raises:
            If `i` is out of range, or if the copy fails.
        """
        self._check_flat(i)
        if self.host_addressable:
            return self._buffer.unsafe_ptr()[unsafe_offset=i]
        var value = Scalar[Self.dtype](0)
        self._ctx.enqueue_copy(
            Pointer(to=value),
            self._buffer.create_sub_buffer[Self.dtype](i, 1),
        )
        self._ctx.synchronize()
        return value

    def __getitem__(self, r: Int, c: Int) raises -> Scalar[Self.dtype]:
        """`a[r, c]` on a rank-2 tensor, row-major.

        The same read as the flat `a[r * cols + c]`, spelled the way the
        shape is. Rank-2 only -- axis `1` is a compile-time error on
        a rank-1 tensor, so a wrong-rank call fails where it is written.
        `.tile()[i, j, k]` is the general form, and the same per-access
        mapping cost applies on a GPU. Each index is checked against its
        own axis, so `a[0, cols]` raises rather than reading `a[1, 0]`.

        Args:
            r: The row index, in `[0, dim[0]())`.
            c: The column index, in `[0, dim[1]())`.

        Returns:
            The element at row `r`, column `c`.

        Raises:
            If an index is out of range for its axis, or if the copy
            fails.
        """
        self._check_axis(0, r)
        self._check_axis(1, c)
        return self[r * self.dim[1]() + c]

    def __getitem__(
        self, i: Int, j: Int, k: Int
    ) raises -> Scalar[Self.dtype] where Self.rank == 3:
        """`a[i, j, k]` on a rank-3 tensor, row-major, each index checked
        against its axis. The per-access device cost of the flat read
        applies.

        Args:
            i: The index along axis `0`.
            j: The index along axis `1`.
            k: The index along axis `2`.

        Returns:
            The element at `(i, j, k)`.

        Raises:
            If an index is out of range for its axis, or if the copy
            fails.
        """
        self._check_axis(0, i)
        self._check_axis(1, j)
        self._check_axis(2, k)
        return self[(i * self.dim_at(1) + j) * self.dim_at(2) + k]

    def __setitem__(mut self, r: Int, c: Int, value: Scalar[Self.dtype]) raises:
        """`a[r, c] = v` on a rank-2 tensor. See `__getitem__` above.

        Args:
            r: The row index, in `[0, dim[0]())`.
            c: The column index, in `[0, dim[1]())`.
            value: The element to store.

        Raises:
            If an index is out of range for its axis, or if the copy
            fails.
        """
        self._check_axis(0, r)
        self._check_axis(1, c)
        self[r * self.dim[1]() + c] = value

    def __setitem__(
        mut self, i: Int, j: Int, k: Int, value: Scalar[Self.dtype]
    ) raises where Self.rank == 3:
        """`a[i, j, k] = v` on a rank-3 tensor. See `__getitem__` above.

        Args:
            i: The index along axis `0`.
            j: The index along axis `1`.
            k: The index along axis `2`.
            value: The element to store.

        Raises:
            If an index is out of range for its axis, or if the copy
            fails.
        """
        self._check_axis(0, i)
        self._check_axis(1, j)
        self._check_axis(2, k)
        self[(i * self.dim_at(1) + j) * self.dim_at(2) + k] = value

    def _check_flat(self, i: Int) raises:
        """Raise unless `0 <= i < size()`."""
        if i < 0 or i >= self.size():
            raise Error(
                "Tensor: index ",
                i,
                " is out of range for ",
                self.size(),
                " elements",
            )

    def _check_axis(self, axis: Int, i: Int) raises:
        """Raise unless `0 <= i < dim_at(axis)`."""
        if i < 0 or i >= self.dim_at(axis):
            raise Error(
                "Tensor: index ",
                i,
                " is out of range for axis ",
                axis,
                " of extent ",
                self.dim_at(axis),
            )

    def _view_of[
        rank: Int
    ](
        mut self, starts: IndexList[rank], stops: IndexList[rank]
    ) raises -> TensorViewOver[
        Self.dtype, _DynLayoutOf[rank], origin_of(self)
    ] where (
        rank == Self.rank
    ):
        """The borrowed box `[starts, stops)` of this row-major tensor: the
        parent's pointer advanced to the box's first element, the box's
        extents, and the parent's own strides -- the layout every slice of
        a row-major tensor has, contiguous only when all but the leading
        sliced axis are whole."""
        var parent = List[Int](length=rank, fill=0)
        var shape = List[Int](length=rank, fill=0)
        var offset = 0
        var stride = 1
        for k in range(rank):
            var d = rank - 1 - k
            var extent = self.dim_at(d)
            if starts[d] < 0 or stops[d] > extent or starts[d] > stops[d]:
                raise Error(
                    "Tensor: slice ",
                    starts[d],
                    ":",
                    stops[d],
                    " is out of range for axis ",
                    d,
                    " of extent ",
                    extent,
                )
            parent[d] = extent
            shape[d] = stops[d] - starts[d]
            offset += starts[d] * stride
            stride *= extent
        var layout = rebind[_DynLayoutOf[rank]](
            Layout(
                _dyn_shape_from[rank](shape),
                row_major(_dyn_shape_from[rank](parent)).stride_coord(),
            )
        )
        var t = self.tile()
        var sub = TileTensor[Self.dtype, _DynLayoutOf[rank], origin_of(self)](
            ptr=t.unsafe_ptr().unsafe_offset(offset), layout=layout
        )
        return TensorView(sub, self.context())

    @staticmethod
    def _bounds(s: Slice, extent: Int) raises -> Tuple[Int, Int]:
        """`s` resolved against `extent` the way NumPy resolves it --
        negative ends count from the back, missing ones are the whole axis,
        out-of-range ones clip -- with a step of one required."""
        var resolved = s.indices(extent)
        if resolved[2] != 1:
            raise Error(
                "Tensor: a slice step of ",
                resolved[2],
                " is not a view; take a strided copy with `slice` or `take`",
            )
        return (resolved[0], max(resolved[0], resolved[1]))

    def __getitem__(
        mut self, rows: Slice
    ) raises -> TensorViewOver[
        Self.dtype, _DynLayoutOf[Self.rank], origin_of(self)
    ]:
        """`a[i:j]`: the rows `i` to `j` along the first axis, every other
        axis whole, as a `TensorView` over this tensor's storage -- no copy,
        and writes through the view land here. NumPy's basic slicing: ends
        may be omitted or negative, and clip to the axis. A step other than
        one raises, since it would not be a view of contiguous rows.
        `slice` is the copying spelling, returning an owned `Dynamic`.

        The view is contiguous, so every flattening routine takes it.

        Bind the view before operating on it -- `var v = a[1:3]` then
        `v * 2.0`. Chained inline, `a[1:3] * 2.0` fails to compile: the
        pinned toolchain cannot infer the origin of a view returned from a
        `mut self` call inside a larger expression.

        Args:
            rows: The unit-step slice of the first axis; its ends may be omitted
                or negative, and clip.

        Returns:
            A contiguous `TensorView` over the selected rows of this tensor's
            storage.

        Raises:
            If `rows` has a step other than one.
        """
        var starts = IndexList[Self.rank](0)
        var stops = IndexList[Self.rank](0)
        for d in range(Self.rank):
            stops[d] = self.dim_at(d)
        var b = Self._bounds(rows, self.dim_at(0))
        starts[0] = b[0]
        stops[0] = b[1]
        return self._view_of[Self.rank](starts, stops)

    def __getitem__(
        mut self, rows: Slice, cols: Slice
    ) raises -> TensorViewOver[
        Self.dtype, _DynLayoutOf[Self.rank], origin_of(self)
    ] where (Self.rank >= 2):
        """`a[i:j, k:l]`: a box of the first two axes as a `TensorView`,
        no copy. A box that does not span every column is strided -- its
        rows are `a`'s rows apart -- so the routines that flatten their
        argument refuse it with a clear error, and `copy(v)` (or `to_host`)
        makes it contiguous; `a[i:j, :]` stays contiguous.

        Args:
            rows: The unit-step slice of the first axis.
            cols: The unit-step slice of the second axis.

        Returns:
            A `TensorView` over the box, strided unless `cols` spans every
            column.

        Raises:
            If either slice has a step other than one.
        """
        var starts = IndexList[Self.rank](0)
        var stops = IndexList[Self.rank](0)
        for d in range(Self.rank):
            stops[d] = self.dim_at(d)
        var r = Self._bounds(rows, self.dim_at(0))
        var c = Self._bounds(cols, self.dim_at(1))
        starts[0] = r[0]
        stops[0] = r[1]
        starts[1] = c[0]
        stops[1] = c[1]
        return self._view_of[Self.rank](starts, stops)

    def block[
        m: Int, n: Int
    ](mut self, r: Int, c: Int) raises -> TensorViewOver[
        Self.dtype, _BlockLayout[m, n, Self.LayoutType], origin_of(self)
    ] where (Self.rank == 2 and Self.LayoutType.all_dims_known):
        """The `m x n` block whose top-left element is `a[r, c]`, as a
        `TensorView` of a compile-time shape -- so a factorization runs on
        one quadrant in place, `cholesky(a.block[2, 2](0, 0))`, in place of
        `TensorView(a.tile().tile[2, 2](0, 0), a.context())`. Element
        offsets, not tile indices, and the parent's strides; a block that
        does not fit raises.

        Parameters:
            m: The block's row count.
            n: The block's column count.

        Args:
            r: The row of the block's top-left element.
            c: The column of the block's top-left element.

        Returns:
            A `TensorView` of compile-time shape `m x n` over this tensor's
            storage, with the parent's strides.

        Raises:
            If the block does not fit inside the matrix.
        """
        if r < 0 or c < 0 or r + m > self.dim_at(0) or c + n > self.dim_at(1):
            raise Error(
                "Tensor.block: a ",
                m,
                "x",
                n,
                " block at (",
                r,
                ", ",
                c,
                ") does not fit a ",
                self.dim_at(0),
                "x",
                self.dim_at(1),
                " tensor",
            )
        var t = self.tile()
        var layout = rebind[_BlockLayout[m, n, Self.LayoutType]](
            Layout(row_major[m, n]().shape_coord(), t.layout.stride_coord())
        )
        var sub = TileTensor[
            Self.dtype, _BlockLayout[m, n, Self.LayoutType], origin_of(self)
        ](
            ptr=t.unsafe_ptr().unsafe_offset(r * self.dim_at(1) + c),
            layout=layout,
        )
        return TensorView(sub, self.context())

    def __setitem__(mut self, i: Int, value: Scalar[Self.dtype]) raises:
        """Flat (row-major) element assignment.

        Same split as `__getitem__`: a direct pointer write on a CPU
        context, a one-element copy on a GPU. `copy_from_host` is the bulk
        path.

        Args:
            i: The flat row-major index; not bounds-checked.
            value: The element to store.

        Raises:
            If the copy fails on a device tensor.
        """
        if self.host_addressable:
            self._buffer.unsafe_ptr()[unsafe_offset=i] = value
            return
        self._ctx.enqueue_copy(
            self._buffer.create_sub_buffer[Self.dtype](i, 1),
            Pointer(to=value),
        )
        self._ctx.synchronize()

    def format(
        self,
        *,
        precision: Int = 4,
        threshold: Int = 1000,
        edge_items: Int = 3,
    ) raises -> String:
        """`a`'s contents as a string, NumPy-`arrayprint`-shaped.

        `print(a)` is this at the defaults; call it directly when the
        defaults are wrong -- `print(a.format(precision=8))`.

        Every element is printed with `precision` digits after the decimal
        point. Brackets nest by shape, so a matrix prints one row per line
        and the 2-D blocks of a rank-3 tensor are separated by a blank one.
        Past `threshold` elements every axis longer than `2 * edge_items`
        shows only that many entries from each end with a `...` between
        them, the same truncation NumPy's default printer applies.

        NumPy's line-wrapping (`linewidth`) is not reproduced: a row is one
        line however long it is.

        Args:
            precision: Digits printed after the decimal point; `4` by default.
            threshold: The element count past which long axes are elided; `1000`
                by default.
            edge_items: Entries kept from each end of an elided axis; `3` by
                default.

        Returns:
            The tensor's contents as nested, bracketed rows.

        Raises:
            If reading the elements back to the host fails.
        """
        return _format_tensor(self, precision, threshold, edge_items)

    def write_to(self, mut writer: Some[Writer]):
        """`print(a)`, at `format`'s default settings.

        `format` above is the same output with `precision`, `threshold`
        and `edge_items` under the caller's control; both go through
        `_format_tensor` below, so the two cannot disagree.

        `Writable.write_to` cannot raise, but reading the elements can --
        it is a device mapping. A failed read prints as `<unreadable>`
        rather than taking the process down inside a `print`; a caller who
        needs the error takes `to_host()` itself, which does raise.

        Args:
            writer: The writer the formatted contents go to.
        """
        try:
            writer.write(_format_tensor(self, 4, 1000, 3))
        except e:
            writer.write("<unreadable: ", String(e), ">")

    def write_repr_to(self, mut writer: Some[Writer]):
        """`repr(a)`: what `print` shows, with the shape and dtype after it,
        as in `Tensor([1.0, 2.0], shape=(2,), dtype=float32)`.

        Args:
            writer: The writer the formatted contents go to.
        """
        writer.write("Tensor(", self, ", shape=(")
        comptime for i in range(Self.rank):
            writer.write(self.dim[i](), "," if Self.rank == 1 else "")
            comptime if i + 1 < Self.rank:
                writer.write(", ")
        writer.write("), dtype=", Self.dtype, ")")

    # Forward to `numax.core.ops`, picking `gpu` from where `self` lives on
    # a build with an accelerator (`__add__` says why and where not). Each
    # carries `where is_row_major[Self]` because the
    # routine it forwards to flattens, and a generic `Self` cannot prove
    # that on its own; at a concrete shape the clause is immediate.

    def __add__(self, other: Self) raises -> Self where is_row_major[Self]:
        """`a + b`, elementwise. Forwards to `numax.core.ops.add`.

        **The operators follow the tensor.** An operator cannot spell a
        `gpu` parameter, so on a build with an accelerator it checks where
        `self` lives at run time and calls `add[gpu=True]` for a GPU-context
        tensor. The check sits under `comptime if has_accelerator()`, which
        the compiler answers from the build target: a GPU-less build never
        compiles the device kernel, so this costs nothing there and still
        builds. A host-context tensor, or any tensor on a GPU-less build,
        takes the host path; an operand on the other device takes the
        `_drive` stderr notice.

        `ponytail:` **not at `float64`.** A `float64` device kernel does not
        compile on Metal, and numax names no architecture, so there is no
        way to ask "does this target have `double`" short of an Apple
        branch. A `float64` operator therefore stays on the host with the
        notice, on every backend; `add[gpu=True]` still reaches a CUDA
        device at `float64`. The upgrade is a target capability query for
        `float64`, if the stdlib grows one.

        Args:
            other: The right operand, of the same type as `self`.

        Returns:
            A new tensor holding `self + other` elementwise, on `self`'s device.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _add[gpu=True](self, other)
        return _add(self, other)

    def __add__(
        self, other: Scalar[Self.dtype]
    ) raises -> Self where is_row_major[Self]:
        """`a + b` with a scalar `b`. Follows the tensor; see `__add__`.

        Args:
            other: The scalar added to every element.

        Returns:
            A new tensor holding `self + other` elementwise, on `self`'s device.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _add[gpu=True](self, other)
        return _add(self, other)

    def __sub__(self, other: Self) raises -> Self where is_row_major[Self]:
        """`a - b`, elementwise. Forwards to `numax.core.ops.subtract`. Follows the tensor to its
        device, as `__add__` describes.

        Args:
            other: The right operand, of the same type as `self`.

        Returns:
            A new tensor holding `self - other` elementwise, on `self`'s device.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _subtract[gpu=True](self, other)
        return _subtract(self, other)

    def __sub__(
        self, other: Scalar[Self.dtype]
    ) raises -> Self where is_row_major[Self]:
        """`a - b` with a scalar `b`. Follows the tensor; see `__add__`.

        Args:
            other: The scalar subtracted from every element.

        Returns:
            A new tensor holding `self - other` elementwise, on `self`'s device.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _subtract[gpu=True](self, other)
        return _subtract(self, other)

    def __mul__(self, other: Self) raises -> Self where is_row_major[Self]:
        """`a * b`, elementwise. Forwards to `numax.core.ops.multiply`. Follows the tensor to its
        device, as `__add__` describes.

        Args:
            other: The right operand, of the same type as `self`.

        Returns:
            A new tensor holding `self * other` elementwise, on `self`'s device.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _multiply[gpu=True](self, other)
        return _multiply(self, other)

    def __mul__(
        self, other: Scalar[Self.dtype]
    ) raises -> Self where is_row_major[Self]:
        """`a * b` with a scalar `b`. Follows the tensor; see `__add__`.

        Args:
            other: The scalar every element is multiplied by.

        Returns:
            A new tensor holding `self * other` elementwise, on `self`'s device.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _multiply[gpu=True](self, other)
        return _multiply(self, other)

    def __truediv__(self, other: Self) raises -> Self where is_row_major[Self]:
        """`a / b`, elementwise. Forwards to `numax.core.ops.divide`. Follows the tensor to its
        device, as `__add__` describes.

        Args:
            other: The right operand, of the same type as `self`.

        Returns:
            A new tensor holding `self / other` elementwise, on `self`'s device.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _divide[gpu=True](self, other)
        return _divide(self, other)

    def __truediv__(
        self, other: Scalar[Self.dtype]
    ) raises -> Self where is_row_major[Self]:
        """`a / b` with a scalar `b`. Follows the tensor; see `__add__`.

        Args:
            other: The scalar every element is divided by.

        Returns:
            A new tensor holding `self / other` elementwise, on `self`'s device.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _divide[gpu=True](self, other)
        return _divide(self, other)

    def __neg__(self) raises -> Self where is_row_major[Self]:
        """`-a`, elementwise. Forwards to `numax.core.ops.negative`. Follows the tensor to its
        device, as `__add__` describes.

        Returns:
            A new tensor holding `-self` elementwise, on `self`'s device.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _negative[gpu=True](self)
        return _negative(self)

    def __radd__(
        self, other: Scalar[Self.dtype]
    ) raises -> Self where is_row_major[Self]:
        """`b + a` with a scalar `b` on the left, so `2.0 + a` compiles.
        The same launch as `a + b`, which commutes.

        Args:
            other: The scalar on the left of `+`.

        Returns:
            A new tensor holding `other + self` elementwise, on `self`'s device.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        return self.__add__(other)

    def __rmul__(
        self, other: Scalar[Self.dtype]
    ) raises -> Self where is_row_major[Self]:
        """`b * a` with a scalar `b` on the left, so `2.0 * a` compiles.
        The same launch as `a * b`, which commutes.

        Args:
            other: The scalar on the left of `*`.

        Returns:
            A new tensor holding `other * self` elementwise, on `self`'s device.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        return self.__mul__(other)

    def __rsub__(
        self, other: Scalar[Self.dtype]
    ) raises -> Self where is_row_major[Self]:
        """`b - a` with a scalar `b` on the left. One launch with the
        operands swapped inside the op; follows the tensor, see `__add__`.

        Args:
            other: The scalar on the left of `-`.

        Returns:
            A new tensor holding `other - self` elementwise, on `self`'s device.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _reflected[kind="sub", gpu=True](self, other)
        return _reflected[kind="sub"](self, other)

    def __rtruediv__(
        self, other: Scalar[Self.dtype]
    ) raises -> Self where is_row_major[Self]:
        """`b / a` with a scalar `b` on the left. One launch with the
        operands swapped inside the op; follows the tensor, see `__add__`.

        Args:
            other: The scalar on the left of `/`.

        Returns:
            A new tensor holding `other / self` elementwise, on `self`'s device.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _reflected[kind="div", gpu=True](self, other)
        return _reflected[kind="div"](self, other)

    def __pow__(
        self, other: Self
    ) raises -> Self where (
        is_row_major[Self] and Self.dtype.is_floating_point()
    ):
        """`a ** b`, elementwise. Forwards to `numax.core.ops.power` and
        follows the tensor, as `__add__` describes.

        Args:
            other: The elementwise exponents, of the same type as `self`.

        Returns:
            A new tensor holding `self ** other` elementwise, on `self`'s
            device.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _power[gpu=True](self, other)
        return _power(self, other)

    def __pow__(
        self, other: Scalar[Self.dtype]
    ) raises -> Self where (
        is_row_major[Self] and Self.dtype.is_floating_point()
    ):
        """`a ** b` with a scalar exponent. Follows the tensor.

        Args:
            other: The exponent applied to every element.

        Returns:
            A new tensor holding `self ** other` elementwise, on `self`'s
            device.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _power[gpu=True](self, other)
        return _power(self, other)

    def __rpow__(
        self, other: Scalar[Self.dtype]
    ) raises -> Self where (
        is_row_major[Self] and Self.dtype.is_floating_point()
    ):
        """`b ** a` with a scalar base on the left. Follows the tensor.

        Args:
            other: The scalar base raised to each element.

        Returns:
            A new tensor holding `other ** self` elementwise, on `self`'s
            device.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _rpower[gpu=True](self, other)
        return _rpower(self, other)

    def __iadd__(mut self, other: Self) raises where is_row_major[Self]:
        """`a += b` with a tensor `b`: `a = a + b`, on `a`'s device.
        The result replaces `a`'s buffer rather than overwriting it, which
        no borrowed `TensorView` can observe -- a view borrows `a` and so
        cannot outlive the mutation.

        Args:
            other: The right operand, of the same type as `self`.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        self = self.__add__(other)

    def __iadd__(
        mut self, other: Scalar[Self.dtype]
    ) raises where is_row_major[Self]:
        """`a += b` with a scalar `b`: `a = a + b`, on `a`'s device.
        The result replaces `a`'s buffer rather than overwriting it, which
        no borrowed `TensorView` can observe -- a view borrows `a` and so
        cannot outlive the mutation.

        Args:
            other: The scalar right operand.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        self = self.__add__(other)

    def __isub__(mut self, other: Self) raises where is_row_major[Self]:
        """`a -= b` with a tensor `b`: `a = a - b`, on `a`'s device.
        The result replaces `a`'s buffer rather than overwriting it, which
        no borrowed `TensorView` can observe -- a view borrows `a` and so
        cannot outlive the mutation.

        Args:
            other: The right operand, of the same type as `self`.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        self = self.__sub__(other)

    def __isub__(
        mut self, other: Scalar[Self.dtype]
    ) raises where is_row_major[Self]:
        """`a -= b` with a scalar `b`: `a = a - b`, on `a`'s device.
        The result replaces `a`'s buffer rather than overwriting it, which
        no borrowed `TensorView` can observe -- a view borrows `a` and so
        cannot outlive the mutation.

        Args:
            other: The scalar right operand.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        self = self.__sub__(other)

    def __imul__(mut self, other: Self) raises where is_row_major[Self]:
        """`a *= b` with a tensor `b`: `a = a * b`, on `a`'s device.
        The result replaces `a`'s buffer rather than overwriting it, which
        no borrowed `TensorView` can observe -- a view borrows `a` and so
        cannot outlive the mutation.

        Args:
            other: The right operand, of the same type as `self`.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        self = self.__mul__(other)

    def __imul__(
        mut self, other: Scalar[Self.dtype]
    ) raises where is_row_major[Self]:
        """`a *= b` with a scalar `b`: `a = a * b`, on `a`'s device.
        The result replaces `a`'s buffer rather than overwriting it, which
        no borrowed `TensorView` can observe -- a view borrows `a` and so
        cannot outlive the mutation.

        Args:
            other: The scalar right operand.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        self = self.__mul__(other)

    def __itruediv__(mut self, other: Self) raises where is_row_major[Self]:
        """`a /= b` with a tensor `b`: `a = a / b`, on `a`'s device.
        The result replaces `a`'s buffer rather than overwriting it, which
        no borrowed `TensorView` can observe -- a view borrows `a` and so
        cannot outlive the mutation.

        Args:
            other: The right operand, of the same type as `self`.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        self = self.__truediv__(other)

    def __itruediv__(
        mut self, other: Scalar[Self.dtype]
    ) raises where is_row_major[Self]:
        """`a /= b` with a scalar `b`: `a = a / b`, on `a`'s device.
        The result replaces `a`'s buffer rather than overwriting it, which
        no borrowed `TensorView` can observe -- a view borrows `a` and so
        cannot outlive the mutation.

        Args:
            other: The scalar right operand.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        self = self.__truediv__(other)

    def __ipow__(
        mut self, other: Self
    ) raises where is_row_major[Self] and Self.dtype.is_floating_point():
        """`a **= b` with a tensor `b`: `a = a ** b`.

        Args:
            other: The right operand, of the same type as `self`.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        self = self.__pow__(other)

    def __ipow__(
        mut self, other: Scalar[Self.dtype]
    ) raises where is_row_major[Self] and Self.dtype.is_floating_point():
        """`a **= b` with a scalar `b`: `a = a ** b`.

        Args:
            other: The scalar right operand.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        self = self.__pow__(other)

    def __lt__(
        self, other: Self
    ) raises -> Tensor[DType.bool, Self.LayoutType] where is_row_major[Self]:
        """`a < b` against a tensor, elementwise, as a bool tensor of
        `a`'s shape: `numpy`'s comparison, and the mask `where`, `compress`
        and `extract` take. Forwards to `numax.core.logic.less` and
        follows the tensor, as `__add__` describes.

        Args:
            other: The tensor compared against, of the same type as `self`.

        Returns:
            A `bool` tensor of `self`'s shape, true where `self < other`.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _less[gpu=True](self, other)
        return _less(self, other)

    def __lt__(
        self, other: Scalar[Self.dtype]
    ) raises -> Tensor[DType.bool, Self.LayoutType] where is_row_major[Self]:
        """`a < b` against a scalar, elementwise, as a bool tensor of
        `a`'s shape: `numpy`'s comparison, and the mask `where`, `compress`
        and `extract` take. Forwards to `numax.core.logic.less` and
        follows the tensor, as `__add__` describes.

        Args:
            other: The scalar every element is compared against.

        Returns:
            A `bool` tensor of `self`'s shape, true where `self < other`.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _less[gpu=True](self, other)
        return _less(self, other)

    def __le__(
        self, other: Self
    ) raises -> Tensor[DType.bool, Self.LayoutType] where is_row_major[Self]:
        """`a <= b` against a tensor, elementwise, as a bool tensor of
        `a`'s shape: `numpy`'s comparison, and the mask `where`, `compress`
        and `extract` take. Forwards to `numax.core.logic.less_equal` and
        follows the tensor, as `__add__` describes.

        Args:
            other: The tensor compared against, of the same type as `self`.

        Returns:
            A `bool` tensor of `self`'s shape, true where `self <= other`.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _less_equal[gpu=True](self, other)
        return _less_equal(self, other)

    def __le__(
        self, other: Scalar[Self.dtype]
    ) raises -> Tensor[DType.bool, Self.LayoutType] where is_row_major[Self]:
        """`a <= b` against a scalar, elementwise, as a bool tensor of
        `a`'s shape: `numpy`'s comparison, and the mask `where`, `compress`
        and `extract` take. Forwards to `numax.core.logic.less_equal` and
        follows the tensor, as `__add__` describes.

        Args:
            other: The scalar every element is compared against.

        Returns:
            A `bool` tensor of `self`'s shape, true where `self <= other`.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _less_equal[gpu=True](self, other)
        return _less_equal(self, other)

    def __gt__(
        self, other: Self
    ) raises -> Tensor[DType.bool, Self.LayoutType] where is_row_major[Self]:
        """`a > b` against a tensor, elementwise, as a bool tensor of
        `a`'s shape: `numpy`'s comparison, and the mask `where`, `compress`
        and `extract` take. Forwards to `numax.core.logic.greater` and
        follows the tensor, as `__add__` describes.

        Args:
            other: The tensor compared against, of the same type as `self`.

        Returns:
            A `bool` tensor of `self`'s shape, true where `self > other`.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _greater[gpu=True](self, other)
        return _greater(self, other)

    def __gt__(
        self, other: Scalar[Self.dtype]
    ) raises -> Tensor[DType.bool, Self.LayoutType] where is_row_major[Self]:
        """`a > b` against a scalar, elementwise, as a bool tensor of
        `a`'s shape: `numpy`'s comparison, and the mask `where`, `compress`
        and `extract` take. Forwards to `numax.core.logic.greater` and
        follows the tensor, as `__add__` describes.

        Args:
            other: The scalar every element is compared against.

        Returns:
            A `bool` tensor of `self`'s shape, true where `self > other`.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _greater[gpu=True](self, other)
        return _greater(self, other)

    def __ge__(
        self, other: Self
    ) raises -> Tensor[DType.bool, Self.LayoutType] where is_row_major[Self]:
        """`a >= b` against a tensor, elementwise, as a bool tensor of
        `a`'s shape: `numpy`'s comparison, and the mask `where`, `compress`
        and `extract` take. Forwards to `numax.core.logic.greater_equal` and
        follows the tensor, as `__add__` describes.

        Args:
            other: The tensor compared against, of the same type as `self`.

        Returns:
            A `bool` tensor of `self`'s shape, true where `self >= other`.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _greater_equal[gpu=True](self, other)
        return _greater_equal(self, other)

    def __ge__(
        self, other: Scalar[Self.dtype]
    ) raises -> Tensor[DType.bool, Self.LayoutType] where is_row_major[Self]:
        """`a >= b` against a scalar, elementwise, as a bool tensor of
        `a`'s shape: `numpy`'s comparison, and the mask `where`, `compress`
        and `extract` take. Forwards to `numax.core.logic.greater_equal` and
        follows the tensor, as `__add__` describes.

        Args:
            other: The scalar every element is compared against.

        Returns:
            A `bool` tensor of `self`'s shape, true where `self >= other`.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _greater_equal[gpu=True](self, other)
        return _greater_equal(self, other)

    def __eq__(
        self, other: Self
    ) raises -> Tensor[DType.bool, Self.LayoutType] where is_row_major[Self]:
        """`a == b` against a tensor, elementwise, as a bool tensor of
        `a`'s shape: `numpy`'s comparison, and the mask `where`, `compress`
        and `extract` take. Forwards to `numax.core.logic.equal` and
        follows the tensor, as `__add__` describes.

        Args:
            other: The tensor compared against, of the same type as `self`.

        Returns:
            A `bool` tensor of `self`'s shape, true where `self == other`.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _equal[gpu=True](self, other)
        return _equal(self, other)

    def __eq__(
        self, other: Scalar[Self.dtype]
    ) raises -> Tensor[DType.bool, Self.LayoutType] where is_row_major[Self]:
        """`a == b` against a scalar, elementwise, as a bool tensor of
        `a`'s shape: `numpy`'s comparison, and the mask `where`, `compress`
        and `extract` take. Forwards to `numax.core.logic.equal` and
        follows the tensor, as `__add__` describes.

        Args:
            other: The scalar every element is compared against.

        Returns:
            A `bool` tensor of `self`'s shape, true where `self == other`.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _equal[gpu=True](self, other)
        return _equal(self, other)

    def __ne__(
        self, other: Self
    ) raises -> Tensor[DType.bool, Self.LayoutType] where is_row_major[Self]:
        """`a != b` against a tensor, elementwise, as a bool tensor of
        `a`'s shape: `numpy`'s comparison, and the mask `where`, `compress`
        and `extract` take. Forwards to `numax.core.logic.not_equal` and
        follows the tensor, as `__add__` describes.

        Args:
            other: The tensor compared against, of the same type as `self`.

        Returns:
            A `bool` tensor of `self`'s shape, true where `self != other`.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _not_equal[gpu=True](self, other)
        return _not_equal(self, other)

    def __ne__(
        self, other: Scalar[Self.dtype]
    ) raises -> Tensor[DType.bool, Self.LayoutType] where is_row_major[Self]:
        """`a != b` against a scalar, elementwise, as a bool tensor of
        `a`'s shape: `numpy`'s comparison, and the mask `where`, `compress`
        and `extract` take. Forwards to `numax.core.logic.not_equal` and
        follows the tensor, as `__add__` describes.

        Args:
            other: The scalar every element is compared against.

        Returns:
            A `bool` tensor of `self`'s shape, true where `self != other`.

        Raises:
            If the device launch fails, or when a host fallback runs under the
            `"raise"` fallback policy.
        """
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _not_equal[gpu=True](self, other)
        return _not_equal(self, other)

    # Mixed operands: any other `TensorLike` of the same dtype -- a view
    # of other storage, a `Static` beside a `Dynamic`, a broadcastable
    # shape -- through the broadcasting free functions, into a
    # run-time-shaped result. A same-typed operand takes the overloads
    # above, which keep the static shape.
    #
    # The dtype is a `comptime assert` in each body rather than a `where`
    # clause, and two compile-time shapes are checked with
    # `_shapes_broadcast`, so the two common mistakes stop on a sentence
    # naming the fix instead of "no matching method" or a call that can
    # only raise. `tests/compile_fail/` holds both to their messages.

    def __add__[
        B: TensorLike
    ](self, other: B) raises -> Dynamic[
        Self.dtype, _BroadcastRank[Self.LayoutType, B.LayoutType]
    ] where (is_row_major[Self] and is_row_major[B]):
        """`a + b` against any `TensorLike` `b` of the same dtype, at two
        broadcastable shapes. Forwards to `numax.core.ops.add`'s
        broadcasting overload and follows `a` to its device.

        Parameters:
            B: The type of the right operand, any row-major `TensorLike` of
                `self`'s dtype.

        Args:
            other: The right operand, broadcast against `self`.

        Returns:
            A new `Dynamic` tensor at the broadcast shape holding `self +
            other`, on `self`'s device.

        Raises:
            If the shapes do not broadcast, if the device launch fails, or when
            a host fallback runs under the `"raise"` fallback policy.
        """
        comptime assert B.dtype == Self.dtype, _dtype_mismatch["+"]
        _shapes_broadcast["+", Self.LayoutType, B.LayoutType]()
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _add[gpu=True](self, other)
        return _add(self, other)

    def __sub__[
        B: TensorLike
    ](self, other: B) raises -> Dynamic[
        Self.dtype, _BroadcastRank[Self.LayoutType, B.LayoutType]
    ] where (is_row_major[Self] and is_row_major[B]):
        """`a - b` against any `TensorLike` `b` of the same dtype, at two
        broadcastable shapes. Forwards to `numax.core.ops.subtract`'s
        broadcasting overload and follows `a` to its device.

        Parameters:
            B: The type of the right operand, any row-major `TensorLike` of
                `self`'s dtype.

        Args:
            other: The right operand, broadcast against `self`.

        Returns:
            A new `Dynamic` tensor at the broadcast shape holding `self -
            other`, on `self`'s device.

        Raises:
            If the shapes do not broadcast, if the device launch fails, or when
            a host fallback runs under the `"raise"` fallback policy.
        """
        comptime assert B.dtype == Self.dtype, _dtype_mismatch["-"]
        _shapes_broadcast["-", Self.LayoutType, B.LayoutType]()
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _subtract[gpu=True](self, other)
        return _subtract(self, other)

    def __mul__[
        B: TensorLike
    ](self, other: B) raises -> Dynamic[
        Self.dtype, _BroadcastRank[Self.LayoutType, B.LayoutType]
    ] where (is_row_major[Self] and is_row_major[B]):
        """`a * b` against any `TensorLike` `b` of the same dtype, at two
        broadcastable shapes. Forwards to `numax.core.ops.multiply`'s
        broadcasting overload and follows `a` to its device.

        Parameters:
            B: The type of the right operand, any row-major `TensorLike` of
                `self`'s dtype.

        Args:
            other: The right operand, broadcast against `self`.

        Returns:
            A new `Dynamic` tensor at the broadcast shape holding `self *
            other`, on `self`'s device.

        Raises:
            If the shapes do not broadcast, if the device launch fails, or when
            a host fallback runs under the `"raise"` fallback policy.
        """
        comptime assert B.dtype == Self.dtype, _dtype_mismatch["*"]
        _shapes_broadcast["*", Self.LayoutType, B.LayoutType]()
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _multiply[gpu=True](self, other)
        return _multiply(self, other)

    def __truediv__[
        B: TensorLike
    ](self, other: B) raises -> Dynamic[
        Self.dtype, _BroadcastRank[Self.LayoutType, B.LayoutType]
    ] where (is_row_major[Self] and is_row_major[B]):
        """`a / b` against any `TensorLike` `b` of the same dtype, at two
        broadcastable shapes. Forwards to `numax.core.ops.divide`'s
        broadcasting overload and follows `a` to its device.

        Parameters:
            B: The type of the right operand, any row-major `TensorLike` of
                `self`'s dtype.

        Args:
            other: The right operand, broadcast against `self`.

        Returns:
            A new `Dynamic` tensor at the broadcast shape holding `self /
            other`, on `self`'s device.

        Raises:
            If the shapes do not broadcast, if the device launch fails, or when
            a host fallback runs under the `"raise"` fallback policy.
        """
        comptime assert B.dtype == Self.dtype, _dtype_mismatch["/"]
        _shapes_broadcast["/", Self.LayoutType, B.LayoutType]()
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _divide[gpu=True](self, other)
        return _divide(self, other)

    def __lt__[
        B: TensorLike
    ](self, other: B) raises -> Dynamic[
        DType.bool, _BroadcastRank[Self.LayoutType, B.LayoutType]
    ] where (is_row_major[Self] and is_row_major[B]):
        """`a < b` against any `TensorLike` `b` of the same dtype, at two
        broadcastable shapes, as a `bool` tensor.

        Parameters:
            B: The type of the right operand, any row-major `TensorLike` of
                `self`'s dtype.

        Args:
            other: The right operand, broadcast against `self`.

        Returns:
            A `bool` `Dynamic` tensor at the broadcast shape, true where `self <
            other`.

        Raises:
            If the shapes do not broadcast, if the device launch fails, or when
            a host fallback runs under the `"raise"` fallback policy.
        """
        comptime assert B.dtype == Self.dtype, _dtype_mismatch["<"]
        _shapes_broadcast["<", Self.LayoutType, B.LayoutType]()
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _less[gpu=True](self, other)
        return _less(self, other)

    def __le__[
        B: TensorLike
    ](self, other: B) raises -> Dynamic[
        DType.bool, _BroadcastRank[Self.LayoutType, B.LayoutType]
    ] where (is_row_major[Self] and is_row_major[B]):
        """`a <= b` against any `TensorLike` `b` of the same dtype, at two
        broadcastable shapes, as a `bool` tensor.

        Parameters:
            B: The type of the right operand, any row-major `TensorLike` of
                `self`'s dtype.

        Args:
            other: The right operand, broadcast against `self`.

        Returns:
            A `bool` `Dynamic` tensor at the broadcast shape, true where `self
            <= other`.

        Raises:
            If the shapes do not broadcast, if the device launch fails, or when
            a host fallback runs under the `"raise"` fallback policy.
        """
        comptime assert B.dtype == Self.dtype, _dtype_mismatch["<="]
        _shapes_broadcast["<=", Self.LayoutType, B.LayoutType]()
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _less_equal[gpu=True](self, other)
        return _less_equal(self, other)

    def __gt__[
        B: TensorLike
    ](self, other: B) raises -> Dynamic[
        DType.bool, _BroadcastRank[Self.LayoutType, B.LayoutType]
    ] where (is_row_major[Self] and is_row_major[B]):
        """`a > b` against any `TensorLike` `b` of the same dtype, at two
        broadcastable shapes, as a `bool` tensor.

        Parameters:
            B: The type of the right operand, any row-major `TensorLike` of
                `self`'s dtype.

        Args:
            other: The right operand, broadcast against `self`.

        Returns:
            A `bool` `Dynamic` tensor at the broadcast shape, true where `self >
            other`.

        Raises:
            If the shapes do not broadcast, if the device launch fails, or when
            a host fallback runs under the `"raise"` fallback policy.
        """
        comptime assert B.dtype == Self.dtype, _dtype_mismatch[">"]
        _shapes_broadcast[">", Self.LayoutType, B.LayoutType]()
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _greater[gpu=True](self, other)
        return _greater(self, other)

    def __ge__[
        B: TensorLike
    ](self, other: B) raises -> Dynamic[
        DType.bool, _BroadcastRank[Self.LayoutType, B.LayoutType]
    ] where (is_row_major[Self] and is_row_major[B]):
        """`a >= b` against any `TensorLike` `b` of the same dtype, at two
        broadcastable shapes, as a `bool` tensor.

        Parameters:
            B: The type of the right operand, any row-major `TensorLike` of
                `self`'s dtype.

        Args:
            other: The right operand, broadcast against `self`.

        Returns:
            A `bool` `Dynamic` tensor at the broadcast shape, true where `self
            >= other`.

        Raises:
            If the shapes do not broadcast, if the device launch fails, or when
            a host fallback runs under the `"raise"` fallback policy.
        """
        comptime assert B.dtype == Self.dtype, _dtype_mismatch[">="]
        _shapes_broadcast[">=", Self.LayoutType, B.LayoutType]()
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _greater_equal[gpu=True](self, other)
        return _greater_equal(self, other)

    def __eq__[
        B: TensorLike
    ](self, other: B) raises -> Dynamic[
        DType.bool, _BroadcastRank[Self.LayoutType, B.LayoutType]
    ] where (is_row_major[Self] and is_row_major[B]):
        """`a == b` against any `TensorLike` `b` of the same dtype, at two
        broadcastable shapes, as a `bool` tensor.

        Parameters:
            B: The type of the right operand, any row-major `TensorLike` of
                `self`'s dtype.

        Args:
            other: The right operand, broadcast against `self`.

        Returns:
            A `bool` `Dynamic` tensor at the broadcast shape, true where `self
            == other`.

        Raises:
            If the shapes do not broadcast, if the device launch fails, or when
            a host fallback runs under the `"raise"` fallback policy.
        """
        comptime assert B.dtype == Self.dtype, _dtype_mismatch["=="]
        _shapes_broadcast["==", Self.LayoutType, B.LayoutType]()
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _equal[gpu=True](self, other)
        return _equal(self, other)

    def __ne__[
        B: TensorLike
    ](self, other: B) raises -> Dynamic[
        DType.bool, _BroadcastRank[Self.LayoutType, B.LayoutType]
    ] where (is_row_major[Self] and is_row_major[B]):
        """`a != b` against any `TensorLike` `b` of the same dtype, at two
        broadcastable shapes, as a `bool` tensor.

        Parameters:
            B: The type of the right operand, any row-major `TensorLike` of
                `self`'s dtype.

        Args:
            other: The right operand, broadcast against `self`.

        Returns:
            A `bool` `Dynamic` tensor at the broadcast shape, true where `self
            != other`.

        Raises:
            If the shapes do not broadcast, if the device launch fails, or when
            a host fallback runs under the `"raise"` fallback policy.
        """
        comptime assert B.dtype == Self.dtype, _dtype_mismatch["!="]
        _shapes_broadcast["!=", Self.LayoutType, B.LayoutType]()
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                return _not_equal[gpu=True](self, other)
        return _not_equal(self, other)

    def __matmul__[
        B: TensorLike
    ](self, other: B) raises -> Tensor[
        Self.dtype, _LayoutOf[dim[Self, 0], dim[B, 1]]
    ] where (
        Self.LayoutType.rank == 2
        and Self.LayoutType.all_dims_known
        and B.LayoutType.rank == 2
        and B.LayoutType.all_dims_known
    ):
        """`a @ b`, the matrix product of two compile-time-shaped matrices,
        on `a`'s device: `numax.linalg.matmul`'s spelling as an operator.

        MAX's `linalg.matmul` does the work, as it does for that function
        -- one call and MAX's whole dispatch tree -- called here directly
        because `numax.core` depends on nothing else in numax. It follows
        the tensor as `__add__` describes: a device `a` multiplies on its
        device, a `float64` one on the host. A shape mismatch is a compile
        error, since both extents are in the types.

        Parameters:
            B: The type of the right matrix, compile-time `k x n` where `self`
                is `m x k`.

        Args:
            other: The right matrix, of `self`'s dtype.

        Returns:
            A new `m x n` tensor holding the matrix product, on `self`'s device.

        Raises:
            If allocation, MAX's `matmul` or the device synchronization fails.
        """
        comptime assert B.dtype == Self.dtype, _dtype_mismatch["@"]
        comptime assert (
            dim[B, 0] == dim[Self, 1]
        ), "a @ b: the inner extents differ -- a's columns must equal b's rows"
        comptime m = dim[Self, 0]
        comptime n = dim[B, 1]
        var ctx = self.context()
        var result = Tensor[Self.dtype, _LayoutOf[m, n]](ctx)
        var c = result.tile()
        var av = self.tile()
        var bv = other.tile()
        var a_tile = TileTensor[Self.dtype, Self.LayoutType, MutAnyOrigin](
            ptr=av.unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutAnyOrigin](),
            layout=av.layout,
        )
        var b_tile = TileTensor[Self.dtype, B.LayoutType, MutAnyOrigin](
            ptr=bv.unsafe_ptr()
            .unsafe_bitcast[Scalar[Self.dtype]]()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutAnyOrigin](),
            layout=bv.layout,
        )
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.host_addressable:
                _max_matmul[target="gpu"](c, a_tile, b_tile, ctx)
                ctx.synchronize()
                return result^
        _max_matmul[target="cpu"](c, a_tile, b_tile, ctx)
        ctx.synchronize()
        return result^

    def copy_from_host(mut self, values: List[Scalar[Self.dtype]]) raises:
        """Overwrite every element from a host buffer, row-major.

        `values` must have exactly `size()` entries, or this raises. On a
        GPU context the write has reached the device when this returns.

        Args:
            values: The new elements in row-major order, `size()` of them.

        Raises:
            If `len(values)` differs from `size()`, or if the copy fails.
        """
        var n = self.size()
        if len(values) != n:
            raise Error(
                "Tensor.copy_from_host: ",
                len(values),
                " values for ",
                n,
                " elements",
            )
        self._write_host(values)

    def to(self, ctx: DeviceContext) raises -> Self:
        """Return a copy of this tensor resident on `ctx` (host or GPU).

        When `ctx` has the same residency as `self` on the host, this copies
        directly in host memory; across host/device boundaries it transfers
        through `to_host` and `copy_from_host`.
        """
        var out = Self._uninitialized(ctx, self._layout)
        var target = rebind_var[DeviceContext.Unknown](ctx)
        if not self.on_host() and not out.on_host() and self._ctx == target:
            target.enqueue_copy(out._buffer, self._buffer)
            target.synchronize()
            return out^
        out.copy_from_host(self.to_host())
        return out^

    def cpu(self) raises -> Self:
        """Return a host-resident copy of this tensor."""
        return self.to(DeviceContext.cpu())

    def gpu(self, ctx: DeviceContext) raises -> Self:
        """Return a copy of this tensor resident on the accelerator `ctx`."""
        return self.to(ctx)

    def copy(self) raises -> Self:
        """Return an owned copy of this tensor on its own device."""
        return copy(self)

    def fill(mut self, value: Scalar[Self.dtype]) raises:
        """Fill every element of this tensor in-place with `value` on its own
        device."""
        var n = self.size()
        if n == 0:
            return
        comptime if _DEVICE_FILL[Self.dtype]:
            if not self.on_host():
                var dst = self._buffer.unsafe_ptr()
                var ctx = self._ctx

                @always_inline
                def fill_kernel[
                    width: Int, alignment: Int = 1
                ](coord: Coord) {var dst, var value}:
                    var idx = coord_to_index_list(coord)[0]
                    dst[unsafe_offset=idx] = value

                elementwise[simd_width=1, target="gpu"](
                    fill_kernel, Coord(n), ctx
                )
                return
        with self._buffer.map_to_host() as host:
            for i in range(n):
                host[i] = value

    def astype[target: DType](self) raises -> Tensor[target, Self.LayoutType]:
        """Cast every element of this tensor to `target`, preserving layout and
        device."""
        var n = self.size()
        var out = Tensor[target, Self.LayoutType]._uninitialized(
            self._ctx, self._layout
        )
        if n == 0:
            return out^
        comptime if (
            _HAS_AUTO_GPU
            and Self.dtype != DType.float64
            and target != DType.float64
            and Self.dtype != DType.bool
            and target != DType.bool
        ):
            if not self.on_host():
                var src = self._buffer.unsafe_ptr()
                var dst = out._buffer.unsafe_ptr()

                @always_inline
                def cast_kernel[
                    width: Int, alignment: Int = 1
                ](coord: Coord) {var src, var dst}:
                    var idx = coord_to_index_list(coord)[0]
                    dst[unsafe_offset=idx] = src[unsafe_offset=idx].cast[
                        target
                    ]()

                elementwise[simd_width=1, target="gpu"](
                    cast_kernel, Coord(n), self._ctx
                )
                return out^
        var src_vals = self.to_host()
        var dst_vals = List[Scalar[target]](capacity=n)
        for i in range(n):
            dst_vals.append(src_vals[i].cast[target]())
        out.copy_from_host(dst_vals)
        return out^

    def flatten(self) raises -> Dynamic[Self.dtype, 1]:
        """Return a contiguous 1-D copy of this tensor on its own device."""
        var n = self.size()
        var out = Dynamic[Self.dtype, 1]._uninitialized(
            self._ctx, row_major(_dyn_shape[1](n))
        )
        if n == 0:
            return out^
        if not self.on_host():
            self._ctx.enqueue_copy(out._buffer, self._buffer)
            self._ctx.synchronize()
            return out^
        out.copy_from_host(self.to_host())
        return out^

    def T(
        self,
    ) raises -> Static[Self.dtype, dim[Self, 1], dim[Self, 0]] where (
        Self.rank == 2 and Self.LayoutType.all_dims_known
    ):
        """Matrix transpose of a static rank-2 tensor on its own device."""
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.on_host():
                return transpose[gpu=True](self)
        return transpose(self)

    def T(
        self,
    ) raises -> Dynamic[Self.dtype, 2] where (
        Self.rank == 2 and not Self.LayoutType.all_dims_known
    ):
        """Matrix transpose of a dynamic rank-2 tensor on its own device."""
        var rows = self.dim_at(0)
        var cols = self.dim_at(1)
        var out = Dynamic[Self.dtype, 2]._uninitialized(
            self._ctx, row_major(_dyn_shape[2](cols, rows))
        )
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.on_host():
                var src = self._buffer.unsafe_ptr()
                var dst = out._buffer.unsafe_ptr()

                @always_inline
                def t_kernel[
                    width: Int, alignment: Int = 1
                ](coord: Coord) {var src, var dst, var rows, var cols}:
                    var at = coord_to_index_list(coord)
                    var c = at[0]
                    var r = at[1]
                    dst[unsafe_offset=c * rows + r] = src[
                        unsafe_offset=r * cols + c
                    ]

                elementwise[simd_width=1, target="gpu"](
                    t_kernel, Coord(cols, rows), self._ctx
                )
                return out^
        var vals = self.to_host()
        var res = List[Scalar[Self.dtype]](capacity=rows * cols)
        for c in range(cols):
            for r in range(rows):
                res.append(vals[r * cols + c])
        out.copy_from_host(res)
        return out^

    def transpose(
        self,
    ) raises -> Static[Self.dtype, dim[Self, 1], dim[Self, 0]] where (
        Self.rank == 2 and Self.LayoutType.all_dims_known
    ):
        """Matrix transpose of a static rank-2 tensor (`self.T()`)."""
        return self.T()

    def transpose(
        self,
    ) raises -> Dynamic[Self.dtype, 2] where (
        Self.rank == 2 and not Self.LayoutType.all_dims_known
    ):
        """Matrix transpose of a dynamic rank-2 tensor (`self.T()`)."""
        return self.T()

    def row(
        mut self, i: Int
    ) raises -> TensorViewOver[
        Self.dtype, _DynLayoutOf[1], origin_of(self)
    ] where (Self.rank == 2):
        """Zero-copy 1-D row view `self[i, :]` of a rank-2 tensor."""
        var r = i if i >= 0 else self.dim_at(0) + i
        self._check_axis(0, r)
        var cols = self.dim_at(1)
        var layout = rebind[_DynLayoutOf[1]](row_major(_dyn_shape[1](cols)))
        var t = self.tile()
        var sub = TileTensor[Self.dtype, _DynLayoutOf[1], origin_of(self)](
            ptr=t.unsafe_ptr().unsafe_offset(r * cols), layout=layout
        )
        return TensorView(sub, self.context())

    def col(self, j: Int) raises -> Dynamic[Self.dtype, 1] where Self.rank == 2:
        """Contiguous 1-D copy of column `j` (`self[:, j]`) on `self`'s device.
        """
        var c = j if j >= 0 else self.dim_at(1) + j
        self._check_axis(1, c)
        var rows = self.dim_at(0)
        var cols = self.dim_at(1)
        var out = Dynamic[Self.dtype, 1]._uninitialized(
            self._ctx, row_major(_dyn_shape[1](rows))
        )
        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.on_host():
                var src = self._buffer.unsafe_ptr()
                var dst = out._buffer.unsafe_ptr()

                @always_inline
                def gather_col[
                    width: Int, alignment: Int = 1
                ](coord: Coord) {var src, var dst, var cols, var c}:
                    var r = coord_to_index_list(coord)[0]
                    dst[unsafe_offset=r] = src[unsafe_offset=r * cols + c]

                elementwise[simd_width=1, target="gpu"](
                    gather_col, Coord(rows), self._ctx
                )
                return out^
        var vals = self.to_host()
        var res = List[Scalar[Self.dtype]](capacity=rows)
        for r in range(rows):
            res.append(vals[r * cols + c])
        out.copy_from_host(res)
        return out^

    def __getitem__(
        mut self, row: Int, cols: Slice
    ) raises -> TensorViewOver[
        Self.dtype, _DynLayoutOf[1], origin_of(self)
    ] where (Self.rank == 2):
        """`a[i, start:stop]`: zero-copy 1-D view of row `i` sliced along columns.
        """
        var r = row if row >= 0 else self.dim_at(0) + row
        self._check_axis(0, r)
        var n_cols = self.dim_at(1)
        var b = Self._bounds(cols, n_cols)
        var length = b[1] - b[0]
        var layout = rebind[_DynLayoutOf[1]](row_major(_dyn_shape[1](length)))
        var t = self.tile()
        var sub = TileTensor[Self.dtype, _DynLayoutOf[1], origin_of(self)](
            ptr=t.unsafe_ptr().unsafe_offset(r * n_cols + b[0]), layout=layout
        )
        return TensorView(sub, self.context())

    def __getitem__(
        self, rows: Slice, col: Int
    ) raises -> Dynamic[Self.dtype, 1] where Self.rank == 2:
        """`a[start:stop:step, j]`: 1-D column slice (supports positive or
        negative step)."""
        var c = col if col >= 0 else self.dim_at(1) + col
        self._check_axis(1, c)
        var n_rows = self.dim_at(0)
        var n_cols = self.dim_at(1)
        var resolved = rows.indices(n_rows)
        var start = resolved[0]
        var stop = resolved[1]
        var step = resolved[2]
        var count = 0
        if step > 0 and stop > start:
            count = (stop - start + step - 1) // step
        elif step < 0 and start > stop:
            count = (start - stop - step - 1) // (-step)
        var out = Dynamic[Self.dtype, 1]._uninitialized(
            self._ctx, row_major(_dyn_shape[1](count))
        )
        if count == 0:
            return out^
        var vals = self.to_host()
        var res = List[Scalar[Self.dtype]](capacity=count)
        for k in range(count):
            var r = start + k * step
            res.append(vals[r * n_cols + c])
        out.copy_from_host(res)
        return out^

    def step_slice(self, s: Slice) raises -> Dynamic[Self.dtype, Self.rank]:
        """Slice along axis 0 with arbitrary nonzero step (including negative
        steps like `Slice(None, None, -1)` to reverse), returning an owned
        `Dynamic` tensor on `self`'s device."""
        return slice(self, s)

    def _reduce_scalar[
        monoid: StaticString
    ](self) raises -> Scalar[Self.dtype] where is_row_major[Self]:
        var n = self.size()
        if n == 0:
            raise Error("Tensor.", monoid, ": cannot reduce an empty tensor")
        var out = Static[Self.dtype, 1](self._ctx)
        var view = TileTensor(
            self._buffer.unsafe_ptr(),
            row_major(_dyn_shape[1](n)),
        )

        @always_inline
        def identity[
            w: Int
        ](tile: SIMD[Self.dtype, w], idx: RowCoord[1]) {} -> SIMD[
            Self.dtype, w
        ]:
            return tile

        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64 and Self.dtype != DType.bool:
            if not self.on_host():
                reduce_all[monoid=monoid, gpu=True](
                    view, out.tile(), identity, n, Optional(self._ctx)
                )
                return out[0]
        reduce_all[monoid=monoid, gpu=False](
            view, out.tile(), identity, n, Optional(self._ctx)
        )
        return out[0]

    def sum(self) raises -> Scalar[Self.dtype] where is_row_major[Self]:
        """Sum of all elements, running on `self`'s device."""
        return self._reduce_scalar["sum"]()

    def mean(
        self,
    ) raises -> Scalar[Self.dtype] where (
        is_row_major[Self] and Self.dtype.is_floating_point()
    ):
        """Arithmetic mean of all elements, running on `self`'s device."""
        var n = self.size()
        if n == 0:
            raise Error("Tensor.mean: cannot take mean of an empty tensor")
        return self.sum() / Scalar[Self.dtype](n)

    def min(self) raises -> Scalar[Self.dtype] where is_row_major[Self]:
        """Minimum element, running on `self`'s device."""
        return self._reduce_scalar["min"]()

    def max(self) raises -> Scalar[Self.dtype] where is_row_major[Self]:
        """Maximum element, running on `self`'s device."""
        return self._reduce_scalar["max"]()

    def norm(
        self,
    ) raises -> Scalar[Self.dtype] where (
        is_row_major[Self] and Self.dtype.is_floating_point()
    ):
        """Euclidean 2-norm `sqrt(sum(x^2))`, running on `self`'s device."""
        var n = self.size()
        if n == 0:
            return Scalar[Self.dtype](0)
        var out = Static[Self.dtype, 1](self._ctx)
        var view = TileTensor(
            self._buffer.unsafe_ptr(),
            row_major(_dyn_shape[1](n)),
        )

        @always_inline
        def sq[
            w: Int
        ](tile: SIMD[Self.dtype, w], idx: RowCoord[1]) {} -> SIMD[
            Self.dtype, w
        ]:
            return tile * tile

        comptime if _HAS_AUTO_GPU and Self.dtype != DType.float64:
            if not self.on_host():
                reduce_all[monoid="sum", gpu=True](
                    view, out.tile(), sq, n, Optional(self._ctx)
                )
                return _sqrt(out[0])
        reduce_all[monoid="sum", gpu=False](
            view, out.tile(), sq, n, Optional(self._ctx)
        )
        return _sqrt(out[0])

    def argmin(self) raises -> Int:
        """Flat index of the first minimum element."""
        var vals = self.to_host()
        if len(vals) == 0:
            raise Error("Tensor.argmin: empty tensor")
        var best_idx = 0
        var best_val = vals[0]
        for i in range(1, len(vals)):
            if vals[i] < best_val:
                best_val = vals[i]
                best_idx = i
        return best_idx

    def argmax(self) raises -> Int:
        """Flat index of the first maximum element."""
        var vals = self.to_host()
        if len(vals) == 0:
            raise Error("Tensor.argmax: empty tensor")
        var best_idx = 0
        var best_val = vals[0]
        for i in range(1, len(vals)):
            if vals[i] > best_val:
                best_val = vals[i]
                best_idx = i
        return best_idx

    def all(self) raises -> Bool:
        """`True` iff every element is nonzero."""
        var vals = self.to_host()
        var zero = Scalar[Self.dtype](0)
        for i in range(len(vals)):
            if vals[i] == zero:
                return False
        return True

    def any(self) raises -> Bool:
        """`True` iff at least one element is nonzero."""
        var vals = self.to_host()
        var zero = Scalar[Self.dtype](0)
        for i in range(len(vals)):
            if vals[i] != zero:
                return True
        return False


comptime Static[dtype: DType, *dims: Int] = Tensor[dtype, _LayoutOf[*dims]]
"""`Tensor` at a compile-time shape: `Static[f32, 2, 3]` is a 2x3.

The struct's own name cannot double as this alias, so a signature whose
extents are known at compile time spells `Static` and one whose extents
are not spells `Dynamic`; the factories take the same `*dims`.
"""


def _canonical[
    T: TensorLike, //, *dims: Int, dtype: DType = T.dtype
](a: T) raises -> TensorViewOver[dtype, _LayoutOf[*dims], MutUntrackedOrigin]:
    """`a` re-viewed at the canonical row-major layout type of `dims`.

    For a generic routine that has to call an axis routine whose `where`
    clause speaks about rank: Mojo's prover matches facts syntactically, so
    `T.LayoutType.rank == 2` in the caller does not discharge
    `T.LayoutType.rank > 1` in the callee, while on `_LayoutOf[rows, n]` the
    rank is structural and every such clause evaluates on its own. Sound
    because `is_row_major[T]` says the storage already has these strides;
    `dims` must be `a`'s own extents, which every caller spells as
    `dim[T, i]`.

    Untracked, because a value carrying `origin_of(a)` cannot be returned
    from a function generic over `a`'s type ("might expand to a
    RegisterPassable type"), and taken by borrow with the mutability added
    back, because `TensorView` wants a mutable tile and the routines this feeds
    only read. For a call expression inside a routine that holds `a` that
    is no loss; do not store the result past `a`, and do not write through
    it.

    Contiguity is checked at compile time where the layout is static and at
    run time otherwise, so a rank-generic caller (`tensorsolve`) can use it
    on a `Tensor[dtype, SomeLayout]` it has already sized at run time.
    """
    comptime if T.LayoutType.all_dims_known:
        comptime assert is_row_major[
            T
        ], "_canonical: a strided view cannot be re-viewed row-major"
    else:
        _require_contiguous(a)
    var v = a.tile()
    return TensorView(
        TileTensor[dtype, _LayoutOf[*dims], MutUntrackedOrigin](
            ptr=v.unsafe_ptr()
            .unsafe_bitcast[Scalar[dtype]]()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
            layout=row_major[*dims](),
        ),
        a.context(),
    )


def _canonical_dyn[
    T: TensorLike, //, rank: Int, dtype: DType = T.dtype
](a: T, *extents: Int) raises -> TensorViewOver[
    dtype, _DynLayoutOf[rank], MutUntrackedOrigin
]:
    """`_canonical` at a run-time shape: `a`'s contiguous elements re-viewed
    as a rank-`rank` row-major tensor of `extents`, which must multiply to
    `a.size()` (checked). What `tensordot` uses to hand a rank-k tensor to
    `matmul`'s run-time overload without a copy."""
    comptime if T.LayoutType.all_dims_known:
        comptime assert is_row_major[
            T
        ], "_canonical_dyn: a strided view cannot be re-viewed row-major"
    else:
        _require_contiguous(a)
    var count = 1
    for d in range(rank):
        count *= extents[d]
    if count != a.size():
        raise Error("_canonical_dyn: ", count, " elements asked of ", a.size())
    var v = a.tile()
    return TensorView(
        TileTensor[dtype, _DynLayoutOf[rank], MutUntrackedOrigin](
            ptr=v.unsafe_ptr()
            .unsafe_bitcast[Scalar[dtype]]()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
            layout=row_major(_dyn_shape[rank](*extents)),
        ),
        a.context(),
    )


comptime Dynamic[dtype: DType, rank: Int] = Tensor[dtype, _DynLayoutOf[rank]]
"""`Tensor` at a rank that is compile-time and extents that are not:
`Dynamic[f32, 2]` is a matrix whose shape is a constructor argument.

`zeros_dyn` and its siblings build one. The name differs from `Static`
rather than overloading it because a parameter list of extents and a
parameter list holding only a rank cannot be told apart at a call site.
"""


def _context(ctx: DeviceContext.Optional) raises -> DeviceContext.Unknown:
    """The device a factory should allocate on: the caller's, or the host.

    Every factory below takes `ctx` last and optional, so `zeros[f32, 2,
    3]()` lands on the CPU and `zeros[f32, 2, 3](gpu)` lands on `gpu`, as
    `Tensor`'s own constructors do. It cannot be an ordinary default
    argument because `DeviceContext.cpu()`
    raises, and a raising expression is not admissible in that position.
    """
    return rebind_var[DeviceContext.Unknown](
        ctx.value()
    ) if ctx else rebind_var[DeviceContext.Unknown](DeviceContext.cpu())


def zeros[
    dtype: DType, *dims: Int
](ctx: DeviceContext.Optional = DeviceContext.NoneValue) raises -> Static[
    dtype, *dims
]:
    """A new tensor of the given compile-time shape on `ctx`'s device,
    filled with `0`.

    Parameters:
        dtype: The element type.
        dims: The compile-time extents, one per axis.

    Args:
        ctx: The device to allocate on; the host when absent.

    Returns:
        A new zero-filled `Static` tensor of shape `dims`.

    Raises:
        If allocating or filling the buffer on the device fails.
    """
    return Static[dtype, *dims](_context(ctx))


def zeros_dyn[
    dtype: DType, rank: Int
](
    *extents: Int, ctx: DeviceContext.Optional = DeviceContext.NoneValue
) raises -> Dynamic[dtype, rank]:
    """A new zero-filled tensor of rank `rank` whose extents are `extents`.

    The run-time-shaped sibling of `zeros`: `zeros_dyn[f32, 2](rows, cols)`
    where `zeros[f32, 4, 3]()` would have compiled the shape in.

    Parameters:
        dtype: The element type.
        rank: The number of axes.

    Args:
        extents: The run-time extents, `rank` of them.
        ctx: The device to allocate on; the host when absent.

    Returns:
        A new zero-filled `Dynamic` tensor of shape `extents`.

    Raises:
        If allocating or filling the buffer on the device fails.
    """
    return Dynamic[dtype, rank](
        row_major(_dyn_shape[rank](*extents)), _context(ctx)
    )


def asarray[
    dtype: DType
](
    var values: List[Scalar[dtype]],
    ctx: DeviceContext.Optional = DeviceContext.NoneValue,
) raises -> Dynamic[dtype, 1]:
    """A rank-1 tensor holding `values`, as long as `values` is.

    The constructor for data whose length is a run-time fact.
    `Static[dtype, n](values, ctx)` needs `n` in the type, so anything
    producing a count instead of a constant -- a boolean mask, `unique`, a
    file read -- had no way to hand back a right-sized tensor. This does,
    and it is what those functions return.

    Parameters:
        dtype: The element type.

    Args:
        values: The elements to hold, in order.
        ctx: The device to allocate on; the host when absent.

    Returns:
        A new rank-1 `Dynamic` tensor of length `len(values)`.

    Raises:
        If allocating the buffer or copying `values` into it fails.
    """
    var n = len(values)
    var result = Dynamic[dtype, 1](row_major(_dyn_shape[1](n)), _context(ctx))
    result.copy_from_host(values)
    return result^


def asarray[
    dtype: DType
](
    values: Span[Scalar[dtype], _],
    ctx: DeviceContext.Optional = DeviceContext.NoneValue,
) raises -> Dynamic[dtype, 1]:
    """A rank-1 `Dynamic` tensor copied from a borrowed `Span` without taking
    ownership of a `List`.

    Parameters:
        dtype: The element type.

    Args:
        values: Borrowed contiguous elements.
        ctx: The device to allocate on; the host when absent.

    Returns:
        A new rank-1 `Dynamic` tensor of length `len(values)`.

    Raises:
        If allocating the buffer or copying fails.
    """
    var n = len(values)
    var buf = List[Scalar[dtype]](capacity=n)
    for i in range(n):
        buf.append(values[i])
    var result = Dynamic[dtype, 1](row_major(_dyn_shape[1](n)), _context(ctx))
    result.copy_from_host(buf)
    return result^


def asarray[
    dtype: DType, n: Int
](
    values: Array[Scalar[dtype], n],
    ctx: DeviceContext.Optional = DeviceContext.NoneValue,
) raises -> Static[dtype, n]:
    """A rank-1 `Static` tensor holding the elements of a fixed-size `Array`.

    Parameters:
        dtype: The element type.
        n: Compile-time length, inferred from `values`.

    Args:
        values: Fixed-size stack array of scalars.
        ctx: The device to allocate on; the host when absent.

    Returns:
        A new `Static[dtype, n]` tensor.

    Raises:
        If allocating or filling the buffer fails.
    """
    var buf = List[Scalar[dtype]](capacity=n)
    for i in range(n):
        buf.append(values[i])
    return Static[dtype, n](buf^, _context(ctx))


def asarray[
    dtype: DType
](
    rows: List[List[Scalar[dtype]]],
    ctx: DeviceContext.Optional = DeviceContext.NoneValue,
) raises -> Dynamic[dtype, 2]:
    """A rank-2 `Dynamic` tensor built from a rectangular list of rows.

    Parameters:
        dtype: The element type.

    Args:
        rows: Non-ragged list of rows, all of equal length.
        ctx: The device to allocate on; the host when absent.

    Returns:
        A new rank-2 `Dynamic[dtype, 2]` tensor of shape `(len(rows), cols)`.

    Raises:
        If `rows` is ragged, or if allocating/copying fails.
    """
    var m = len(rows)
    var n = len(rows[0]) if m > 0 else 0
    for i in range(1, m):
        if len(rows[i]) != n:
            raise Error(
                "numax.asarray: ragged 2-D input (row ",
                i,
                " has length ",
                len(rows[i]),
                ", expected ",
                n,
                ")",
            )
    var flat = List[Scalar[dtype]](capacity=m * n)
    for i in range(m):
        for j in range(n):
            flat.append(rows[i][j])
    var result = Dynamic[dtype, 2](
        row_major(_dyn_shape[2](m, n)), _context(ctx)
    )
    result.copy_from_host(flat)
    return result^


def _same_order[
    T: TensorLike, L: TensorLayout
](a: T, layout: L) raises -> Tensor[T.dtype, L]:
    """`a`'s elements, in row-major order, as a new tensor laid out as
    `layout` on `a`'s device: the whole of `reshape`, `ravel`, `squeeze`,
    `expand_dims`, the `atleast_*` family and `copy`.

    On a device, a contiguous `a` is one device-to-device `enqueue_copy`.
    That is a driver call rather than a compiled kernel, so it follows
    `a`'s residency at run time and needs no `gpu` parameter; before it,
    each of these downloaded the tensor and uploaded it again. A strided
    device view -- a box sliced out of a larger tensor -- is gathered
    through its strides in one launch. On the host the elements go through
    `to_host`, which reads a strided view in its own row-major order.
    """
    if layout.size() != a.size():
        raise Error(
            "Tensor: cannot lay out ", a.size(), " elements as ", layout.size()
        )
    var ctx = a.context()
    if a.on_host():
        return Tensor[T.dtype, L](layout, a.to_host(), ctx)
    var result = Tensor[T.dtype, L]._uninitialized(ctx, layout)
    comptime rank = T.LayoutType.rank
    var shape = IndexList[rank]()
    var strides = IndexList[rank]()
    var contiguous = True
    var expected = 1
    for k in range(rank):
        var d = rank - 1 - k
        shape[d] = a.dim_at(d)
        strides[d] = a.stride_at(d)
        if a.dim_at(d) > 1 and a.stride_at(d) != expected:
            contiguous = False
        expected *= a.dim_at(d)
    if not contiguous:
        # A strided device view -- a box sliced out of a larger tensor --
        # gathered through its strides in one launch, one lane per element.
        # Not at `float64`, which Metal cannot compile and numax cannot ask
        # about without naming an architecture; there it raises as before.
        comptime if _HAS_AUTO_GPU and T.dtype != DType.float64:
            var src = a.tile().unsafe_ptr()
            var dst = result._buffer.unsafe_ptr()
            var total = a.size()

            @always_inline
            def gather[
                width: Int, alignment: Int = 1
            ](coord: Coord) {var src, var dst, var shape, var strides}:
                var f = coord_to_index_list(coord)[0]
                var rem = f
                var at = 0
                comptime for k in range(rank):
                    comptime d = rank - 1 - k
                    at += (rem % shape[d]) * strides[d]
                    rem //= shape[d]
                dst[unsafe_offset=f] = src[unsafe_offset=at]

            elementwise[simd_width=1, target="gpu"](gather, Coord(total), ctx)
            ctx.synchronize()
            return result^
        _require_contiguous(a)
    var source = DeviceBuffer[T.dtype](
        ctx,
        a.tile().unsafe_ptr().unsafe_mut_cast[True](),
        a.size(),
        owning=False,
    )
    ctx.enqueue_copy(result._buffer, source)
    ctx.synchronize()
    return result^


def _vec[
    dtype: DType
](count: Int, ctx: DeviceContext) raises -> Dynamic[dtype, 1]:
    """A zero-filled rank-1 run-time-shaped tensor of `count` elements."""
    return Dynamic[dtype, 1](row_major(_dyn_shape[1](count)), ctx)


def _as_vector[T: TensorLike](x: T) raises -> Dynamic[T.dtype, 1]:
    """`x`'s elements as a rank-1 run-time-shaped tensor on its device, the
    shape `take` can prove its axis against from inside a generic method."""
    return _same_order(x, row_major(_dyn_shape[1](x.size())))


def _as_rows[
    T: TensorLike
](a: T) raises -> Dynamic[T.dtype, 2] where T.LayoutType.rank == 2:
    """`a` as a rank-2 run-time-shaped tensor on its device."""
    return _same_order(a, row_major(_dyn_shape[2](a.dim_at(0), a.dim_at(1))))


def _as_float64[dtype: DType](values: List[Scalar[dtype]]) -> List[Float64]:
    """`values` widened to `Float64`, for a host fallback."""
    var out = List[Float64](capacity=len(values))
    for i in range(len(values)):
        out.append(Float64(values[i]))
    return out^


def _axis_gather[
    T: TensorLike, L: TensorLayout, //, kind: StaticString
](a: T, layout: L, axis: Int, arg: Int) raises -> Tensor[T.dtype, L]:
    """A device gather along one axis: the result laid out as `layout`,
    each element read from `a` at the same position on every other axis.

    The axis splits both tensors into `(outer, length, inner)`, and `kind`
    says which source position along it a result position `t` reads:
    `"roll"` reads `t - arg` cyclically, `"flip"` reads `length - 1 - t`,
    `"repeat"` reads `t // arg`, `"offset"` reads `t + arg` (a window, for
    `split` and `slice`), `"stride"` reads `t * arg` (every `arg`-th, for
    `decimate`) and `"tile"` reads `t % length`. One
    `elementwise` launch over the result, one thread per element, and the
    device path of `roll`, `flip`, `repeat`, `tile`, `split`,
    `array_split` and `slice`; their host paths are unchanged. `a` must be contiguous and on a GPU context.
    """
    var ctx = a.context()
    var src_len = a.dim_at(axis)
    var outer = 1
    for d in range(axis):
        outer *= a.dim_at(d)
    var inner = 1
    for d in range(axis + 1, T.rank):
        inner *= a.dim_at(d)
    var result = Tensor[T.dtype, L]._uninitialized(ctx, layout)
    var total = layout.size()
    if total == 0:
        return result^
    var dst_len = total // (outer * inner)
    var src = _flat_unchecked(a)
    var dst = _flat_out(result)

    @always_inline
    def body[
        width: Int, alignment: Int = 1
    ](coord: Coord) {
        var src, var dst, var src_len, var dst_len, var inner, var arg
    }:
        var f = coord_to_index_list(coord)[0]
        var i = f % inner
        var t = (f // inner) % dst_len
        var o = f // (inner * dst_len)
        var k: Int
        comptime if kind == "roll":
            k = ((t - arg) % src_len + src_len) % src_len
        elif kind == "flip":
            k = src_len - 1 - t
        elif kind == "repeat":
            k = t // arg
        elif kind == "offset":
            k = t + arg
        elif kind == "stride":
            k = t * arg
        else:
            k = t % src_len
        dst.store[1](coord, src[Coord((o * src_len + k) * inner + i)])

    elementwise[simd_width=1, target="gpu"](body, Coord(total), ctx)
    ctx.synchronize()
    return result^


def _join2[
    A: TensorLike, B: TensorLike, L: TensorLayout, //
](
    a: A, b: B, layout: L, outer: Int, a_len: Int, b_len: Int, inner: Int
) raises -> Tensor[A.dtype, L] where (A.dtype == B.dtype):
    """`a` then `b` along one axis, on the device: the result split as
    `(outer, a_len + b_len, inner)`, positions below `a_len` read from `a`
    and the rest from `b`. The device path of `concatenate`, and of `stack`
    with both lengths `1`. Both inputs contiguous and on a GPU context.
    """
    _require_contiguous(a)
    _require_contiguous(b)
    var ctx = a.context()
    var result = Tensor[A.dtype, L]._uninitialized(ctx, layout)
    var total = layout.size()
    if total == 0:
        return result^
    var joined = a_len + b_len
    var ap = a.tile().unsafe_ptr()
    var bp = b.tile().unsafe_ptr().unsafe_bitcast[Scalar[A.dtype]]()
    var dst = _flat_out(result)

    @always_inline
    def body[
        width: Int, alignment: Int = 1
    ](coord: Coord) {
        var ap, var bp, var dst, var joined, var a_len, var b_len, var inner
    }:
        var f = coord_to_index_list(coord)[0]
        var i = f % inner
        var t = (f // inner) % joined
        var o = f // (inner * joined)
        if t < a_len:
            dst.store[1](coord, ap[unsafe_offset=(o * a_len + t) * inner + i])
        else:
            dst.store[1](
                coord, bp[unsafe_offset=(o * b_len + t - a_len) * inner + i]
            )

    elementwise[simd_width=1, target="gpu"](body, Coord(total), ctx)
    ctx.synchronize()
    return result^


def _flat_map[
    T: TensorLike, L: TensorLayout, //, kind: StaticString
](a: T, layout: L, arg: Int) raises -> Tensor[T.dtype, L]:
    """A device map from `a`'s flat elements to a result laid out as
    `layout`, for the routines whose index rule is not an axis gather.

    Per result element `f`: `"diag"` writes `a[f // arg]` on the diagonal
    of an `arg x arg` matrix and `0` off it; `"diagonal"` reads
    `a[f * (arg + 1)]`; `"vander"` writes `a[r] ** (arg - 1 - c)` at row
    `r`, column `c` of an `arg`-column matrix, the power built by repeated
    multiplication as the host walk does. `"rot1"`, `"rot2"` and `"rot3"`
    are `rot90` by that many quarter turns of an `arg`-column matrix. One
    `elementwise` launch; `a` contiguous and on a GPU context.
    """
    var ctx = a.context()
    var result = Tensor[T.dtype, L]._uninitialized(ctx, layout)
    var total = layout.size()
    if total == 0:
        return result^
    var src = _flat_unchecked(a)
    var dst = _flat_out(result)
    var n_in = a.size()

    @always_inline
    def body[
        width: Int, alignment: Int = 1
    ](coord: Coord) {var src, var dst, var arg, var n_in}:
        var f = coord_to_index_list(coord)[0]
        var value = Scalar[T.dtype](0)
        var rows = n_in // arg
        comptime if kind == "rot1":
            value = src[Coord((f % rows) * arg + arg - 1 - f // rows)][0]
        elif kind == "rot2":
            value = src[Coord(n_in - 1 - f)][0]
        elif kind == "rot3":
            value = src[Coord((rows - 1 - f % rows) * arg + f // rows)][0]
        elif kind == "diag":
            if f // arg == f % arg:
                value = src[Coord(f // arg)][0]
        elif kind == "diagonal":
            value = src[Coord(f * (arg + 1))][0]
        else:
            var x = src[Coord(f // arg)][0]
            value = Scalar[T.dtype](1)
            for _ in range(arg - 1 - f % arg):
                value = value * x
        dst.store[1](coord, value)

    elementwise[simd_width=1, target="gpu"](body, Coord(total), ctx)
    ctx.synchronize()
    return result^


def _broadcast_gather[
    rank: Int, T: TensorLike
](a: T, extents: List[Int], strides: List[Int]) raises -> Dynamic[
    T.dtype, rank
]:
    """`broadcast_to`'s device path: one thread per result element, which
    reads `a` at the stretched `strides` (zero on a broadcast axis). The
    strides are `a`'s own, so a strided view needs no copy first."""
    var ctx = a.context()
    var ext = IndexList[rank]()
    var st = IndexList[rank]()
    var total = 1
    for d in range(rank):
        ext[d] = extents[d]
        st[d] = strides[d]
        total *= extents[d]
    var result = Dynamic[T.dtype, rank]._uninitialized(
        ctx, row_major(_dyn_shape_from[rank](extents))
    )
    if total == 0:
        return result^
    var sp = a.tile().unsafe_ptr()
    var dst = _flat_out(result)

    @always_inline
    def body[
        width: Int, alignment: Int = 1
    ](coord: Coord) {var sp, var dst, var ext, var st}:
        var rem = coord_to_index_list(coord)[0]
        var src = 0
        comptime for k in range(rank):
            comptime d = rank - 1 - k
            src += (rem % ext[d]) * st[d]
            rem //= ext[d]
        dst.store[1](coord, sp[unsafe_offset=src])

    elementwise[simd_width=1, target="gpu"](body, Coord(total), ctx)
    ctx.synchronize()
    return result^


comptime _DEVICE_FILL[dtype: DType] = (
    _HAS_AUTO_GPU and dtype != DType.float64 and dtype != DType.bool
)
"""Whether a factory may fill on the device: a build with an accelerator,
below `float64` (Metal compiles no `double` kernel, and numax names no
architecture to ask) and not at `bool` (whose stores the pinned toolchain
rejects in some kernels). A factory that may, and whose context is a GPU,
fills there instead of uploading a host `List`."""


def _index_fill[
    dtype: DType, L: TensorLayout, //, kind: StaticString
](
    mut result: Tensor[dtype, L],
    a: Float64,
    b: Float64,
    n: Int,
    base: Float64 = 10,
) raises:
    """Fill `result` on its device from each element's flat index `f`:
    `"linear"` is `a + f * b`, `"log"` is `base ** (a + f * b)`, `"eye"` is
    `1` where `f // n == f % n`, and `"tri"` is `1` where `f % n <= f // n`.
    One `elementwise` launch."""
    var total = result.size()
    if total == 0:
        return
    var ctx = result.context()
    var dst = _flat_out(result)
    var lo = Scalar[dtype](a)
    var step = Scalar[dtype](b)
    var power_base = Scalar[dtype](base)

    @always_inline
    def body[
        width: Int, alignment: Int = 1
    ](coord: Coord) {var dst, var lo, var step, var power_base, var n}:
        var f = coord_to_index_list(coord)[0]
        var value: Scalar[dtype]
        comptime if kind == "linear":
            value = lo + Scalar[dtype](f) * step
        elif kind == "log":
            value = power_base ** (lo + Scalar[dtype](f) * step)
        elif kind == "eye":
            value = Scalar[dtype](1) if f // n == f % n else Scalar[dtype](0)
        else:
            value = Scalar[dtype](1) if f % n <= f // n else Scalar[dtype](0)
        dst.store[1](coord, value)

    elementwise[simd_width=1, target="gpu"](body, Coord(total), ctx)
    ctx.synchronize()


def _scan_device[
    T: TensorLike, L: TensorLayout, //, kind: StaticString
](a: T, layout: L, length: Int, inner: Int) raises -> Tensor[T.dtype, L]:
    """An inclusive scan of `a` on the device, laid out as `layout`:
    `"sum"` or `"prod"` along an axis of `length`, elements `inner` apart
    (the flat scan is `inner = 1`, `length = a.size()`).

    Hillis-Steele: `ceil(log2(length))` launches, each adding the element
    `d` places back along the axis for `d = 1, 2, 4, ...`, between two
    buffers. `nn.cumsum` has no device path (`max-feedback.md` 2.6), so
    this is **extend**. `ponytail:` `O(n log n)` work in global memory; a
    blocked scan (per-block scan, scan of the block totals, fix-up) is the
    work-efficient upgrade. `a` contiguous and on a GPU context.
    """
    var ctx = a.context()
    var total = a.size()
    var src = _same_order(a, layout)
    if total == 0 or length <= 1:
        return src^
    var dst = Tensor[T.dtype, L]._uninitialized(ctx, layout)
    var d = 1
    while d < length:
        var sv = _flat_unchecked(src)
        var dv = _flat_out(dst)

        @always_inline
        def step[
            width: Int, alignment: Int = 1
        ](coord: Coord) {var sv, var dv, var d, var length, var inner}:
            var f = coord_to_index_list(coord)[0]
            var t = (f // inner) % length
            var value = sv[coord][0]
            if t >= d:
                comptime if kind == "sum":
                    value = value + sv[Coord(f - d * inner)][0]
                else:
                    value = value * sv[Coord(f - d * inner)][0]
            dv.store[1](coord, value)

        elementwise[simd_width=1, target="gpu"](step, Coord(total), ctx)
        swap(src, dst)
        d *= 2
    ctx.synchronize()
    return src^


def ones[
    dtype: DType, *dims: Int
](ctx: DeviceContext.Optional = DeviceContext.NoneValue) raises -> Static[
    dtype, *dims
]:
    """A new tensor of the given compile-time shape on `ctx`'s device,
    filled with `1`.

    Parameters:
        dtype: The element type.
        dims: The compile-time extents, one per axis.

    Args:
        ctx: The device to allocate on; the host when absent.

    Returns:
        A new one-filled `Static` tensor of shape `dims`.

    Raises:
        If allocating or filling the buffer on the device fails.
    """
    return full[dtype, *dims](1, ctx=ctx)


def ones_dyn[
    dtype: DType, rank: Int
](
    *extents: Int, ctx: DeviceContext.Optional = DeviceContext.NoneValue
) raises -> Dynamic[dtype, rank]:
    """A new one-filled tensor sized by `extents`; see `zeros_dyn`.

    Parameters:
        dtype: The element type.
        rank: The number of axes.

    Args:
        extents: The run-time extents, `rank` of them.
        ctx: The device to allocate on; the host when absent.

    Returns:
        A new one-filled `Dynamic` tensor of shape `extents`.

    Raises:
        If allocating or filling the buffer on the device fails.
    """
    return _filled(zeros_dyn[dtype, rank](*extents, ctx=ctx), 1)


def _filled[
    dtype: DType, LayoutType: TensorLayout
](
    var result: Tensor[dtype, LayoutType], fill_value: Scalar[dtype]
) raises -> Tensor[dtype, LayoutType]:
    """`result` overwritten with `fill_value` on its own device.

    The fill is `enqueue_memset`, so it runs on the device rather than
    staging a host write -- the same reason `zeros` is cheap on both paths.
    It synchronizes on the host only, for the reason the zeroing
    constructor gives.
    """
    var device = result.context()
    device.enqueue_memset(result._buffer, fill_value)
    if result.host_addressable:
        device.synchronize()
    return result^


def full[
    dtype: DType, *dims: Int
](
    fill_value: Scalar[dtype],
    ctx: DeviceContext.Optional = DeviceContext.NoneValue,
) raises -> Static[dtype, *dims]:
    """A new tensor of the given compile-time shape on `ctx`'s device,
    filled with `fill_value`.

    Parameters:
        dtype: The element type.
        dims: The compile-time extents, one per axis.

    Args:
        fill_value: The value every element is set to.
        ctx: The device to allocate on; the host when absent.

    Returns:
        A new `Static` tensor of shape `dims` with every element `fill_value`.

    Raises:
        If allocating or filling the buffer on the device fails.
    """
    return _filled(zeros[dtype, *dims](ctx), fill_value)


def full_dyn[
    dtype: DType, rank: Int
](
    fill_value: Scalar[dtype],
    *extents: Int,
    ctx: DeviceContext.Optional = DeviceContext.NoneValue,
) raises -> Dynamic[dtype, rank]:
    """A new `fill_value`-filled tensor sized by `extents`; see `zeros_dyn`.

    Parameters:
        dtype: The element type.
        rank: The number of axes.

    Args:
        fill_value: The value every element is set to.
        extents: The run-time extents, `rank` of them.
        ctx: The device to allocate on; the host when absent.

    Returns:
        A new `Dynamic` tensor of shape `extents` with every element
        `fill_value`.

    Raises:
        If allocating or filling the buffer on the device fails.
    """
    return _filled(zeros_dyn[dtype, rank](*extents, ctx=ctx), fill_value)


def empty[
    dtype: DType, *dims: Int
](ctx: DeviceContext.Optional = DeviceContext.NoneValue) raises -> Static[
    dtype, *dims
]:
    """A new tensor of the given compile-time shape, its contents unspecified.

    Unlike NumPy's `empty`, this zero-initializes rather than truly leaving
    the memory uninitialized -- `numax` favors a memory-safe default over
    the small allocation-time saving, matching every other factory function
    here. Callers that write every element before reading (the usual reason
    to reach for `empty` at all) pay nothing extra in practice.

    Parameters:
        dtype: The element type.
        dims: The compile-time extents, one per axis.

    Args:
        ctx: The device to allocate on; the host when absent.

    Returns:
        A new `Static` tensor of shape `dims`, zero-initialized.

    Raises:
        If allocating or filling the buffer on the device fails.
    """
    return Static[dtype, *dims](_context(ctx))


def empty_dyn[
    dtype: DType, rank: Int
](
    *extents: Int, ctx: DeviceContext.Optional = DeviceContext.NoneValue
) raises -> Dynamic[dtype, rank]:
    """A new tensor sized by `extents`; see `empty` for why this
    zero-initializes rather than leaving memory uninitialized.

    Parameters:
        dtype: The element type.
        rank: The number of axes.

    Args:
        extents: The run-time extents, `rank` of them.
        ctx: The device to allocate on; the host when absent.

    Returns:
        A new `Dynamic` tensor of shape `extents`, zero-initialized.

    Raises:
        If allocating or filling the buffer on the device fails.
    """
    return zeros_dyn[dtype, rank](*extents, ctx=ctx)


def eye[
    n: Int, dtype: DType = DType.float64
](ctx: DeviceContext.Optional = DeviceContext.NoneValue) raises -> Static[
    dtype, n, n
]:
    """The `n`x`n` identity matrix.

    Parameters:
        n: The number of rows and columns.
        dtype: The element type; `float64` by default.

    Args:
        ctx: The device to allocate on; the host when absent, and a GPU context
            fills on the device.

    Returns:
        A new `n x n` tensor with ones on the main diagonal and zeros elsewhere.

    Raises:
        If allocating or filling the buffer on the device fails.
    """
    comptime if _DEVICE_FILL[dtype]:
        var device = _context(ctx)
        if device.api() != "cpu":
            var result = Static[dtype, n, n]._uninitialized(device)
            _index_fill["eye"](result, 0, 0, n)
            return result^
    var values = List[Scalar[dtype]](length=n * n, fill=0)
    for i in range(n):
        values[i * n + i] = 1
    return Static[dtype, n, n](values^, _context(ctx))


def zeros[T: FloatLike, n: Int]() -> Array[T, n]:
    """`n` zeros as an `Array`, the storage `numax.linalg` and
    `numax.fft` take.

    The conformer-shaped sibling of the tensor factory above. Those return
    a `Tensor`, which the algorithm layer cannot take: a kernel that has to
    run inside a GPU thread or differentiate at `Dual` needs registers and
    a compile-time count, which is what `Array[T, n]` is. Without these,
    building an identity to solve against read
    `to_array[P](eye[3]())` -- a tensor built and immediately copied.

    A matrix is `n*n` elements row-major, so `zeros[P, 3 * 3]()` is a 3x3.

    Parameters:
        T: The `FloatLike` conformer of each element.
        n: The element count.

    Returns:
        An `Array[T, n]` of zeros.
    """
    return Array[T, n](fill=T.constant(0.0))


def ones[T: FloatLike, n: Int]() -> Array[T, n]:
    """`n` ones as an `Array`. See `zeros` above for why this sits beside
    the tensor factory of the same name.

    Parameters:
        T: The `FloatLike` conformer of each element.
        n: The element count.

    Returns:
        An `Array[T, n]` of ones.
    """
    return Array[T, n](fill=T.one())


def full[T: FloatLike, n: Int](fill_value: Float64) -> Array[T, n]:
    """`n` copies of `fill_value` as an `Array`. See `zeros` above.

    Parameters:
        T: The `FloatLike` conformer of each element.
        n: The element count.

    Args:
        fill_value: The value every element is built from, via `T.constant`.

    Returns:
        An `Array[T, n]` with every element `fill_value`.
    """
    return Array[T, n](fill=T.constant(fill_value))


def eye[T: FloatLike, n: Int]() -> Array[T, n * n]:
    """The `n`x`n` identity as an `Array`, row-major.

    `eye[P, 3]()` is what `numax.linalg.solve`, `cholesky` and `inverse`
    take directly, where the tensor `eye[3]()` needs a `to_array` first.

    Parameters:
        T: The `FloatLike` conformer of each element.
        n: The number of rows and columns.

    Returns:
        An `Array[T, n * n]` holding the `n x n` identity, row-major.
    """
    var values = Array[T, n * n](fill=T.constant(0.0))
    for i in range(n):
        values[i * n + i] = T.one()
    return values^


def linspace[
    num: Int, dtype: DType = DType.float64
](
    start: Float64,
    stop: Float64,
    ctx: DeviceContext.Optional = DeviceContext.NoneValue,
) raises -> Static[dtype, num]:
    """`num` evenly spaced values from `start` to `stop`, inclusive of both.

    Matches `numpy.linspace`'s default `endpoint=True`. `num == 1` returns
    `[start]`, avoiding a division by zero in the step computation.

    The count comes first and `dtype` defaults to `float64`, so the common
    call is `linspace[5](0, 1)` and the dtype is named only when it is not
    the default: `linspace[5, f32](0, 1)`. The endpoints are `Float64`
    rather than `Scalar[dtype]` deliberately -- taking them at the tensor's
    own dtype would let `linspace[5](0, 1)` *infer* an integer dtype from
    the literals and hand back an integer tensor, since inference outranks
    a default. Every factory below is shaped the same way for the same
    reason.

    Parameters:
        num: The number of values.
        dtype: The element type; `float64` by default.

    Args:
        start: The first value.
        stop: The last value, included.
        ctx: The device to allocate on; the host when absent, and a GPU context
            fills on the device.

    Returns:
        A new rank-1 tensor of `num` evenly spaced values.

    Raises:
        If allocating or filling the buffer on the device fails.
    """
    comptime if _DEVICE_FILL[dtype] and num > 1:
        var device = _context(ctx)
        if device.api() != "cpu":
            var result = Static[dtype, num]._uninitialized(device)
            _index_fill["linear"](
                result, start, (stop - start) / Float64(num - 1), 0
            )
            return result^
    var lo = Scalar[dtype](start)
    var values = List[Scalar[dtype]](capacity=num)
    comptime if num == 1:
        values.append(lo)
    else:
        var step = (Scalar[dtype](stop) - lo) / Scalar[dtype](num - 1)
        for i in range(num):
            values.append(lo + Scalar[dtype](i) * step)
    return Static[dtype, num](values^, _context(ctx))


def logspace[
    num: Int, dtype: DType = DType.float64
](
    start: Float64,
    stop: Float64,
    base: Float64 = 10,
    ctx: DeviceContext.Optional = DeviceContext.NoneValue,
) raises -> Static[dtype, num]:
    """`num` values evenly spaced on a log scale: `base**x` for `x` in
    `linspace(start, stop, num)`. Matches `numpy.logspace`'s defaults.

    Count first, `dtype` defaulted -- see `linspace` for why the arguments
    are `Float64`.

    Parameters:
        num: The number of values.
        dtype: The element type; `float64` by default.

    Args:
        start: The exponent of the first value.
        stop: The exponent of the last value, included.
        base: The base the exponents apply to; `10` by default.
        ctx: The device to allocate on; the host when absent, and a GPU context
            fills on the device.

    Returns:
        A new rank-1 tensor of `base ** x` for `num` evenly spaced exponents
        `x`.

    Raises:
        If allocating or filling the buffer on the device fails.
    """
    comptime if _DEVICE_FILL[dtype] and num > 1:
        var device = _context(ctx)
        if device.api() != "cpu":
            var result = Static[dtype, num]._uninitialized(device)
            _index_fill["log"](
                result, start, (stop - start) / Float64(num - 1), 0, base
            )
            return result^
    var lo = Scalar[dtype](start)
    var b = Scalar[dtype](base)
    var values = List[Scalar[dtype]](capacity=num)
    comptime if num == 1:
        values.append(b**lo)
    else:
        var step = (Scalar[dtype](stop) - lo) / Scalar[dtype](num - 1)
        for i in range(num):
            values.append(b ** (lo + Scalar[dtype](i) * step))
    return Static[dtype, num](values^, _context(ctx))


def arange_n[
    num: Int, dtype: DType = DType.float64
](
    start: Float64 = 0,
    step: Float64 = 1,
    ctx: DeviceContext.Optional = DeviceContext.NoneValue,
) raises -> Static[dtype, num]:
    """`num` values starting at `start`, spaced by `step`.

    The compile-time-count form: `arange_n[5]()` is `numpy.arange(5)` with
    the length in the type, so the result is a `Static` and reaches
    `map[gpu=True]`. `arange(start, stop, step)` is NumPy's spelling, whose
    length is a run-time fact and whose result is therefore `Dynamic`.
    `numax.core.tensor.linspace` is the one to reach for when the endpoints
    are what matter.

    Parameters:
        num: The number of values.
        dtype: The element type; `float64` by default.

    Args:
        start: The first value; `0` by default.
        step: The spacing between consecutive values; `1` by default.
        ctx: The device to allocate on; the host when absent, and a GPU context
            fills on the device.

    Returns:
        A new rank-1 `Static` tensor of the `num` values `start + i * step`.

    Raises:
        If allocating or filling the buffer on the device fails.
    """
    comptime if _DEVICE_FILL[dtype]:
        var device = _context(ctx)
        if device.api() != "cpu":
            var result = Static[dtype, num]._uninitialized(device)
            _index_fill["linear"](result, start, step, 0)
            return result^
    var first = Scalar[dtype](start)
    var by = Scalar[dtype](step)
    var values = List[Scalar[dtype]](capacity=num)
    for i in range(num):
        values.append(first + Scalar[dtype](i) * by)
    return Static[dtype, num](values^, _context(ctx))


def arange[
    dtype: DType = DType.float64
](
    start: Float64,
    stop: Float64,
    step: Float64 = 1,
    ctx: DeviceContext.Optional = DeviceContext.NoneValue,
) raises -> Dynamic[dtype, 1]:
    """Values from `start` up to but not including `stop`, spaced by
    `step`. `numpy.arange(start, stop, step)`.

    The length is `ceil((stop - start) / step)`, which depends on the
    arguments' values, so the result is `Dynamic`; `arange_n[num]` puts the
    count in the type instead. An empty range gives an empty tensor, as in
    NumPy, and a zero `step` raises.

    Parameters:
        dtype: The element type; `float64` by default.

    Args:
        start: The first value.
        stop: The end of the range, excluded.
        step: The spacing; `1` by default, and must be nonzero.
        ctx: The device to allocate on; the host when absent, and a GPU context
            fills on the device.

    Returns:
        A new rank-1 `Dynamic` tensor of `ceil((stop - start) / step)` values,
        empty when that count is not positive.

    Raises:
        If `step` is zero, or if allocating or filling the buffer fails.
    """
    if step == 0:
        raise Error("arange: step must be nonzero")
    var span = (stop - start) / step
    var n = Int(span)
    if Float64(n) < span:
        n += 1
    n = max(n, 0)
    comptime if _DEVICE_FILL[dtype]:
        var device = _context(ctx)
        if device.api() != "cpu":
            var result = Dynamic[dtype, 1]._uninitialized(
                device, row_major(_dyn_shape[1](n))
            )
            _index_fill["linear"](result, start, step, 0)
            return result^
    var values = List[Scalar[dtype]](capacity=n)
    for i in range(n):
        values.append(Scalar[dtype](start + Float64(i) * step))
    return asarray[dtype](values^, ctx=ctx)


def arange[
    dtype: DType = DType.float64
](
    stop: Float64, ctx: DeviceContext.Optional = DeviceContext.NoneValue
) raises -> Dynamic[dtype, 1]:
    """`0, 1, ..., ceil(stop) - 1`. `numpy.arange(stop)`; see the
    three-argument form.

    Parameters:
        dtype: The element type; `float64` by default.

    Args:
        stop: The end of the range, excluded.
        ctx: The device to allocate on; the host when absent, and a GPU context
            fills on the device.

    Returns:
        A new rank-1 `Dynamic` tensor holding `0, 1, ...` below `stop`.

    Raises:
        If allocating or filling the buffer on the device fails.
    """
    return arange[dtype](0, stop, 1, ctx=ctx)


def zeros_like[T: TensorLike](a: T) raises -> Tensor[T.dtype, T.LayoutType]:
    """A new zero-filled tensor with `a`'s dtype, shape and device.

    Parameters:
        T: The type of the template tensor `a`.

    Args:
        a: The tensor whose dtype, layout and device the result takes.

    Returns:
        A new zero-filled tensor of `a`'s dtype and layout, on `a`'s device.

    Raises:
        If allocating or filling the buffer on the device fails.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    return Tensor[dtype, LayoutType](a.tile().layout, a.context())


def ones_like[T: TensorLike](a: T) raises -> Tensor[T.dtype, T.LayoutType]:
    """A new one-filled tensor with `a`'s dtype, shape and device.

    Parameters:
        T: The type of the template tensor `a`.

    Args:
        a: The tensor whose dtype, layout and device the result takes.

    Returns:
        A new one-filled tensor of `a`'s dtype and layout, on `a`'s device.

    Raises:
        If allocating or filling the buffer on the device fails.
    """
    comptime dtype = T.dtype
    return full_like(a, 1)


def full_like[
    T: TensorLike
](a: T, fill_value: Scalar[T.dtype]) raises -> Tensor[T.dtype, T.LayoutType]:
    """A new `fill_value`-filled tensor with `a`'s dtype, shape and device.

    Parameters:
        T: The type of the template tensor `a`.

    Args:
        a: The tensor whose dtype, layout and device the result takes.
        fill_value: The value every element is set to.

    Returns:
        A new tensor of `a`'s dtype and layout with every element `fill_value`,
        on `a`'s device.

    Raises:
        If allocating or filling the buffer on the device fails.
    """
    comptime dtype = T.dtype
    return _filled(zeros_like(a), fill_value)


def empty_like[T: TensorLike](a: T) raises -> Tensor[T.dtype, T.LayoutType]:
    """A new tensor with `a`'s dtype, shape and device; see `empty`'s own
    docstring for why this zero-initializes rather than leaving memory
    uninitialized.

    Parameters:
        T: The type of the template tensor `a`.

    Args:
        a: The tensor whose dtype, layout and device the result takes.

    Returns:
        A new zero-initialized tensor of `a`'s dtype and layout, on `a`'s
        device.

    Raises:
        If allocating or filling the buffer on the device fails.
    """
    comptime dtype = T.dtype
    return zeros_like(a)


def transpose[
    T: TensorLike,
    gpu: Bool = False,
](a: T) raises -> Static[T.dtype, dim[T, 1], dim[T, 0]] where (
    T.LayoutType.rank == 2 and T.LayoutType.all_dims_known
):
    """An owned-copy transpose of a 2D tensor, on `a`'s own device.

    On the host the permutation is `linalg.transpose` -- MAX's own kernel.
    numax only allocates the destination and names the axis permutation; an
    earlier version here walked the elements one at a time.

    **`gpu=True` does not call MAX**, and this is the one place in numax
    where a `gpu` parameter changes which library does the work.
    `linalg.transpose` takes a `DeviceContext` and accepts device tensors,
    but every path it can reach is a host implementation: its rank-2 tiled
    kernel is disabled upstream (a `TODO` in `transpose.mojo` waiting on
    modular#15947), so a rank-2 call falls through to `transpose_strided`,
    which `unsafe_memcpy`s raw pointers and parallelizes with
    `sync_parallelize`. Handed a CUDA buffer that aborts with
    `enqueue_cpu_range is only supported on CPU DeviceContexts`, and at
    small sizes it takes the serial branch and reads a device pointer from
    the host instead. So the device path here is an
    `max.algorithm.elementwise` gather -- one output element per lane,
    `dst[i, j] = src[j, i]` -- which is a naive transpose rather than a
    shared-memory tiled one, and is what should be replaced by MAX's
    kernel once that kernel runs on a device.

    Takes `a` by borrow: `tile()` follows the binding's mutability, so a
    read-only routine reads through a read-only tile and a temporary is a
    fine argument.

    Distinct from `TileTensor.transpose()`, which returns a zero-copy view
    with every axis reversed over the *same* memory -- this allocates a new
    buffer, for when the result needs its own storage (e.g. to outlive the
    source, or to feed something that wants a plain `Tensor`).

    Parameters:
        T: The type of `a`, a compile-time-shaped matrix.
        gpu: Whether to run the `elementwise` gather on `a`'s device rather than
            MAX's host `linalg.transpose`; `False` by default.

    Args:
        a: The `m x n` matrix to transpose.

    Returns:
        A new `n x m` tensor on `a`'s device.

    Raises:
        If allocation, the transpose kernel or the device synchronization fails.
    """
    comptime dtype = T.dtype
    comptime rows = dim[T, 0]
    comptime cols = dim[T, 1]
    var ctx = a.context()
    var result = Static[T.dtype, cols, rows](ctx)
    var src = a.tile()
    var dst = result.tile()

    comptime if gpu:

        @always_inline
        def step[w: Int, alignment: Int = 1](coord: Coord) {var src, var dst}:
            var i = coord[0]
            var j = coord[1]
            dst[Coord(i, j)] = src[Coord(j, i)]

        elementwise[simd_width=1, target="gpu"](step, Coord(cols, rows), ctx)
        ctx.synchronize()
    else:
        var perms = List[Int]()
        perms.append(1)
        perms.append(0)
        _max_transpose(dst, src, perms.unsafe_ptr())
        ctx.synchronize()
    return result^


def transpose[
    T: TensorLike
](a: T, *axes: Int) raises -> Dynamic[T.dtype, T.LayoutType.rank]:
    """`a` with its axes permuted by `axes`. `numpy.transpose(a, axes)`.

    `axes` is a permutation of `0 .. rank - 1`: the result's axis `d` is
    `a`'s axis `axes[d]`, so `transpose(a, 2, 0, 1)` on a `(2, 3, 4)` gives
    a `(4, 2, 3)`. The permutation is a run-time value, so the result is a
    `Dynamic` -- the rank-2 overload above keeps its extents in the type
    because there the permutation is the only one there is.

    `linalg.transpose` does the work, at any rank, as it does for the
    rank-2 case. **Host only**: the device path the rank-2 overload
    describes -- and the reason it does not use MAX -- applies here too,
    and an `elementwise` gather at a run-time permutation would have to
    address through strides the kernel cannot see.

    Parameters:
        T: The type of `a`.

    Args:
        a: The tensor whose axes are permuted.
        axes: A permutation of `0 .. rank - 1`; the result's axis `d` is `a`'s
            axis `axes[d]`.

    Returns:
        A new `Dynamic` tensor at the permuted extents, on `a`'s device.

    Raises:
        If `axes` is not one entry per axis, names an axis out of range or
        repeats one, or if MAX's kernel fails.
    """
    comptime LayoutType = T.LayoutType
    comptime rank = LayoutType.rank
    if len(axes) != rank:
        raise Error(
            "transpose: ",
            len(axes),
            " axes given for a rank-",
            rank,
            " tensor",
        )

    var order = List[Int](capacity=rank)
    var seen = List[Bool](length=rank, fill=False)
    for d in range(rank):
        var ax = axes[d]
        if ax < 0 or ax >= rank:
            raise Error("transpose: axis ", ax, " is out of range")
        if seen[ax]:
            raise Error("transpose: axis ", ax, " is repeated")
        seen[ax] = True
        order.append(ax)

    return _transpose_by(a, order)


def swapaxes[
    T: TensorLike
](a: T, axis1: Int, axis2: Int) raises -> Dynamic[T.dtype, T.LayoutType.rank]:
    """`a` with `axis1` and `axis2` exchanged. `numpy.swapaxes`.

    The two-axis case of `transpose`, which is what most callers of a
    permutation actually want and which they would otherwise spell as a
    full list with two entries out of order.

    Parameters:
        T: The type of `a`.

    Args:
        a: The tensor whose axes are exchanged.
        axis1: The first axis to exchange; negative counts from the back.
        axis2: The second axis to exchange; negative counts from the back.

    Returns:
        A new `Dynamic` tensor with the two axes exchanged, on `a`'s device.

    Raises:
        If either axis is out of range, or if MAX's kernel fails.
    """
    comptime LayoutType = T.LayoutType
    comptime rank = LayoutType.rank
    var first = axis1 + rank if axis1 < 0 else axis1
    var second = axis2 + rank if axis2 < 0 else axis2
    if first < 0 or first >= rank or second < 0 or second >= rank:
        raise Error("swapaxes: an axis is out of range for rank ", rank)

    var order = List[Int](capacity=rank)
    for d in range(rank):
        order.append(d)
    order[first] = second
    order[second] = first
    return _transpose_by(a, order)


def moveaxis[
    T: TensorLike
](a: T, source: Int, destination: Int) raises -> Dynamic[
    T.dtype, T.LayoutType.rank
]:
    """`a` with axis `source` moved to position `destination`, the rest
    keeping their order. `numpy.moveaxis`.

    Not `swapaxes`: moving axis 0 to position 2 of a rank-3 tensor gives
    the order `(1, 2, 0)`, where swapping them would give `(2, 1, 0)`.

    Parameters:
        T: The type of `a`.

    Args:
        a: The tensor whose axis is moved.
        source: The axis to move; negative counts from the back.
        destination: The position the axis moves to; negative counts from the
            back.

    Returns:
        A new `Dynamic` tensor with the axis moved, on `a`'s device.

    Raises:
        If either axis is out of range, or if MAX's kernel fails.
    """
    comptime LayoutType = T.LayoutType
    comptime rank = LayoutType.rank
    var src = source + rank if source < 0 else source
    var dst = destination + rank if destination < 0 else destination
    if src < 0 or src >= rank or dst < 0 or dst >= rank:
        raise Error("moveaxis: an axis is out of range for rank ", rank)

    var order = List[Int](capacity=rank)
    for d in range(rank):
        if d != src:
            order.append(d)
    order.insert(dst, src)
    return _transpose_by(a, order)


def _transpose_by[
    T: TensorLike
](a: T, order: List[Int]) raises -> Dynamic[T.dtype, T.LayoutType.rank]:
    """`transpose` for a permutation already held in a list, which is what
    `swapaxes` and `moveaxis` build. Same delegation to `linalg.transpose`,
    no validation -- the caller constructed the permutation rather than
    receiving it."""
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    comptime rank = LayoutType.rank
    var out_extents = List[Int](capacity=rank)
    for d in range(rank):
        out_extents.append(a.dim_at(order[d]))

    var ctx = a.context()
    var result = Dynamic[dtype, rank](
        row_major(_dyn_shape_from[rank](out_extents)), ctx
    )
    _max_transpose(result.tile(), a.tile(), order.unsafe_ptr())
    ctx.synchronize()
    return result^


def squeeze[
    T: TensorLike,
](a: T) raises -> Static[T.dtype, dim[T, 1]] where (
    T.LayoutType.rank == 2 and T.LayoutType.all_dims_known and dim[T, 0] == 1
):
    """Drop a size-1 leading axis: `(1, n) -> (n,)`.

    Parameters:
        T: The type of `a`, a compile-time `(1, n)` matrix.

    Args:
        a: The `(1, n)` matrix to squeeze.

    Returns:
        A new rank-1 tensor of length `n` holding `a`'s elements, on `a`'s
        device.

    Raises:
        If copying `a`'s elements fails, as it does for a strided device view at
        `float64`.
    """
    comptime dtype = T.dtype
    comptime n = dim[T, 1]
    return _same_order(a, Static[dtype, n]._static_layout())


def squeeze[
    T: TensorLike,
](a: T) raises -> Static[T.dtype, dim[T, 0]] where (
    T.LayoutType.rank == 2 and T.LayoutType.all_dims_known and dim[T, 1] == 1
):
    """Drop a size-1 trailing axis: `(n, 1) -> (n,)`.

    Parameters:
        T: The type of `a`, a compile-time `(n, 1)` matrix.

    Args:
        a: The `(n, 1)` matrix to squeeze.

    Returns:
        A new rank-1 tensor of length `n` holding `a`'s elements, on `a`'s
        device.

    Raises:
        If copying `a`'s elements fails, as it does for a strided device view at
        `float64`.
    """
    comptime dtype = T.dtype
    comptime n = dim[T, 0]
    return _same_order(a, Static[dtype, n]._static_layout())


def squeeze[
    T: TensorLike, axis: Int
](a: T) raises -> Dynamic[T.dtype, T.LayoutType.rank - 1] where (
    axis >= 0 and axis < T.LayoutType.rank and T.LayoutType.rank > 1
):
    """`a` with the size-1 axis at `axis` dropped. `numpy.squeeze(a, axis=k)`.

    The inverse of `expand_dims`, and the general form of the two fixed
    overloads above -- those keep their extents in the type, which is why
    they stay. Raises if the axis is not of extent 1, as
    `numpy.squeeze(a, axis=k)` does; the no-axis `numpy.squeeze` that drops
    *every* size-1 axis has no counterpart here, since how many it would
    drop is a run-time property and the result rank is part of the type.

    Row-major order is unchanged -- only the shape is.

    Parameters:
        T: The type of `a`.
        axis: The axis to drop, which must have extent 1.

    Args:
        a: The tensor to squeeze.

    Returns:
        A new `Dynamic` tensor of one rank lower holding `a`'s elements in
        row-major order.

    Raises:
        If axis `axis` does not have extent 1, or if the copy fails.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    comptime rank = LayoutType.rank
    if a.dim_at(axis) != 1:
        raise Error(
            "squeeze: axis ",
            axis,
            " has extent ",
            a.dim_at(axis),
            ", not 1",
        )

    var extents = List[Int](capacity=rank - 1)
    for d in range(rank):
        if d != axis:
            extents.append(a.dim_at(d))
    return _same_order(a, row_major(_dyn_shape_from[rank - 1](extents)))


def atleast_1d[
    T: TensorLike
](a: T) raises -> Dynamic[T.dtype, 1] where T.LayoutType.rank == 1:
    """`a` unchanged, as a rank-1 tensor. `numpy.atleast_1d`.

    numax has no rank-0 tensor, so this is the identity at the only rank it
    can receive. It exists so a caller writing shape-agnostic code can
    spell the intent, the way `numpy.atleast_1d` is written before code
    that indexes.

    Parameters:
        T: The type of `a`, a rank-1 tensor.

    Args:
        a: The vector to return.

    Returns:
        A new rank-1 `Dynamic` copy of `a`, on `a`'s device.

    Raises:
        If copying `a`'s elements fails, as it does for a strided device view at
        `float64`.
    """
    return _same_order(a, row_major(_dyn_shape[1](a.size())))


def atleast_2d[
    T: TensorLike
](a: T) raises -> Dynamic[T.dtype, 2] where T.LayoutType.rank == 1:
    """`a` as a `(1, n)` row. `numpy.atleast_2d` at rank 1.

    NumPy promotes a rank-1 array to a *row*, not a column -- which is the
    convention that makes `atleast_2d(v) @ m` the product a caller expects
    and is worth stating, since the opposite choice is equally plausible.
    `expand_dims[axis=1]` is the column.

    Parameters:
        T: The type of `a`, a rank-1 tensor.

    Args:
        a: The vector to promote.

    Returns:
        A new `(1, n)` `Dynamic` copy of `a`, on `a`'s device.

    Raises:
        If copying `a`'s elements fails, as it does for a strided device view at
        `float64`.
    """
    comptime dtype = T.dtype
    var extents = List[Int](capacity=2)
    extents.append(1)
    extents.append(a.size())
    return _same_order(a, row_major(_dyn_shape_from[2](extents)))


def atleast_2d[
    T: TensorLike
](a: T) raises -> Dynamic[T.dtype, T.LayoutType.rank] where (
    T.LayoutType.rank >= 2
):
    """`a` unchanged, at rank 2 or above. `numpy.atleast_2d`.

    Parameters:
        T: The type of `a`, of rank 2 or above.

    Args:
        a: The tensor to return.

    Returns:
        A new `Dynamic` copy of `a` at its own shape, on `a`'s device.

    Raises:
        If copying `a`'s elements fails, as it does for a strided device view at
        `float64`.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    comptime rank = LayoutType.rank
    var extents = List[Int](capacity=rank)
    for d in range(rank):
        extents.append(a.dim_at(d))
    return _same_order(a, row_major(_dyn_shape_from[rank](extents)))


def atleast_3d[
    T: TensorLike
](a: T) raises -> Dynamic[T.dtype, 3] where T.LayoutType.rank == 1:
    """`a` as a `(1, n, 1)`. `numpy.atleast_3d` at rank 1.

    The shape is NumPy's and is worth stating because it is not the one
    either neighbor would suggest: `atleast_2d` promotes a vector to a
    `(1, n)` row, and promoting that row again would give `(1, n, 1)` --
    which is what this does, so the two compose. A `(n, 1, 1)` would be
    the other plausible reading and is not it.

    Parameters:
        T: The type of `a`, a rank-1 tensor.

    Args:
        a: The vector to promote.

    Returns:
        A new `(1, n, 1)` `Dynamic` copy of `a`, on `a`'s device.

    Raises:
        If copying `a`'s elements fails, as it does for a strided device view at
        `float64`.
    """
    comptime dtype = T.dtype
    var extents = List[Int](capacity=3)
    extents.append(1)
    extents.append(a.size())
    extents.append(1)
    return _same_order(a, row_major(_dyn_shape_from[3](extents)))


def atleast_3d[
    T: TensorLike
](a: T) raises -> Dynamic[T.dtype, 3] where T.LayoutType.rank == 2:
    """`a` as a `(rows, cols, 1)`. `numpy.atleast_3d` at rank 2.

    A trailing axis rather than a leading one, again NumPy's rule: a
    matrix of values becomes a matrix of length-1 pixels, which is the
    convention image code depends on.

    Parameters:
        T: The type of `a`, a rank-2 tensor.

    Args:
        a: The matrix to promote.

    Returns:
        A new `(rows, cols, 1)` `Dynamic` copy of `a`, on `a`'s device.

    Raises:
        If copying `a`'s elements fails, as it does for a strided device view at
        `float64`.
    """
    comptime dtype = T.dtype
    var extents = List[Int](capacity=3)
    extents.append(a.dim_at(0))
    extents.append(a.dim_at(1))
    extents.append(1)
    return _same_order(a, row_major(_dyn_shape_from[3](extents)))


def atleast_3d[
    T: TensorLike
](a: T) raises -> Dynamic[T.dtype, T.LayoutType.rank] where (
    T.LayoutType.rank >= 3
):
    """`a` unchanged, at rank 3 or above. `numpy.atleast_3d`.

    Parameters:
        T: The type of `a`, of rank 3 or above.

    Args:
        a: The tensor to return.

    Returns:
        A new `Dynamic` copy of `a` at its own shape, on `a`'s device.

    Raises:
        If copying `a`'s elements fails, as it does for a strided device view at
        `float64`.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    comptime rank = LayoutType.rank
    var extents = List[Int](capacity=rank)
    for d in range(rank):
        extents.append(a.dim_at(d))
    return _same_order(a, row_major(_dyn_shape_from[rank](extents)))


def stack[
    A: TensorLike,
    B: TensorLike,
    gpu: Bool = False,
](a: A, b: B) raises -> Static[A.dtype, 2, dim[A, 0]] where (
    A.LayoutType.rank == 1
    and A.LayoutType.all_dims_known
    and B.dtype == A.dtype
    and B.LayoutType.rank == 1
    and B.LayoutType.all_dims_known
    and dim[B, 0] == dim[A, 0]
):
    """Stack two same-shaped rank-1 tensors along a new leading axis
    (`axis=0`): `ys[0, :] = a`, `ys[1, :] = b`.

    The `axis`-taking overload below stacks at any position and any rank;
    this one exists for when the result's shape should stay compile-time.
    A variadic `stack(a, b, c)` is still not provided. A variadic pack's length is
    a runtime property, but the result's leading extent is part of its
    type, so the count would have to be passed a second time as a
    parameter (`stack[dtype, n, 3](a, b, c)`) and checked against the pack
    at runtime. Two spellings of the same number is worse than two
    arguments.

    Parameters:
        A: The type of `a`, a compile-time rank-1 tensor.
        B: The type of `b`, of `a`'s dtype and length.
        gpu: Whether to run on the device; `False` by default, and a mismatch
            with the input's residency falls back to the host with a notice.

    Args:
        a: The result's row `0`.
        b: The result's row `1`.

    Returns:
        A new `(2, n)` tensor with `a` above `b`, on `a`'s device.

    Raises:
        If reading or allocating fails, or when a host fallback runs under the
        `"raise"` fallback policy.
    """
    comptime dtype = A.dtype
    comptime n = dim[A, 0]
    if _check_device[A, gpu](a) and _check_device[B, gpu](b):
        comptime if gpu:
            return _join2(
                a,
                b,
                Static[A.dtype, 2, dim[A, 0]]._static_layout(),
                1,
                1,
                1,
                dim[A, 0],
            )
    else:
        _notice[gpu]("stack")
    var a_values = a.to_host()
    var b_values = b.to_host[A.dtype]()
    var values = List[Scalar[dtype]](capacity=2 * n)
    for i in range(n):
        values.append(a_values[i])
    for i in range(n):
        values.append(b_values[i])
    return Static[dtype, 2, n](values^, a.context())


def reshape[
    T: TensorLike,
    rows: Int,
    cols: Int,
](a: T) raises -> Static[T.dtype, rows, cols] where (
    rows * cols == dim[T, 0]
    and T.LayoutType.rank == 1
    and T.LayoutType.all_dims_known
):
    """A rank-2 copy of a rank-1 tensor, in row-major order.

    The `where` clause is the element-count check: a shape that does not
    multiply out to `n` fails to compile rather than producing a tensor
    whose storage is the wrong length.

    Concrete ranks rather than a general `*new_dims` pack, for two reasons.
    A general form would need to pair two variadic packs (`*dims` in, and
    `*new_dims` out) in one signature, which Mojo's pack machinery does not
    expose; and the element-count constraint has to be *provable* to
    `where`, which admits builtin arithmetic like `rows * cols` but not a
    call to an ordinary `def` such as `_product`. `squeeze` above takes the
    same shape for the same kind of reason. `ravel` is the inverse, and the
    two compose into any reshape this module can express.

    Parameters:
        T: The type of `a`, a compile-time rank-1 tensor.
        rows: The result's row count.
        cols: The result's column count; `rows * cols` must be `a`'s length.

    Args:
        a: The vector to reshape.

    Returns:
        A new `rows x cols` tensor holding `a`'s elements in row-major order.

    Raises:
        If copying `a`'s elements fails, as it does for a strided device view at
        `float64`.
    """
    comptime dtype = T.dtype
    comptime n = dim[T, 0]
    return _same_order(a, Static[dtype, rows, cols]._static_layout())


def reshape[
    T: TensorLike,
    d0: Int,
    d1: Int,
    d2: Int,
](a: T) raises -> Static[T.dtype, d0, d1, d2] where (
    d0 * d1 * d2 == dim[T, 0]
    and T.LayoutType.rank == 1
    and T.LayoutType.all_dims_known
):
    """A rank-3 copy of a rank-1 tensor, in row-major order. See the rank-2
    overload above for why the ranks are spelled out.

    Parameters:
        T: The type of `a`, a compile-time rank-1 tensor.
        d0: The result's extent on axis `0`.
        d1: The result's extent on axis `1`.
        d2: The result's extent on axis `2`; `d0 * d1 * d2` must be `a`'s
            length.

    Args:
        a: The vector to reshape.

    Returns:
        A new `d0 x d1 x d2` tensor holding `a`'s elements in row-major order.

    Raises:
        If copying `a`'s elements fails, as it does for a strided device view at
        `float64`.
    """
    comptime dtype = T.dtype
    return _same_order(a, Static[dtype, d0, d1, d2]._static_layout())


def reshape_dyn[
    T: TensorLike, rank: Int
](a: T, *extents: Int) raises -> Dynamic[T.dtype, rank]:
    """A copy of `a` at the given shape, in row-major order, at any rank.

    What the comptime `reshape` overloads above cannot do: the target shape
    is a run-time value, so it can be computed -- `reshape_dyn[rank=2](a, n
    // cols, cols)` -- rather than spelled as a literal. It also takes any
    input rank, where those take rank 1.

    The element count is checked here and raises on a mismatch, which is
    the price of a shape the compiler cannot see. Prefer `reshape` when the
    shape is a constant: there the same check is a `where` clause and the
    mismatch is a compile error.

    Parameters:
        T: The type of `a`.
        rank: The result's rank.

    Args:
        a: The tensor to reshape, of any rank.
        extents: The result's extents, `rank` of them, multiplying to
            `a.size()`.

    Returns:
        A new `Dynamic` tensor of shape `extents` holding `a`'s elements in
        row-major order.

    Raises:
        If `extents` does not multiply to `a.size()`, or if the copy fails.
    """
    comptime dtype = T.dtype
    var wanted = 1
    for i in range(rank):
        wanted *= extents[i]
    if wanted != a.size():
        raise Error(
            "reshape_dyn: a shape of ",
            wanted,
            " elements does not fit ",
            a.size(),
        )
    return _same_order(a, row_major(_dyn_shape[rank](*extents)))


def slice[
    T: TensorLike, gpu: Bool = False
](a: T, starts: List[Int], stops: List[Int]) raises -> Dynamic[
    T.dtype, T.LayoutType.rank
]:
    """The sub-box `a[starts[0]:stops[0], starts[1]:stops[1], ...]`.

    Basic slicing, at any rank, with bounds read at run time -- so the
    result's extents are run-time values too, which is why it comes back
    `Dynamic`. Half-open, like NumPy and like Mojo's own ranges.

    This copies into compact storage rather than returning a view. A view
    is expressible -- `TileTensor.slice` produces one, and
    `numax.core.functional.map_strided` walks it -- but it would borrow from a
    tensor this module does not own, and every other result here is owned.
    Reach for the view directly when the copy is the expensive part.

    Bounds are checked, and a `stop` below its `start` raises rather than
    quietly producing an empty axis, since that is far more often a bug
    than an intent.

    Parameters:
        T: The type of `a`.
        gpu: Whether to run on the device; `False` by default, and a mismatch
            with the input's residency falls back to the host with a notice.

    Args:
        a: The tensor to slice.
        starts: The inclusive lower bound on each axis, one per axis.
        stops: The exclusive upper bound on each axis, one per axis.

    Returns:
        A new compact `Dynamic` tensor holding the sub-box, on `a`'s device.

    Raises:
        If a list is not one bound per axis, a bound falls outside its axis or a
        stop is below its start, or when a host fallback runs under the
        `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    comptime rank = LayoutType.rank
    if len(starts) != rank or len(stops) != rank:
        raise Error("slice: expected ", rank, " bounds per side")

    var extents = List[Int](capacity=rank)
    var count = 1
    for d in range(rank):
        if starts[d] < 0 or stops[d] > a.dim_at(d) or stops[d] < starts[d]:
            raise Error(
                "slice: axis ",
                d,
                " bounds [",
                starts[d],
                ", ",
                stops[d],
                ") do not fit an extent of ",
                a.dim_at(d),
            )
        extents.append(stops[d] - starts[d])
        count *= extents[d]

    if _check_device[T, gpu](a):
        comptime if gpu:
            # One window per axis that is actually cut; the first copy
            # gives every step the same `Dynamic` type.
            var cur_ext = List[Int](capacity=rank)
            for d in range(rank):
                cur_ext.append(a.dim_at(d))
            var cur = _same_order(a, row_major(_dyn_shape_from[rank](cur_ext)))
            for d in range(rank):
                if extents[d] != cur_ext[d]:
                    cur_ext[d] = extents[d]
                    cur = _axis_gather["offset"](
                        cur,
                        row_major(_dyn_shape_from[rank](cur_ext)),
                        d,
                        starts[d],
                    )
            return cur^
    else:
        _notice[gpu]("slice")

    var values = a.to_host()
    var out = List[Scalar[dtype]](capacity=count)
    for flat in range(count):
        # Walk the result in row-major order, converting each coordinate
        # back into a flat index of the source.
        var rem = flat
        var src = 0
        for k in range(rank):
            var d = rank - 1 - k
            var c = rem % extents[d]
            rem //= extents[d]
            src += (starts[d] + c) * a.stride_at(d)
        out.append(values[src])

    var result = Dynamic[dtype, rank](
        row_major(_dyn_shape_from[rank](extents)), a.context()
    )
    result.copy_from_host(out)
    return result^


def concatenate_dyn[
    A: TensorLike,
    B: TensorLike,
    gpu: Bool = False,
](a: A, b: B) raises -> Dynamic[A.dtype, 1] where A.dtype == B.dtype:
    """Join two tensors end to end as one flat tensor.

    The run-time-shaped `concatenate`: the two inputs need not have the
    same layout type, and the result's length is their combined size rather
    than a sum the compiler has to see. Reach for `concatenate` when both
    lengths are constants and the result's should be too.

    Parameters:
        A: The type of `a`, of any shape.
        B: The type of `b`, of `a`'s dtype and any shape.
        gpu: Whether to run on the device; `False` by default, and a mismatch
            with the input's residency falls back to the host with a notice.

    Args:
        a: The tensor whose elements come first, in row-major order.
        b: The tensor whose elements follow, in row-major order.

    Returns:
        A new rank-1 `Dynamic` tensor of length `a.size() + b.size()`, on `a`'s
        device.

    Raises:
        If reading or allocating fails, or when a host fallback runs under the
        `"raise"` fallback policy.
    """
    if _check_device[A, gpu](a) and _check_device[B, gpu](b):
        comptime if gpu:
            return _join2(
                a,
                b,
                row_major(_dyn_shape[1](a.size() + b.size())),
                1,
                a.size(),
                b.size(),
                1,
            )
    else:
        _notice[gpu]("concatenate_dyn")
    var values = a.to_host()
    var b_values = b.to_host[A.dtype]()
    for i in range(len(b_values)):
        values.append(b_values[i])
    return asarray(values^, a.context())


def split_dyn[
    T: TensorLike,
    gpu: Bool = False,
](a: T, at: Int) raises -> Tuple[Dynamic[T.dtype, 1], Dynamic[T.dtype, 1]]:
    """Cut a tensor in two at a run-time index: elements `[0, at)` and
    `[at, size())`, both flat. The inverse of `concatenate_dyn`.

    `split` needs `at` as a parameter because both output lengths are part
    of their types; here they are not, so the cut point is an ordinary
    argument and can be computed.

    Parameters:
        T: The type of `a`.
        gpu: Whether to run on the device; `False` by default, and a mismatch
            with the input's residency falls back to the host with a notice.

    Args:
        a: The tensor to cut, read flat.
        at: The flat index to cut at, in `[0, a.size()]`.

    Returns:
        The elements `[0, at)` and `[at, size())` as two rank-1 `Dynamic`
        tensors on `a`'s device.

    Raises:
        If `at` is out of range, or when a host fallback runs under the
        `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    var n = a.size()
    if at < 0 or at > n:
        raise Error(
            "split_dyn: cannot cut at ", at, " in a tensor of ", n, " elements"
        )
    if _check_device[T, gpu](a):
        comptime if gpu:
            var flat = _same_order(a, row_major(_dyn_shape[1](n)))
            return (
                _axis_gather["offset"](
                    flat, row_major(_dyn_shape[1](at)), 0, 0
                ),
                _axis_gather["offset"](
                    flat, row_major(_dyn_shape[1](n - at)), 0, at
                ),
            )
    else:
        _notice[gpu]("split_dyn")
    var values = a.to_host()
    var head = List[Scalar[dtype]](capacity=at)
    for i in range(at):
        head.append(values[i])
    var tail = List[Scalar[dtype]](capacity=n - at)
    for i in range(at, n):
        tail.append(values[i])
    var ctx = a.context()
    return (asarray(head^, ctx), asarray(tail^, ctx))


def stack_dyn[
    A: TensorLike,
    B: TensorLike,
    gpu: Bool = False,
](a: A, b: B) raises -> Dynamic[A.dtype, 2] where A.dtype == B.dtype:
    """Stack two same-length tensors along a new leading axis, flattening
    each: `(2, size)`.

    The run-time-shaped `stack`. Where `stack` needs both inputs to be rank
    1 with the same extent in their types, this takes any two layouts and
    checks the lengths agree at run time.

    Parameters:
        A: The type of `a`, of any shape.
        B: The type of `b`, of `a`'s dtype and any shape.
        gpu: Whether to run on the device; `False` by default, and a mismatch
            with the input's residency falls back to the host with a notice.

    Args:
        a: The tensor flattened into row `0`.
        b: The tensor flattened into row `1`, of `a`'s size.

    Returns:
        A new `(2, size)` `Dynamic` tensor on `a`'s device.

    Raises:
        If the sizes differ, or when a host fallback runs under the `"raise"`
        fallback policy.
    """
    comptime dtype = A.dtype
    if a.size() != b.size():
        raise Error(
            "stack_dyn: lengths ", a.size(), " and ", b.size(), " differ"
        )
    if _check_device[A, gpu](a) and _check_device[B, gpu](b):
        comptime if gpu:
            return _join2(
                a, b, row_major(_dyn_shape[2](2, a.size())), 1, 1, 1, a.size()
            )
    else:
        _notice[gpu]("stack_dyn")
    var values = a.to_host()
    var b_values = b.to_host[A.dtype]()
    for i in range(len(b_values)):
        values.append(b_values[i])
    var result = Dynamic[dtype, 2](
        row_major(_dyn_shape[2](2, a.size())), a.context()
    )
    result.copy_from_host(values)
    return result^


def _extents_of[T: TensorLike](a: T) -> List[Int]:
    """`a`'s extents, axis by axis, as a rank-generic list."""
    comptime LayoutType = T.LayoutType
    var out = List[Int](capacity=LayoutType.rank)
    comptime for d in range(LayoutType.rank):
        out.append(a.dim_at(d))
    return out^


def _strides_of[T: TensorLike](a: T) -> List[Int]:
    """`a`'s strides, axis by axis, as a rank-generic list."""
    comptime LayoutType = T.LayoutType
    var out = List[Int](capacity=LayoutType.rank)
    comptime for d in range(LayoutType.rank):
        out.append(a.stride_at(d))
    return out^


def broadcast_shapes(a: List[Int], b: List[Int]) raises -> List[Int]:
    """The shape two shapes broadcast to. `numpy.broadcast_shapes`.

    NumPy's rule, right-aligned: a missing leading axis counts as extent 1,
    an axis of extent 1 stretches to the other, two equal axes pass through,
    and anything else raises. This is the one place the rule is written
    down; `broadcast_to` and every broadcasting binary op read it from here
    rather than restating it.

    Args:
        a: The first shape, one extent per axis.
        b: The second shape, one extent per axis.

    Returns:
        The broadcast shape, at the rank of the longer input.

    Raises:
        If an aligned pair of extents differs and neither is 1.
    """
    var ra = len(a)
    var rb = len(b)
    var rank = ra if ra > rb else rb
    var out = List[Int](length=rank, fill=1)
    for k in range(rank):
        var da = a[ra - 1 - k] if k < ra else 1
        var db = b[rb - 1 - k] if k < rb else 1
        if da != db and da != 1 and db != 1:
            raise Error(
                "broadcast_shapes: axis ",
                rank - 1 - k,
                " of extents ",
                da,
                " and ",
                db,
                " do not broadcast",
            )
        out[rank - 1 - k] = db if da == 1 else da
    return out^


def _stretch_strides(
    extents: List[Int], strides: List[Int], rank: Int
) -> List[Int]:
    """`strides` re-expressed against a rank-`rank` broadcast result.

    A stretched axis gets stride 0, so reading through these visits the same
    element for every position along it -- which is what makes the walk over
    a broadcast pair a copy-free index computation rather than a
    materialized operand.
    """
    var r = len(extents)
    var out = List[Int](length=rank, fill=0)
    for k in range(r):
        if extents[r - 1 - k] != 1:
            out[rank - 1 - k] = strides[r - 1 - k]
    return out^


def broadcast_to[
    T: TensorLike,
    rank: Int,
    gpu: Bool = False,
](a: T, *extents: Int) raises -> Dynamic[T.dtype, rank]:
    """`a` stretched to the given shape, following NumPy's rules.

    Shapes are aligned from the right; an axis of extent 1 repeats to fill
    the target, an axis matching the target passes through, and any other
    mismatch raises. Missing leading axes are treated as extent 1, so a
    `(3,)` broadcasts to `(2, 3)`.

    This materializes rather than returning a stride-0 view: MAX has no
    `broadcast_to`, and a view would borrow from a tensor this module does
    not own, the same reason `slice` copies. `numax.core.functional`'s
    `broadcast_op_axis` is the route that avoids the copy where the
    broadcast only exists to be consumed by an elementwise op.

    Parameters:
        T: The type of `a`.
        rank: The target rank, at least `a`'s own.
        gpu: Whether to run on the device; `False` by default, and a mismatch
            with the input's residency falls back to the host with a notice.

    Args:
        a: The tensor to broadcast.
        extents: The target shape, `rank` extents.

    Returns:
        A new `Dynamic` tensor of shape `extents` holding `a` broadcast, on
        `a`'s device.

    Raises:
        If `rank` is below `a`'s rank, an extent is negative or an axis does not
        stretch to its target, or when a host fallback runs under the `"raise"`
        fallback policy.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    comptime src_rank = LayoutType.rank
    if rank < src_rank:
        raise Error(
            "broadcast_to: cannot drop axes, ",
            src_rank,
            " does not fit rank ",
            rank,
        )

    var target = List[Int](capacity=rank)
    var count = 1
    for d in range(rank):
        if extents[d] < 0:
            raise Error("broadcast_to: axis ", d, " has a negative extent")
        target.append(extents[d])
        count *= extents[d]

    # Reject anything `broadcast_shapes` would reject, with the target's own
    # extents as the other operand, so the rule lives in one place.
    var src_extents = _extents_of(a)
    var agreed = broadcast_shapes(src_extents, target)
    for d in range(rank):
        if agreed[d] != target[d]:
            raise Error(
                "broadcast_to: axis ",
                d,
                " of extent ",
                agreed[d],
                " does not stretch to ",
                target[d],
            )

    var src_strides = _stretch_strides(src_extents, _strides_of(a), rank)
    if _check_device[T, gpu](a):
        comptime if gpu:
            return _broadcast_gather[rank](a, target, src_strides)
    else:
        _notice[gpu]("broadcast_to")
    var values = a.to_host()
    var out = List[Scalar[dtype]](capacity=count)
    for flat in range(count):
        var rem = flat
        var src = 0
        for k in range(rank):
            var d = rank - 1 - k
            var c = rem % extents[d]
            rem //= extents[d]
            src += c * src_strides[d]
        out.append(values[src])

    var result = Dynamic[dtype, rank](
        row_major(_dyn_shape[rank](*extents)), a.context()
    )
    result.copy_from_host(out)
    return result^


def ravel[
    T: TensorLike
](a: T) raises -> Static[
    T.dtype, T.LayoutType.static_product
] where T.LayoutType.all_dims_known:
    """A rank-1 copy in row-major order -- the inverse of `reshape`.

    `Tensor` owns its storage and Mojo will not let a field be moved out of
    a value that still has to be destroyed, so this copies rather than
    retypes in place. Every manipulation in this module copies for the same
    reason; `TileTensor.reshape()` is the zero-copy view when the result
    does not need to outlive its source.

    The overload below flattens a tensor whose extents are run-time values.

    Parameters:
        T: The type of `a`, with a compile-time shape.

    Args:
        a: The tensor to flatten.

    Returns:
        A new rank-1 `Static` tensor of `a`'s elements in row-major order.

    Raises:
        If copying `a`'s elements fails, as it does for a strided device view at
        `float64`.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    return _same_order(
        a, Static[dtype, LayoutType.static_product]._static_layout()
    )


def ravel[
    T: TensorLike
](a: T) raises -> Dynamic[T.dtype, 1] where not T.LayoutType.all_dims_known:
    """A rank-1 copy in row-major order, for a run-time shape.

    Same copy as the overload above; the result's length is a run-time
    value because the input's is.

    Parameters:
        T: The type of `a`, with a run-time shape.

    Args:
        a: The tensor to flatten.

    Returns:
        A new rank-1 `Dynamic` tensor of `a`'s elements in row-major order.

    Raises:
        If copying `a`'s elements fails, as it does for a strided device view at
        `float64`.
    """
    return _same_order(a, row_major(_dyn_shape[1](a.size())))


def flatten[
    T: TensorLike
](a: T) raises -> Static[
    T.dtype, T.LayoutType.static_product
] where T.LayoutType.all_dims_known:
    """A rank-1 copy in row-major order. `numpy.flatten`.

    The same call as `ravel`. In NumPy the two differ in exactly one way --
    `ravel` returns a view where it can and `flatten` always copies -- and
    that distinction does not exist here, because `Tensor` owns its storage
    and every manipulation in this module copies. Both names ship so that
    neither reads as missing; `ravel`'s docstring has the reason for the
    copy.

    Parameters:
        T: The type of `a`, with a compile-time shape.

    Args:
        a: The tensor to flatten.

    Returns:
        A new rank-1 `Static` tensor of `a`'s elements in row-major order.

    Raises:
        If copying `a`'s elements fails, as it does for a strided device view at
        `float64`.
    """
    return ravel(a)


def flatten[
    T: TensorLike
](a: T) raises -> Dynamic[T.dtype, 1] where not T.LayoutType.all_dims_known:
    """A rank-1 copy in row-major order, for a run-time shape.
    `numpy.flatten`, and the same call as `ravel`.

    Parameters:
        T: The type of `a`, with a run-time shape.

    Args:
        a: The tensor to flatten.

    Returns:
        A new rank-1 `Dynamic` tensor of `a`'s elements in row-major order.

    Raises:
        If copying `a`'s elements fails, as it does for a strided device view at
        `float64`.
    """
    return ravel(a)


def concatenate[
    A: TensorLike,
    B: TensorLike,
    gpu: Bool = False,
](a: A, b: B) raises -> Static[A.dtype, dim[A, 0] + dim[B, 0]] where (
    A.LayoutType.rank == 1
    and A.LayoutType.all_dims_known
    and B.dtype == A.dtype
    and B.LayoutType.rank == 1
    and B.LayoutType.all_dims_known
):
    """Join two rank-1 tensors end to end: `numpy.concatenate` at `axis=0`.

    Rank-1 with the joined length in the type, since an axis-`k`
    concatenation of arbitrary-rank tensors would need a parameter pack
    built from an existing one with a single extent changed. The
    `axis`-taking overload below does that join at any rank, returning a
    `Dynamic` rather than carrying the sum in the type.

    The element copy stays here rather than routing to `nn.concat`, and the
    reason is specific: `nn.concat` takes its inputs as a `StaticTuple`, so
    every input must share one layout *type* **and** one origin. `[n]` and
    `[m]` are different comptime layout types, and runtime-shaped views over
    the two buffers still carry different origins (`origin_of(a._buffer)` vs
    `origin_of(b.buffer)`), which only an unsafe origin cast erases. Two
    buffers, one memcpy each, is not worth that.

    Parameters:
        A: The type of `a`, a compile-time rank-1 tensor.
        B: The type of `b`, a compile-time rank-1 tensor of `a`'s dtype.
        gpu: Whether to run on the device; `False` by default, and a mismatch
            with the input's residency falls back to the host with a notice.

    Args:
        a: The leading `n` elements.
        b: The trailing `m` elements.

    Returns:
        A new rank-1 `Static` tensor of length `n + m`, on `a`'s device.

    Raises:
        If reading or allocating fails, or when a host fallback runs under the
        `"raise"` fallback policy.
    """
    comptime dtype = A.dtype
    comptime n = dim[A, 0]
    comptime m = dim[B, 0]
    if _check_device[A, gpu](a) and _check_device[B, gpu](b):
        comptime if gpu:
            return _join2(
                a,
                b,
                Static[A.dtype, dim[A, 0] + dim[B, 0]]._static_layout(),
                1,
                dim[A, 0],
                dim[B, 0],
                1,
            )
    else:
        _notice[gpu]("concatenate")
    var a_values = a.to_host()
    var b_values = b.to_host[A.dtype]()
    var values = List[Scalar[dtype]](capacity=n + m)
    for i in range(n):
        values.append(a_values[i])
    for i in range(m):
        values.append(b_values[i])
    return Static[dtype, n + m](values^, a.context())


def split[
    T: TensorLike,
    at: Int,
    gpu: Bool = False,
](a: T) raises -> Tuple[
    Static[T.dtype, at], Static[T.dtype, dim[T, 0] - at]
] where (
    at >= 0
    and at <= dim[T, 0]
    and T.LayoutType.rank == 1
    and T.LayoutType.all_dims_known
):
    """Cut a rank-1 tensor in two at comptime index `at`: elements
    `[0, at)` and `[at, n)`. The inverse of `concatenate`.

    `numpy.split` takes a section count or a list of indices and returns a
    variable-length list; both make the *number* of outputs a runtime value,
    which a comptime-shaped tensor cannot express. One index, two outputs,
    is the part that survives that constraint.

    Parameters:
        T: The type of `a`, a compile-time rank-1 tensor.
        at: The index to cut at, in `[0, n]`.
        gpu: Whether to run on the device; `False` by default, and a mismatch
            with the input's residency falls back to the host with a notice.

    Args:
        a: The vector to cut.

    Returns:
        The elements `[0, at)` and `[at, n)` as two `Static` tensors on `a`'s
        device.

    Raises:
        If reading or allocating fails, or when a host fallback runs under the
        `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime n = dim[T, 0]
    var ctx = a.context()
    if _check_device[T, gpu](a):
        comptime if gpu:
            return (
                _axis_gather["offset"](
                    a, Static[T.dtype, at]._static_layout(), 0, 0
                ),
                _axis_gather["offset"](
                    a, Static[T.dtype, dim[T, 0] - at]._static_layout(), 0, at
                ),
            )
    else:
        _notice[gpu]("split")
    var values = a.to_host()
    var head = List[Scalar[dtype]](capacity=at)
    for i in range(at):
        head.append(values[i])
    var tail = List[Scalar[dtype]](capacity=n - at)
    for i in range(at, n):
        tail.append(values[i])
    return (
        Static[dtype, at](head^, ctx),
        Static[dtype, n - at](tail^, ctx),
    )


def array_split[
    T: TensorLike, axis: Int = 0, gpu: Bool = False
](a: T, sections: Int) raises -> List[
    Dynamic[T.dtype, T.LayoutType.rank]
] where (axis >= 0 and axis < T.LayoutType.rank):
    """`a` cut into `sections` parts along `axis`, as a list.
    `numpy.array_split`.

    The general form `split` cannot express. `split`'s docstring records
    why it takes one index and returns two tensors: a section *count* makes
    the number of outputs a run-time value, and a comptime-shaped tensor
    cannot carry that. A `List[Dynamic[dtype, rank]]` can -- every part has
    the same rank in its type and its extents at run time -- so the count
    is an ordinary argument here.

    The uneven case follows NumPy exactly, which is the whole difference
    between `array_split` and `numpy.split`: with an extent of `n` and
    `sections` parts, the first `n % sections` parts get `n // sections + 1`
    entries and the rest get `n // sections`. `numpy.split` raises on an
    uneven division instead; this never does.

    Parameters:
        T: The type of `a`.
        axis: The axis to cut along; `0` by default.
        gpu: Whether to run on the device; `False` by default, and a mismatch
            with the input's residency falls back to the host with a notice.

    Args:
        a: The tensor to cut.
        sections: The number of parts, at least 1.

    Returns:
        A list of `sections` `Dynamic` tensors, the first `n % sections` of them
        one entry longer along `axis`.

    Raises:
        If `sections` is below 1, or when a host fallback runs under the
        `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    comptime rank = LayoutType.rank
    if sections < 1:
        raise Error("array_split: sections must be at least 1, got ", sections)

    var length = a.dim_at(axis)
    var outer = 1
    for d in range(axis):
        outer *= a.dim_at(d)
    var inner = 1
    for d in range(axis + 1, rank):
        inner *= a.dim_at(d)

    var base = length // sections
    var remainder = length % sections

    if _check_device[T, gpu](a):
        comptime if gpu:
            var pieces = List[Dynamic[dtype, rank]](capacity=sections)
            var first = 0
            for s in range(sections):
                var take = base + 1 if s < remainder else base
                var piece_ext = List[Int](capacity=rank)
                for d in range(rank):
                    piece_ext.append(take if d == axis else a.dim_at(d))
                pieces.append(
                    _axis_gather["offset"](
                        a,
                        row_major(_dyn_shape_from[rank](piece_ext)),
                        axis,
                        first,
                    )
                )
                first += take
            return pieces^
    else:
        _notice[gpu]("array_split")

    var values = a.to_host()
    var ctx = a.context()
    var parts = List[Dynamic[dtype, rank]](capacity=sections)

    var start = 0
    for s in range(sections):
        var take = base + 1 if s < remainder else base
        var chunk = List[Scalar[dtype]](length=outer * take * inner, fill=0)
        for o in range(outer):
            for k in range(take):
                for i in range(inner):
                    chunk[(o * take + k) * inner + i] = values[
                        (o * length + start + k) * inner + i
                    ]
        var extents = List[Int](capacity=rank)
        for d in range(rank):
            extents.append(take if d == axis else a.dim_at(d))
        parts.append(
            Dynamic[dtype, rank](
                row_major(_dyn_shape_from[rank](extents)), chunk^, ctx
            )
        )
        start += take

    return parts^


def geomspace[
    num: Int, dtype: DType = DType.float64
](
    start: Float64,
    stop: Float64,
    ctx: DeviceContext.Optional = DeviceContext.NoneValue,
) raises -> Static[dtype, num] where dtype.is_floating_point():
    """`num` values spaced evenly on a geometric progression, endpoints
    included. `numpy.geomspace`.

    `start` and `stop` must share a sign and neither may be zero -- a
    geometric progression through zero does not exist. Unchecked, like
    NumPy's own, because the check costs a branch the caller is better
    placed to make.

    Parameters:
        num: The number of values.
        dtype: The floating-point element type; `float64` by default.

    Args:
        start: The first value, nonzero and of `stop`'s sign.
        stop: The last value, included.
        ctx: The device to allocate on; the host when absent.

    Returns:
        A new rank-1 tensor of `num` values in geometric progression.

    Raises:
        If allocating or filling the buffer on the device fails.
    """
    var values = List[Scalar[dtype]](capacity=num)
    comptime if num == 1:
        values.append(Scalar[dtype](start))
    else:
        var ratio = (stop / start) ** (Float64(1) / Float64(num - 1))
        var current = Scalar[dtype](start)
        for _ in range(num):
            values.append(current)
            current = current * Scalar[dtype](ratio)
    return Static[dtype, num](values^, _context(ctx))


def identity[
    n: Int, dtype: DType = DType.float64
](ctx: DeviceContext.Optional = DeviceContext.NoneValue) raises -> Static[
    dtype, n, n
]:
    """The `n`x`n` identity matrix. `numpy.identity`.

    Same result as `eye`; both names exist in NumPy and a caller reaching
    for one should not have to discover the other.

    Parameters:
        n: The number of rows and columns.
        dtype: The element type; `float64` by default.

    Args:
        ctx: The device to allocate on; the host when absent, and a GPU context
            fills on the device.

    Returns:
        A new `n x n` tensor with ones on the main diagonal and zeros elsewhere.

    Raises:
        If allocating or filling the buffer on the device fails.
    """
    return eye[n, dtype](ctx)


def diag[
    T: TensorLike,
    gpu: Bool = False,
](a: T) raises -> Static[T.dtype, dim[T, 0], dim[T, 0]] where (
    T.LayoutType.rank == 1 and T.LayoutType.all_dims_known
):
    """A square matrix with `a` on its main diagonal. `numpy.diag`.

    The vector-to-matrix direction only; `diagonal` is the inverse.

    Parameters:
        T: The type of `a`, a compile-time rank-1 tensor.
        gpu: Whether to run on the device; `False` by default, and a mismatch
            with the input's residency falls back to the host with a notice.

    Args:
        a: The vector placed on the diagonal.

    Returns:
        A new `n x n` tensor with `a` on its main diagonal and zeros elsewhere,
        on `a`'s device.

    Raises:
        If reading or allocating fails, or when a host fallback runs under the
        `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime n = dim[T, 0]
    if _check_device[T, gpu](a):
        comptime if gpu:
            return _flat_map["diag"](a, Static[dtype, n, n]._static_layout(), n)
    else:
        _notice[gpu]("diag")
    var values = List[Scalar[dtype]](length=n * n, fill=0)
    var source = a.to_host()
    for i in range(n):
        values[i * n + i] = source[i]
    return Static[dtype, n, n](values^, a.context())


def diagonal[
    T: TensorLike,
    gpu: Bool = False,
](a: T) raises -> Static[T.dtype, dim[T, 0]] where (
    T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
    and dim[T, 1] == dim[T, 0]
):
    """The main diagonal of a square matrix. `numpy.diagonal`.

    Parameters:
        T: The type of `a`, a compile-time square matrix.
        gpu: Whether to run on the device; `False` by default, and a mismatch
            with the input's residency falls back to the host with a notice.

    Args:
        a: The `n x n` matrix to read.

    Returns:
        A new rank-1 tensor of `a`'s `n` diagonal entries, on `a`'s device.

    Raises:
        If reading or allocating fails, or when a host fallback runs under the
        `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime n = dim[T, 0]
    if _check_device[T, gpu](a):
        comptime if gpu:
            return _flat_map["diagonal"](
                a, Static[dtype, n]._static_layout(), n
            )
    else:
        _notice[gpu]("diagonal")
    var source = a.to_host()
    var values = List[Scalar[dtype]](capacity=n)
    for i in range(n):
        values.append(source[i * n + i])
    return Static[dtype, n](values^, a.context())


def diagflat[
    T: TensorLike,
    gpu: Bool = False,
](a: T) raises -> Static[
    T.dtype, T.LayoutType.static_product, T.LayoutType.static_product
] where T.LayoutType.all_dims_known:
    """`a` flattened onto the diagonal of a square matrix.
    `numpy.diagflat`.

    The overload below takes a tensor whose extents are run-time values.

    Parameters:
        T: The type of `a`, with a compile-time shape.
        gpu: Whether to run on the device; `False` by default, and a mismatch
            with the input's residency falls back to the host with a notice.

    Args:
        a: The tensor whose flattened elements form the diagonal.

    Returns:
        A new square `Static` tensor whose side is `a`'s element count, zero off
        the diagonal.

    Raises:
        If reading or allocating fails, or when a host fallback runs under the
        `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    comptime n = LayoutType.static_product
    if _check_device[T, gpu](a):
        comptime if gpu:
            return _flat_map["diag"](a, Static[dtype, n, n]._static_layout(), n)
    else:
        _notice[gpu]("diagflat")
    var source = a.to_host()
    var values = List[Scalar[dtype]](length=n * n, fill=0)
    for i in range(n):
        values[i * n + i] = source[i]
    return Static[dtype, n, n](values^, a.context())


def diagflat[
    T: TensorLike,
    gpu: Bool = False,
](a: T) raises -> Dynamic[T.dtype, 2] where not T.LayoutType.all_dims_known:
    """`a` flattened onto the diagonal of a square matrix, for a run-time
    shape. `numpy.diagflat`.

    Parameters:
        T: The type of `a`, with a run-time shape.
        gpu: Whether to run on the device; `False` by default, and a mismatch
            with the input's residency falls back to the host with a notice.

    Args:
        a: The tensor whose flattened elements form the diagonal.

    Returns:
        A new square `Dynamic` tensor whose side is `a.size()`, zero off the
        diagonal.

    Raises:
        If reading or allocating fails, or when a host fallback runs under the
        `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    if _check_device[T, gpu](a):
        comptime if gpu:
            var size = a.size()
            return _flat_map["diag"](
                a, row_major(_dyn_shape[2](size, size)), size
            )
    else:
        _notice[gpu]("diagflat")
    var source = a.to_host()
    var n = len(source)
    var values = List[Scalar[dtype]](length=n * n, fill=0)
    for i in range(n):
        values[i * n + i] = source[i]
    var result = Dynamic[dtype, 2](row_major(_dyn_shape[2](n, n)), a.context())
    result.copy_from_host(values)
    return result^


def tri[
    dtype: DType, n: Int
](ctx: DeviceContext.Optional = DeviceContext.NoneValue) raises -> Static[
    dtype, n, n
]:
    """An `n`x`n` matrix of ones at and below the diagonal. `numpy.tri`.

    Parameters:
        dtype: The element type.
        n: The number of rows and columns.

    Args:
        ctx: The device to allocate on; the host when absent, and a GPU context
            fills on the device.

    Returns:
        A new `n x n` tensor of ones on and below the diagonal and zeros above.

    Raises:
        If allocating or filling the buffer on the device fails.
    """
    comptime if _DEVICE_FILL[dtype]:
        var device = _context(ctx)
        if device.api() != "cpu":
            var result = Static[dtype, n, n]._uninitialized(device)
            _index_fill["tri"](result, 0, 0, n)
            return result^
    var values = List[Scalar[dtype]](length=n * n, fill=0)
    for r in range(n):
        for c in range(r + 1):
            values[r * n + c] = 1
    return Static[dtype, n, n](values^, _context(ctx))


def _band_part[
    T: TensorLike,
    gpu: Bool,
](a: T, lower: Int, upper: Int) raises -> Static[
    T.dtype, dim[T, 0], dim[T, 1]
] where (T.LayoutType.rank == 2 and T.LayoutType.all_dims_known):
    """`linalg.matrix_band_part` with the counts staged the way MAX wants.

    MAX reads `num_lower`, `num_upper` and `exclude` out of scalar tensors
    rather than taking them as arguments, so that they can arrive from a
    graph edge; a negative count means "keep every diagonal on that side".
    The flag tensor is `int64` rather than `bool` because `enqueue_memset`
    on a `bool` buffer fails to compile under the pinned toolchain, the
    same limitation `Tensor`'s own constructor documents. MAX only asks
    that the flag be nonzero to invert the mask, so the dtype is free.

    Two device-side constraints, both of which fault at run time rather
    than failing to compile, so neither is visible from the call:

    - The three count tensors must live in **host** memory even when the
      matrix is on the accelerator. MAX dereferences them while building
      the launch, so device-resident counts fault with
      `CUDA_ERROR_ILLEGAL_ADDRESS`.
    - `read` must **copy**-capture its view (`var src`), not borrow it
      (`imm src`). A borrow hands the kernel a host address for a
      structure the device cannot reach, and faults the same way.
    """
    comptime dtype = T.dtype
    comptime rows = dim[T, 0]
    comptime cols = dim[T, 1]
    var ctx = a.context()
    var result = Static[T.dtype, rows, cols](ctx)
    var counts = DeviceContext.cpu()
    var num_lower = Static[DType.int64, 1]([Scalar[DType.int64](lower)], counts)
    var num_upper = Static[DType.int64, 1]([Scalar[DType.int64](upper)], counts)
    var exclude = Static[DType.int64, 1](counts)
    var src = a.tile()
    var dst = result.tile()

    def read[width: Int](idx: Coord) {var src} -> SIMD[T.dtype, width]:
        return src.load[width](Coord(idx[0], idx[1]))

    comptime if gpu:
        _max_band_part[rank=2, simd_width=1](
            read,
            Coord(rows, cols),
            num_lower.tile(),
            num_upper.tile(),
            exclude.tile(),
            dst,
            rebind_var[DeviceContext[]](ctx),
        )
    else:
        _max_band_part[rank=2, simd_width=1](
            read,
            Coord(rows, cols),
            num_lower.tile(),
            num_upper.tile(),
            exclude.tile(),
            dst,
            rebind_var[DeviceContext.CPU](ctx),
        )
    ctx.synchronize()
    return result^


def tril[
    T: TensorLike,
    gpu: Bool = False,
](a: T) raises -> Static[T.dtype, dim[T, 0], dim[T, 1]] where (
    T.LayoutType.rank == 2 and T.LayoutType.all_dims_known
):
    """`a` with everything above the diagonal zeroed. `numpy.tril` at `k=0`.

    The band is MAX's `matrix_band_part`, an elementwise kernel over the
    whole matrix rather than a walk of the triangle, so this runs on either
    device -- an earlier version here copied to the host and filled a
    triangle one element at a time, which also meant it could only do
    square matrices.

    Parameters:
        T: The type of `a`, a compile-time-shaped matrix.
        gpu: Whether to run MAX's band kernel on the device, where `a` must then
            live; `False` by default.

    Args:
        a: The matrix to mask, of any compile-time shape.

    Returns:
        A new tensor of `a`'s shape with the entries above the diagonal zeroed,
        on `a`'s device.

    Raises:
        If allocation, MAX's kernel or the device synchronization fails.
    """
    comptime dtype = T.dtype
    comptime rows = dim[T, 0]
    comptime cols = dim[T, 1]
    return _band_part[gpu=gpu](a, -1, 0)


def triu[
    T: TensorLike,
    gpu: Bool = False,
](a: T) raises -> Static[T.dtype, dim[T, 0], dim[T, 1]] where (
    T.LayoutType.rank == 2 and T.LayoutType.all_dims_known
):
    """`a` with everything below the diagonal zeroed. `numpy.triu` at `k=0`.

    The mirror of `tril` and the same MAX kernel.

    Parameters:
        T: The type of `a`, a compile-time-shaped matrix.
        gpu: Whether to run MAX's band kernel on the device, where `a` must then
            live; `False` by default.

    Args:
        a: The matrix to mask, of any compile-time shape.

    Returns:
        A new tensor of `a`'s shape with the entries below the diagonal zeroed,
        on `a`'s device.

    Raises:
        If allocation, MAX's kernel or the device synchronization fails.
    """
    comptime dtype = T.dtype
    comptime rows = dim[T, 0]
    comptime cols = dim[T, 1]
    return _band_part[gpu=gpu](a, 0, -1)


comptime pad_constant = 0
"""`mode` for `pad`: fill the border with a constant (the default)."""
comptime pad_reflect = 1
"""`mode` for `pad`: mirror the interior across the border, excluding the
edge element itself. `numpy.pad`'s `reflect`."""
comptime pad_edge = 2
"""`mode` for `pad`: repeat the border element outwards. `numpy.pad`'s
`edge`, MAX's `pad_repeat`."""


def _pad_into[
    T: TensorLike,
    DstLayout: TensorLayout,
    rank: Int,
    mode: Int,
    gpu: Bool,
](
    src: T,
    mut dst: Tensor[T.dtype, DstLayout],
    var widths: Array[Int, 2 * rank],
    src_shape: IndexList[rank],
    dst_shape: IndexList[rank],
    constant: Scalar[T.dtype],
) raises:
    """The `nn` padding kernels, with the widths staged the way MAX wants.

    MAX reads the `(before, after)` pairs through a raw pointer rather than
    taking them as arguments, and dereferences them while building the
    launch, so `widths` is a stack `Array` viewed as a `TileTensor` and its
    storage is handed over directly. Device-resident widths would fault the
    same way `_band_part`'s counts do.

    The two halves of this delegation are spelled differently, which is
    upstream's shape and not a choice here. `nn.pad` takes `TileTensor` in
    and out and has no `DeviceContext` at all, so it is the host path for
    all three modes. `nn.pad_gpu` is the device path, covers `constant`
    alone, and takes raw pointers plus `IndexList` shapes -- a pointer and a
    shape being exactly what `Tensor`'s own `DeviceBuffer` already holds, so
    this is not the `LayoutTensor` bridge the boundary rule denies.
    """
    var pads = TileTensor(widths, row_major[2 * rank]())

    comptime if gpu:
        var ctx = src.context()
        var dev = rebind_var[DeviceContext[]](ctx)
        comptime if mode == pad_constant:
            _max_pad_constant_gpu(
                dst._buffer.unsafe_ptr(),
                Coord(dst_shape),
                src.tile().unsafe_ptr(),
                Coord(src_shape),
                pads._storage,
                constant,
                dev,
            )
        elif mode == pad_reflect:
            _max_pad_reflect_gpu(
                dst._buffer.unsafe_ptr(),
                Coord(dst_shape),
                src.tile().unsafe_ptr(),
                Coord(src_shape),
                pads._storage,
                dev,
            )
        else:
            _max_pad_repeat_gpu(
                dst._buffer.unsafe_ptr(),
                Coord(dst_shape),
                src.tile().unsafe_ptr(),
                Coord(src_shape),
                pads._storage,
                dev,
            )
        ctx.synchronize()
    else:
        var source = src.tile()
        var target = dst.tile()
        comptime if mode == pad_constant:
            _max_pad_constant(target, source, pads._storage, constant)
        elif mode == pad_reflect:
            _max_pad_reflect(target, source, pads._storage)
        else:
            _max_pad_repeat(target, source, pads._storage)

    # `_storage` erases the origin, so `pads` does not keep `widths` alive
    # and MAX would read a dead stack slot.
    _ = widths^


def pad[
    T: TensorLike,
    before: Int,
    after: Int,
    mode: Int = pad_constant,
    gpu: Bool = False,
](a: T, constant: Scalar[T.dtype] = 0) raises -> Static[
    T.dtype, before + dim[T, 0] + after
] where (
    (mode == pad_constant or mode == pad_reflect or mode == pad_edge)
    and T.LayoutType.rank == 1
    and T.LayoutType.all_dims_known
):
    """`a` widened by `before` elements in front and `after` behind.
    `numpy.pad(a, (before, after), mode)` at rank 1.

    The widths are compile-time parameters because the padded extent is part
    of the return type; `constant` is a run-time argument because it is not.
    `gpu=True` delegates to MAX's `nn.pad_gpu` for all three modes
    (`pad_constant`, `pad_reflect`, `pad_edge`).

    Parameters:
        T: The type of `a`, a compile-time rank-1 tensor.
        before: The number of elements added in front.
        after: The number of elements added behind.
        mode: `pad_constant` (the default), `pad_reflect` or `pad_edge`.
        gpu: Whether to pad on the device, where `a` must then live; constant
            mode only, and `False` by default.

    Args:
        a: The vector to pad.
        constant: The fill value under `pad_constant`; `0` by default, and
            unused by the other modes.

    Returns:
        A new rank-1 tensor of length `before + n + after`, on `a`'s device.

    Raises:
        If allocation or MAX's padding kernel fails.
    """
    comptime dtype = T.dtype
    comptime n = dim[T, 0]
    var out = Static[dtype, before + n + after]._uninitialized(a.context())
    var widths: Array[Int, 2] = [before, after]
    _pad_into[rank=1, mode=mode, gpu=gpu](
        a,
        out,
        widths^,
        IndexList[1](n),
        IndexList[1](before + n + after),
        constant,
    )
    return out^


def pad[
    T: TensorLike,
    top: Int,
    bottom: Int,
    left: Int,
    right: Int,
    mode: Int = pad_constant,
    gpu: Bool = False,
](a: T, constant: Scalar[T.dtype] = 0) raises -> Static[
    T.dtype, top + dim[T, 0] + bottom, left + dim[T, 1] + right
] where (
    (mode == pad_constant or mode == pad_reflect or mode == pad_edge)
    and T.LayoutType.rank == 2
    and T.LayoutType.all_dims_known
):
    """`a` widened by `top`/`bottom` rows and `left`/`right` columns.
    `numpy.pad(a, ((top, bottom), (left, right)), mode)` at rank 2.

    The rank-1 form above documents why the widths are parameters; `gpu=True`
    delegates to `nn.pad_gpu` for all three modes.

    Parameters:
        T: The type of `a`, a compile-time-shaped matrix.
        top: The number of rows added above.
        bottom: The number of rows added below.
        left: The number of columns added on the left.
        right: The number of columns added on the right.
        mode: `pad_constant` (the default), `pad_reflect` or `pad_edge`.
        gpu: Whether to pad on the device, where `a` must then live; constant
            mode only, and `False` by default.

    Args:
        a: The matrix to pad.
        constant: The fill value under `pad_constant`; `0` by default, and
            unused by the other modes.

    Returns:
        A new `(top + rows + bottom, left + cols + right)` tensor, on `a`'s
        device.

    Raises:
        If allocation or MAX's padding kernel fails.
    """
    comptime dtype = T.dtype
    comptime rows = dim[T, 0]
    comptime cols = dim[T, 1]
    comptime out_rows = top + rows + bottom
    comptime out_cols = left + cols + right
    var out = Static[dtype, out_rows, out_cols]._uninitialized(a.context())
    var widths: Array[Int, 4] = [top, bottom, left, right]
    _pad_into[rank=2, mode=mode, gpu=gpu](
        a,
        out,
        widths^,
        IndexList[2](rows, cols),
        IndexList[2](out_rows, out_cols),
        constant,
    )
    return out^


def _matching_extents[
    A: TensorLike, B: TensorLike, axis: Int
](a: A, b: B) raises where A.dtype == B.dtype:
    """Raise unless `a` and `b` agree on every extent but `axis`.

    The precondition both `concatenate` and `stack` need at an axis, and
    the one whose failure would otherwise be a silently wrong shape rather
    than an error.
    """
    comptime ALayout = A.LayoutType
    comptime for d in range(ALayout.rank):
        if d != axis and a.dim_at(d) != b.dim_at(d):
            raise Error(
                "concatenate/stack: axis ",
                axis,
                " join: extents ",
                a.dim_at(d),
                " and ",
                b.dim_at(d),
                " differ on axis ",
                d,
            )


def concatenate[
    A: TensorLike, B: TensorLike, axis: Int, gpu: Bool = False
](a: A, b: B) raises -> Dynamic[A.dtype, A.LayoutType.rank] where (
    A.dtype == B.dtype
    and axis >= 0
    and axis < A.LayoutType.rank
    and A.LayoutType.rank == B.LayoutType.rank
):
    """Join `a` and `b` along `axis`. `numpy.concatenate((a, b), axis=k)`.

    Every extent but `axis` must agree; that one sums. The result is a
    `Dynamic` because the joined extent is a run-time sum -- the rank-1
    overload above keeps `n + m` in the type because both are parameters
    there.

    The element copy stays here rather than routing to `nn.concat`, for the
    reason the rank-1 overload records: `nn.concat` takes its inputs as a
    `StaticTuple`, so every input must share one layout *type* and one
    origin, and two separately owned buffers share neither.

    Parameters:
        A: The type of `a`.
        B: The type of `b`, of `a`'s dtype and rank.
        axis: The axis to join along, in `[0, rank)`.
        gpu: Whether to run on the device; `False` by default, and a mismatch
            with the input's residency falls back to the host with a notice.

    Args:
        a: The tensor that comes first along `axis`.
        b: The tensor that follows along `axis`.

    Returns:
        A new `Dynamic` tensor whose `axis` extent is the sum of the two, on
        `a`'s device.

    Raises:
        If the extents differ on any other axis, or when a host fallback runs
        under the `"raise"` fallback policy.
    """
    comptime dtype = A.dtype
    comptime ALayout = A.LayoutType
    comptime rank = ALayout.rank
    _matching_extents[axis=axis](a, b)

    var a_len = a.dim_at(axis)
    var b_len = b.dim_at(axis)
    var outer = 1
    for d in range(axis):
        outer *= a.dim_at(d)
    var inner = 1
    for d in range(axis + 1, rank):
        inner *= a.dim_at(d)

    if _check_device[A, gpu](a) and _check_device[B, gpu](b):
        comptime if gpu:
            var joined_extents = List[Int](capacity=rank)
            for d in range(rank):
                joined_extents.append(
                    a_len + b_len if d == axis else a.dim_at(d)
                )
            return _join2(
                a,
                b,
                row_major(_dyn_shape_from[rank](joined_extents)),
                outer,
                a_len,
                b_len,
                inner,
            )
    else:
        _notice[gpu]("concatenate")

    var a_values = a.to_host()
    var b_values = b.to_host[A.dtype]()
    var joined = a_len + b_len
    var out = List[Scalar[dtype]](length=outer * joined * inner, fill=0)
    for o in range(outer):
        for k in range(a_len):
            for i in range(inner):
                out[(o * joined + k) * inner + i] = a_values[
                    (o * a_len + k) * inner + i
                ]
        for k in range(b_len):
            for i in range(inner):
                out[(o * joined + a_len + k) * inner + i] = b_values[
                    (o * b_len + k) * inner + i
                ]

    var extents = List[Int](capacity=rank)
    for d in range(rank):
        extents.append(joined if d == axis else a.dim_at(d))
    return Dynamic[dtype, rank](
        row_major(_dyn_shape_from[rank](extents)), out^, a.context()
    )


def stack[
    A: TensorLike, B: TensorLike, axis: Int, gpu: Bool = False
](a: A, b: B) raises -> Dynamic[A.dtype, A.LayoutType.rank + 1] where (
    A.dtype == B.dtype
    and axis >= 0
    and axis <= A.LayoutType.rank
    and A.LayoutType.rank == B.LayoutType.rank
):
    """Stack `a` and `b` along a *new* axis at position `axis`.
    `numpy.stack((a, b), axis=k)`.

    The difference from `concatenate` is the new axis: stacking two `(3,)`
    at `axis=0` gives a `(2, 3)` and at `axis=1` a `(3, 2)`, where
    concatenating them gives a `(6,)`. `axis` may equal the rank, which
    appends the new axis at the end.

    Both inputs must have identical extents -- there is no axis for them to
    differ on.

    Parameters:
        A: The type of `a`.
        B: The type of `b`, of `a`'s dtype and rank.
        axis: The position of the new axis, in `[0, rank]`.
        gpu: Whether to run on the device; `False` by default, and a mismatch
            with the input's residency falls back to the host with a notice.

    Args:
        a: The tensor at index `0` of the new axis.
        b: The tensor at index `1` of the new axis, of `a`'s extents.

    Returns:
        A new `Dynamic` tensor of one rank higher with extent 2 at `axis`, on
        `a`'s device.

    Raises:
        If `a` and `b` differ in any extent, or when a host fallback runs under
        the `"raise"` fallback policy.
    """
    comptime dtype = A.dtype
    comptime ALayout = A.LayoutType
    comptime rank = ALayout.rank
    comptime for d in range(rank):
        if a.dim_at(d) != b.dim_at(d):
            raise Error(
                "stack: extents ",
                a.dim_at(d),
                " and ",
                b.dim_at(d),
                " differ on axis ",
                d,
            )

    var outer = 1
    for d in range(axis):
        outer *= a.dim_at(d)
    var inner = 1
    for d in range(axis, rank):
        inner *= a.dim_at(d)

    var extents = List[Int](capacity=rank + 1)
    for d in range(rank + 1):
        if d < axis:
            extents.append(a.dim_at(d))
        elif d == axis:
            extents.append(2)
        else:
            extents.append(a.dim_at(d - 1))

    if _check_device[A, gpu](a) and _check_device[B, gpu](b):
        comptime if gpu:
            return _join2(
                a,
                b,
                row_major(_dyn_shape_from[rank + 1](extents)),
                outer,
                1,
                1,
                inner,
            )
    else:
        _notice[gpu]("stack")

    var a_values = a.to_host()
    var b_values = b.to_host[A.dtype]()
    var out = List[Scalar[dtype]](length=2 * outer * inner, fill=0)
    for o in range(outer):
        for i in range(inner):
            out[(o * 2) * inner + i] = a_values[o * inner + i]
            out[(o * 2 + 1) * inner + i] = b_values[o * inner + i]

    return Dynamic[dtype, rank + 1](
        row_major(_dyn_shape_from[rank + 1](extents)), out^, a.context()
    )


def split[
    T: TensorLike, axis: Int, gpu: Bool = False
](a: T, at: Int) raises -> Tuple[
    Dynamic[T.dtype, T.LayoutType.rank], Dynamic[T.dtype, T.LayoutType.rank]
] where (axis >= 0 and axis < T.LayoutType.rank):
    """Cut `a` in two along `axis` at index `at`: positions `[0, at)` and
    `[at, extent)`. The inverse of the `concatenate` above.

    `at` is an ordinary argument rather than a parameter, because neither
    output's extents are compile-time here -- the rank-1 `split` takes it as
    a parameter precisely because they are.

    Mojo 1.0 cannot destructure a `Tuple` of two `Tensor`s, so read the
    halves as `parts[0]` and `parts[1]`.

    Parameters:
        T: The type of `a`.
        axis: The axis to cut along.
        gpu: Whether to run on the device; `False` by default, and a mismatch
            with the input's residency falls back to the host with a notice.

    Args:
        a: The tensor to cut.
        at: The index to cut at, in `[0, extent]`.

    Returns:
        The positions `[0, at)` and `[at, extent)` along `axis`, as two
        `Dynamic` tensors on `a`'s device.

    Raises:
        If `at` is out of range, or when a host fallback runs under the
        `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    comptime rank = LayoutType.rank
    var length = a.dim_at(axis)
    if at < 0 or at > length:
        raise Error(
            "split: cannot cut at ", at, " along an axis of extent ", length
        )

    var outer = 1
    for d in range(axis):
        outer *= a.dim_at(d)
    var inner = 1
    for d in range(axis + 1, rank):
        inner *= a.dim_at(d)

    if _check_device[T, gpu](a):
        comptime if gpu:
            var head_ext = List[Int](capacity=rank)
            var tail_ext = List[Int](capacity=rank)
            for d in range(rank):
                head_ext.append(at if d == axis else a.dim_at(d))
                tail_ext.append(length - at if d == axis else a.dim_at(d))
            return (
                _axis_gather["offset"](
                    a, row_major(_dyn_shape_from[rank](head_ext)), axis, 0
                ),
                _axis_gather["offset"](
                    a, row_major(_dyn_shape_from[rank](tail_ext)), axis, at
                ),
            )
    else:
        _notice[gpu]("split")

    var values = a.to_host()
    var head = List[Scalar[dtype]](length=outer * at * inner, fill=0)
    var tail = List[Scalar[dtype]](length=outer * (length - at) * inner, fill=0)
    for o in range(outer):
        for k in range(at):
            for i in range(inner):
                head[(o * at + k) * inner + i] = values[
                    (o * length + k) * inner + i
                ]
        for k in range(at, length):
            for i in range(inner):
                tail[(o * (length - at) + (k - at)) * inner + i] = values[
                    (o * length + k) * inner + i
                ]

    var head_extents = List[Int](capacity=rank)
    var tail_extents = List[Int](capacity=rank)
    for d in range(rank):
        head_extents.append(at if d == axis else a.dim_at(d))
        tail_extents.append(length - at if d == axis else a.dim_at(d))

    var ctx = a.context()
    return (
        Dynamic[dtype, rank](
            row_major(_dyn_shape_from[rank](head_extents)), head^, ctx
        ),
        Dynamic[dtype, rank](
            row_major(_dyn_shape_from[rank](tail_extents)), tail^, ctx
        ),
    )


def expand_dims[
    T: TensorLike, axis: Int
](a: T) raises -> Dynamic[T.dtype, T.LayoutType.rank + 1] where (
    axis >= 0 and axis <= T.LayoutType.rank
):
    """`a` with a size-1 axis inserted at `axis`. `numpy.expand_dims`.

    The inverse of `squeeze`, and the cheapest way to line a vector up with
    a matrix for a broadcasting op: a `(3,)` at `axis=1` is a `(3, 1)`,
    which stretches down columns where the bare `(3,)` stretches across
    rows.

    Row-major order is unchanged -- only the shape is -- so this is a copy
    for the reason every manipulation here copies: a view would borrow from
    a tensor this module does not own.

    Parameters:
        T: The type of `a`.
        axis: The position of the new size-1 axis, in `[0, rank]`.

    Args:
        a: The tensor to expand.

    Returns:
        A new `Dynamic` tensor of one rank higher holding `a`'s elements.

    Raises:
        If copying `a`'s elements fails, as it does for a strided device view at
        `float64`.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    comptime rank = LayoutType.rank
    var extents = List[Int](capacity=rank + 1)
    for d in range(rank + 1):
        if d < axis:
            extents.append(a.dim_at(d))
        elif d == axis:
            extents.append(1)
        else:
            extents.append(a.dim_at(d - 1))
    return _same_order(a, row_major(_dyn_shape_from[rank + 1](extents)))


def roll[
    T: TensorLike, axis: Int, gpu: Bool = False
](a: T, shift: Int) raises -> Tensor[T.dtype, T.LayoutType] where (
    axis >= 0 and axis < T.LayoutType.rank
):
    """`a` with its elements shifted cyclically by `shift` along `axis`.
    `numpy.roll(a, shift, axis=k)`.

    Elements pushed past the end reappear at the start, so the shape is
    unchanged and `roll` is invertible by the opposite shift. A negative
    `shift` rolls the other way, as NumPy's does.

    MAX has no counterpart -- there is no `nn.roll` and no `nn.gather` route
    that expresses a cyclic shift without materializing the index tensor --
    so this is numax's own walk over the `outer`/`length`/`inner`
    decomposition.

    Parameters:
        T: The type of `a`.
        axis: The axis to roll along.
        gpu: Whether to run on the device; `False` by default, and a mismatch
            with the input's residency falls back to the host with a notice.

    Args:
        a: The tensor to roll.
        shift: The number of places to shift; negative rolls the other way.

    Returns:
        A new tensor of `a`'s type and shape with the elements shifted
        cyclically, on `a`'s device.

    Raises:
        If reading or allocating fails, or when a host fallback runs under the
        `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    comptime rank = LayoutType.rank
    var length = a.dim_at(axis)
    var outer = 1
    for d in range(axis):
        outer *= a.dim_at(d)
    var inner = 1
    for d in range(axis + 1, rank):
        inner *= a.dim_at(d)

    var by = shift % length if length > 0 else 0
    if by < 0:
        by += length
    if _check_device[T, gpu](a):
        comptime if gpu:
            return _axis_gather["roll"](a, a.tile().layout, axis, by)
    else:
        _notice[gpu]("roll")

    var values = a.to_host()
    var out = List[Scalar[dtype]](length=len(values), fill=0)
    for o in range(outer):
        for k in range(length):
            var to = (k + by) % length
            for i in range(inner):
                out[(o * length + to) * inner + i] = values[
                    (o * length + k) * inner + i
                ]
    return Tensor[dtype, LayoutType](a.tile().layout, out^, a.context())


def tile[
    T: TensorLike, gpu: Bool = False
](a: T, *reps: Int) raises -> Dynamic[T.dtype, T.LayoutType.rank]:
    """`a` repeated `reps[d]` times along each axis `d`. `numpy.tile`.

    The whole block repeats, so tiling a `(2, 3)` by `(2, 1)` gives a
    `(4, 3)` that is `a` above `a` -- as against `repeat`, which repeats
    each element in place.

    On the host, routed to `nn.tile`, the ONNX `Tile` operator, which
    agrees with `numpy.tile` element for element (checked at the pin) and
    asserts **rank 4 at most**. It takes no `target` and no `DeviceContext`,
    so `gpu=True` is numax's own gather, one launch per axis with a count
    above 1, and has no rank limit. One limit is numax's on both paths:
    `reps` must give one count per axis, where `numpy.tile` prepends 1s for
    a shorter tuple.

    Parameters:
        T: The type of `a`.
        gpu: Whether to run on the device; `False` by default, and a mismatch
            with the input's residency falls back to the host with a notice.

    Args:
        a: The tensor to repeat as a block.
        reps: The repeat count per axis, one per axis and each at least 1.

    Returns:
        A new `Dynamic` tensor whose extent on axis `d` is `a`'s times
        `reps[d]`, on `a`'s device.

    Raises:
        If `reps` is not one count per axis or a count is below 1, or when a
        host fallback runs under the `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    comptime rank = LayoutType.rank
    if len(reps) != rank:
        raise Error(
            "tile: ", len(reps), " counts given for a rank-", rank, " tensor"
        )

    var extents = List[Int](capacity=rank)
    var counts = List[Scalar[DType.int64]](capacity=rank)
    var count = 1
    for d in range(rank):
        if reps[d] < 1:
            raise Error(
                "tile: axis ", d, " count ", reps[d], " is not positive"
            )
        extents.append(a.dim_at(d) * reps[d])
        counts.append(Scalar[DType.int64](reps[d]))
        count *= extents[d]

    var in_extents = List[Int](capacity=rank)
    for d in range(rank):
        in_extents.append(a.dim_at(d))

    if _check_device[T, gpu](a):
        comptime if gpu:
            # One axis at a time, since `nn.tile` has no device path; the
            # first copy gives every step the same `Dynamic` type.
            var cur = _same_order(
                a, row_major(_dyn_shape_from[rank](in_extents))
            )
            for d in range(rank):
                if reps[d] > 1:
                    in_extents[d] *= reps[d]
                    cur = _axis_gather["tile"](
                        cur, row_major(_dyn_shape_from[rank](in_extents)), d, 0
                    )
            return cur^
    else:
        _notice[gpu]("tile")

    var values = a.to_host()
    var out = List[Scalar[dtype]](length=count, fill=0)
    _nn_tile(
        TileTensor(values, row_major(_dyn_shape_from[rank](in_extents))),
        TileTensor(counts, row_major(Coord(rank))),
        TileTensor(out, row_major(_dyn_shape_from[rank](extents))),
    )
    return Dynamic[dtype, rank](
        row_major(_dyn_shape_from[rank](extents)), out^, a.context()
    )


def repeat[
    T: TensorLike, axis: Int, gpu: Bool = False
](a: T, count: Int) raises -> Dynamic[T.dtype, T.LayoutType.rank] where (
    axis >= 0 and axis < T.LayoutType.rank
):
    """Each element of `a` repeated `count` times along `axis`.
    `numpy.repeat(a, count, axis=k)`.

    Distinct from `tile`: repeating a `(2, 3)` by 2 along `axis=1` gives
    `[[1, 1, 2, 2, 3, 3], ...]`, where tiling it gives
    `[[1, 2, 3, 1, 2, 3], ...]`.

    On the host, routed to `nn.repeat_interleave`. That kernel takes a
    `DeviceContext` but builds its offset map in a host `List` and launches
    on the CPU target, so it has no device path; `gpu=True` is numax's own
    gather along `axis` instead. `numpy.repeat`'s per-element
    counts are not exposed: the kernel accepts them, but the result's
    extent is then a sum over a tensor the caller would also have to build,
    and no caller in numax needs it yet.

    Parameters:
        T: The type of `a`.
        axis: The axis along which each element repeats.
        gpu: Whether to run on the device; `False` by default, and a mismatch
            with the input's residency falls back to the host with a notice.

    Args:
        a: The tensor whose elements repeat.
        count: How many times each element repeats, at least 1.

    Returns:
        A new `Dynamic` tensor whose `axis` extent is `count` times `a`'s, on
        `a`'s device.

    Raises:
        If `count` is below 1, or when a host fallback runs under the `"raise"`
        fallback policy.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    comptime rank = LayoutType.rank
    if count < 1:
        raise Error("repeat: count ", count, " is not positive")

    var in_extents = List[Int](capacity=rank)
    var extents = List[Int](capacity=rank)
    var total = 1
    for d in range(rank):
        in_extents.append(a.dim_at(d))
        extents.append(a.dim_at(d) * count if d == axis else a.dim_at(d))
        total *= extents[d]
    if _check_device[T, gpu](a):
        comptime if gpu:
            return _axis_gather["repeat"](
                a, row_major(_dyn_shape_from[rank](extents)), axis, count
            )
    else:
        _notice[gpu]("repeat")

    var values = a.to_host()
    var counts = List[Scalar[DType.int64]](
        length=1, fill=Scalar[DType.int64](count)
    )
    var out = List[Scalar[dtype]](length=total, fill=0)
    var ctx = a.context()
    _nn_repeat(
        TileTensor(values, row_major(_dyn_shape_from[rank](in_extents))),
        TileTensor(counts, row_major(Coord(1))),
        axis,
        TileTensor(out, row_major(_dyn_shape_from[rank](extents))),
        DeviceContext.cpu(),
    )
    return Dynamic[dtype, rank](
        row_major(_dyn_shape_from[rank](extents)), out^, ctx
    )


def vander[
    T: TensorLike,
    cols: Int,
    gpu: Bool = False,
](a: T) raises -> Static[T.dtype, dim[T, 0], cols] where (
    T.dtype.is_floating_point()
    and T.LayoutType.rank == 1
    and T.LayoutType.all_dims_known
):
    """The Vandermonde matrix of `a`: `out[i, j] = a[i] ** (cols - 1 - j)`.
    `numpy.vander` with its default `increasing=False`.

    Parameters:
        T: The type of `a`, a compile-time floating-point vector.
        cols: The number of columns, one more than the highest power.
        gpu: Whether to run on the device; `False` by default, and a mismatch
            with the input's residency falls back to the host with a notice.

    Args:
        a: The `n` nodes, one per row.

    Returns:
        A new `n x cols` tensor with `a[i] ** (cols - 1 - j)` at `(i, j)`, on
        `a`'s device.

    Raises:
        If reading or allocating fails, or when a host fallback runs under the
        `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime n = dim[T, 0]
    if _check_device[T, gpu](a):
        comptime if gpu:
            return _flat_map["vander"](
                a, Static[dtype, n, cols]._static_layout(), cols
            )
    else:
        _notice[gpu]("vander")
    var source = a.to_host()
    var values = List[Scalar[dtype]](length=n * cols, fill=0)
    for r in range(n):
        var power = Scalar[dtype](1)
        for j in range(cols):
            values[r * cols + (cols - 1 - j)] = power
            power = power * source[r]
    return Static[dtype, n, cols](values^, a.context())


def meshgrid[
    A: TensorLike,
    B: TensorLike,
    gpu: Bool = False,
](x: A, y: B) raises -> Tuple[
    Static[A.dtype, dim[B, 0], dim[A, 0]], Static[A.dtype, dim[B, 0], dim[A, 0]]
] where (
    A.LayoutType.rank == 1
    and A.LayoutType.all_dims_known
    and B.dtype == A.dtype
    and B.LayoutType.rank == 1
    and B.LayoutType.all_dims_known
):
    """Coordinate matrices from two coordinate vectors. `numpy.meshgrid`
    with its default `indexing="xy"`, so both outputs are `(m, n)`.

    Parameters:
        A: The type of `x`, a compile-time rank-1 tensor.
        B: The type of `y`, a compile-time rank-1 tensor of `x`'s dtype.
        gpu: Whether to run on the device; `False` by default, and a mismatch
            with the input's residency falls back to the host with a notice.

    Args:
        x: The `n` coordinates along the columns.
        y: The `m` coordinates along the rows.

    Returns:
        The `(m, n)` grids `xx`, with `xx[r, c] = x[c]`, and `yy`, with `yy[r,
        c] = y[r]`, on `x`'s device.

    Raises:
        If reading or allocating fails, or when a host fallback runs under the
        `"raise"` fallback policy.
    """
    comptime dtype = A.dtype
    comptime n = dim[A, 0]
    comptime m = dim[B, 0]
    if _check_device[A, gpu](x) and _check_device[B, gpu](y):
        comptime if gpu:
            # `xx[r, c] = x[c]` tiles `x`; `yy[r, c] = y[r]` repeats `y`.
            return (
                _axis_gather["tile"](
                    x, Static[dtype, m, n]._static_layout(), 0, 0
                ),
                _axis_gather["repeat"](
                    _canonical[m, dtype=A.dtype](y),
                    Static[dtype, m, n]._static_layout(),
                    0,
                    n,
                ),
            )
    else:
        _notice[gpu]("meshgrid")
    var xs = x.to_host()
    var ys = y.to_host[A.dtype]()
    var xx = List[Scalar[dtype]](length=m * n, fill=0)
    var yy = List[Scalar[dtype]](length=m * n, fill=0)
    for r in range(m):
        for c in range(n):
            xx[r * n + c] = xs[c]
            yy[r * n + c] = ys[r]
    var ctx = x.context()
    return (
        Static[dtype, m, n](xx^, ctx),
        Static[dtype, m, n](yy^, ctx),
    )


def flip[
    T: TensorLike,
    gpu: Bool = False,
](a: T) raises -> Static[T.dtype, dim[T, 0]] where (
    T.LayoutType.rank == 1 and T.LayoutType.all_dims_known
):
    """A rank-1 tensor reversed. `numpy.flip` at `axis=0`. `gpu=True`
    reverses a device tensor on its device.

    Parameters:
        T: The type of `a`, a compile-time rank-1 tensor.
        gpu: Whether to run on the device; `False` by default, and a mismatch
            with the input's residency falls back to the host with a notice.

    Args:
        a: The vector to reverse.

    Returns:
        A new rank-1 tensor of `a`'s elements in reverse order, on `a`'s device.

    Raises:
        If reading or allocating fails, or when a host fallback runs under the
        `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime n = dim[T, 0]
    if _check_device[T, gpu](a):
        comptime if gpu:
            return _axis_gather["flip"](
                a, Static[dtype, n]._static_layout(), 0, 0
            )
    else:
        _notice[gpu]("flip")
    var source = a.to_host()
    var values = List[Scalar[dtype]](capacity=n)
    for i in range(n):
        values.append(source[n - 1 - i])
    return Static[dtype, n](values^, a.context())


def copy[T: TensorLike](a: T) raises -> Tensor[T.dtype, T.LayoutType]:
    """An independent copy of `a`, on `a`'s device. `numpy.copy`.

    `Tensor` is `Movable` and not `Copyable` on purpose -- a tensor is a
    buffer, and copying one should be a decision rather than something
    that happens because a value was passed by value. This is that
    decision, spelled out.

    Parameters:
        T: The type of `a`.

    Args:
        a: The tensor to copy.

    Returns:
        A new tensor of `a`'s dtype and layout holding its elements, on `a`'s
        device.

    Raises:
        If copying `a`'s elements fails, as it does for a strided device view at
        `float64`.
    """
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    return _same_order(a, a.tile().layout)


def vstack[
    A: TensorLike,
    B: TensorLike,
    gpu: Bool = False,
](a: A, b: B) raises -> Static[
    A.dtype, dim[A, 0] + dim[B, 0], dim[A, 1]
] where (
    A.LayoutType.rank == 2
    and A.LayoutType.all_dims_known
    and B.dtype == A.dtype
    and B.LayoutType.rank == 2
    and B.LayoutType.all_dims_known
    and dim[B, 1] == dim[A, 1]
):
    """Two matrices joined along their rows. `numpy.vstack`.

    Row-major storage makes this the concatenating direction: the two
    buffers go back to back with no interleaving.

    Parameters:
        A: The type of `a`, a compile-time-shaped matrix.
        B: The type of `b`, a matrix of `a`'s dtype and column count.
        gpu: Whether to run on the device; `False` by default, and a mismatch
            with the input's residency falls back to the host with a notice.

    Args:
        a: The rows that come first.
        b: The rows that follow.

    Returns:
        A new `(rows_a + rows_b, cols)` tensor on `a`'s device.

    Raises:
        If reading or allocating fails, or when a host fallback runs under the
        `"raise"` fallback policy.
    """
    comptime dtype = A.dtype
    comptime rows_a = dim[A, 0]
    comptime cols = dim[A, 1]
    comptime rows_b = dim[B, 0]
    if _check_device[A, gpu](a) and _check_device[B, gpu](b):
        comptime if gpu:
            return _join2(
                a,
                b,
                Static[
                    A.dtype, dim[A, 0] + dim[B, 0], dim[A, 1]
                ]._static_layout(),
                1,
                dim[A, 0],
                dim[B, 0],
                dim[A, 1],
            )
    else:
        _notice[gpu]("vstack")
    var a_values = a.to_host()
    var b_values = b.to_host[A.dtype]()
    var values = List[Scalar[dtype]](capacity=(rows_a + rows_b) * cols)
    for i in range(rows_a * cols):
        values.append(a_values[i])
    for i in range(rows_b * cols):
        values.append(b_values[i])
    return Static[dtype, rows_a + rows_b, cols](values^, a.context())


def dstack[
    A: TensorLike,
    B: TensorLike,
    gpu: Bool = False,
](a: A, b: B) raises -> Static[A.dtype, dim[A, 0], dim[A, 1], 2] where (
    A.LayoutType.rank == 2
    and A.LayoutType.all_dims_known
    and B.dtype == A.dtype
    and B.LayoutType.rank == 2
    and B.LayoutType.all_dims_known
    and dim[B, 0] == dim[A, 0]
    and dim[B, 1] == dim[A, 1]
):
    """Two matrices joined along a new third axis. `numpy.dstack`.

    The depth direction: `ys[r, c, 0]` is `a[r, c]` and `ys[r, c, 1]` is
    `b[r, c]`, so the two inputs interleave element by element rather than
    going back to back the way `vstack`'s do. Two inputs rather than a
    variadic pack, for the reason `stack` records.

    Parameters:
        A: The type of `a`, a compile-time-shaped matrix.
        B: The type of `b`, a matrix of `a`'s dtype and shape.
        gpu: Whether to run on the device; `False` by default, and a mismatch
            with the input's residency falls back to the host with a notice.

    Args:
        a: The matrix at depth `0`.
        b: The matrix at depth `1`.

    Returns:
        A new `(rows, cols, 2)` tensor on `a`'s device.

    Raises:
        If reading or allocating fails, or when a host fallback runs under the
        `"raise"` fallback policy.
    """
    comptime dtype = A.dtype
    comptime rows = dim[A, 0]
    comptime cols = dim[A, 1]
    if _check_device[A, gpu](a) and _check_device[B, gpu](b):
        comptime if gpu:
            return _join2(
                a,
                b,
                Static[A.dtype, dim[A, 0], dim[A, 1], 2]._static_layout(),
                dim[A, 0] * dim[A, 1],
                1,
                1,
                1,
            )
    else:
        _notice[gpu]("dstack")
    var a_values = a.to_host()
    var b_values = b.to_host[A.dtype]()
    var values = List[Scalar[dtype]](length=rows * cols * 2, fill=0)
    for i in range(rows * cols):
        values[2 * i] = a_values[i]
        values[2 * i + 1] = b_values[i]
    return Static[dtype, rows, cols, 2](values^, a.context())


def rot90[
    T: TensorLike,
    k: Int = 1,
    gpu: Bool = False,
](a: T) raises -> Static[T.dtype, dim[T, 1], dim[T, 0]] where (
    k == 1 or k == 3 and T.LayoutType.rank == 2 and T.LayoutType.all_dims_known
):
    """A matrix rotated `90 * k` degrees counterclockwise, for an odd `k`.
    `numpy.rot90`.

    `k` is a compile-time parameter, and **must be one of `0`, `1`, `2` or
    `3`**. Both halves of that are forced. It has to be a parameter because
    the result's shape depends on it -- an odd number of quarter turns
    swaps the extents and an even one does not, so the two cases cannot
    share a return type, and this overload is the odd one. And it has to be
    already reduced because `where` cannot evaluate `%` in this Mojo
    (`findings.mdc`), so `k % 4 == 1` is not a constraint the compiler can
    discharge. NumPy reduces a larger or negative `k` itself; here a caller
    writing a literal writes the reduced one, and `k = 3` is the single
    clockwise turn that `k = -1` would mean there.

    Parameters:
        T: The type of `a`, a compile-time-shaped matrix.
        k: The number of counterclockwise quarter turns, `1` or `3` for this
            overload; `1` by default.
        gpu: Whether to run on the device; `False` by default, and a mismatch
            with the input's residency falls back to the host with a notice.

    Args:
        a: The `rows x cols` matrix to rotate.

    Returns:
        A new `cols x rows` tensor holding the rotation, on `a`'s device.

    Raises:
        If reading or allocating fails, or when a host fallback runs under the
        `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime rows = dim[T, 0]
    comptime cols = dim[T, 1]
    if _check_device[T, gpu](a):
        comptime if gpu:
            comptime kind = "rot1" if k == 1 else "rot3"
            return _flat_map[kind](
                a, Static[dtype, cols, rows]._static_layout(), cols
            )
    else:
        _notice[gpu]("rot90")
    var source = a.to_host()
    var values = List[Scalar[dtype]](length=rows * cols, fill=0)
    for r in range(rows):
        for c in range(cols):
            # One counterclockwise turn sends (r, c) to (cols - 1 - c, r);
            # three turns is the same map run backwards, (c, rows - 1 - r).
            comptime if k == 1:
                values[(cols - 1 - c) * rows + r] = source[r * cols + c]
            else:
                values[c * rows + (rows - 1 - r)] = source[r * cols + c]
    return Static[dtype, cols, rows](values^, a.context())


def rot90[
    T: TensorLike,
    k: Int = 1,
    gpu: Bool = False,
](a: T) raises -> Static[T.dtype, dim[T, 0], dim[T, 1]] where (
    k == 0 or k == 2 and T.LayoutType.rank == 2 and T.LayoutType.all_dims_known
):
    """A matrix rotated `90 * k` degrees counterclockwise, for an even `k`.
    `numpy.rot90`.

    Two quarter turns reverse both axes; zero turns is a copy. The shape is
    unchanged, which is why this is a separate overload from the odd case
    above -- see it for why `k` is a parameter and why it must already be
    in `0 .. 3`.

    Parameters:
        T: The type of `a`, a compile-time-shaped matrix.
        k: The number of counterclockwise quarter turns, `0` or `2` for this
            overload.
        gpu: Whether to run on the device; `False` by default, and a mismatch
            with the input's residency falls back to the host with a notice.

    Args:
        a: The matrix to rotate.

    Returns:
        A new tensor of `a`'s shape holding the rotation, on `a`'s device.

    Raises:
        If reading or allocating fails, or when a host fallback runs under the
        `"raise"` fallback policy.
    """
    comptime dtype = T.dtype
    comptime rows = dim[T, 0]
    comptime cols = dim[T, 1]
    if _check_device[T, gpu](a):
        comptime if gpu:
            comptime if k == 0:
                return _same_order(
                    a, Static[dtype, rows, cols]._static_layout()
                )
            else:
                return _flat_map["rot2"](
                    a, Static[dtype, rows, cols]._static_layout(), cols
                )
    else:
        _notice[gpu]("rot90")
    var source = a.to_host()
    var values = List[Scalar[dtype]](length=rows * cols, fill=0)
    for r in range(rows):
        for c in range(cols):
            comptime if k == 0:
                values[r * cols + c] = source[r * cols + c]
            else:
                values[(rows - 1 - r) * cols + (cols - 1 - c)] = source[
                    r * cols + c
                ]
    return Static[dtype, rows, cols](values^, a.context())


def hstack[
    A: TensorLike,
    B: TensorLike,
    gpu: Bool = False,
](a: A, b: B) raises -> Static[
    A.dtype, dim[A, 0], dim[A, 1] + dim[B, 1]
] where (
    A.LayoutType.rank == 2
    and A.LayoutType.all_dims_known
    and B.dtype == A.dtype
    and B.LayoutType.rank == 2
    and B.LayoutType.all_dims_known
    and dim[B, 0] == dim[A, 0]
):
    """Two matrices joined along their columns. `numpy.hstack`.

    Parameters:
        A: The type of `a`, a compile-time-shaped matrix.
        B: The type of `b`, a matrix of `a`'s dtype and row count.
        gpu: Whether to run on the device; `False` by default, and a mismatch
            with the input's residency falls back to the host with a notice.

    Args:
        a: The leading columns.
        b: The trailing columns.

    Returns:
        A new `(rows, cols_a + cols_b)` tensor on `a`'s device.

    Raises:
        If reading or allocating fails, or when a host fallback runs under the
        `"raise"` fallback policy.
    """
    comptime dtype = A.dtype
    comptime rows = dim[A, 0]
    comptime cols_a = dim[A, 1]
    comptime cols_b = dim[B, 1]
    if _check_device[A, gpu](a) and _check_device[B, gpu](b):
        comptime if gpu:
            return _join2(
                a,
                b,
                Static[
                    A.dtype, dim[A, 0], dim[A, 1] + dim[B, 1]
                ]._static_layout(),
                dim[A, 0],
                dim[A, 1],
                dim[B, 1],
                1,
            )
    else:
        _notice[gpu]("hstack")
    var a_values = a.to_host()
    var b_values = b.to_host[A.dtype]()
    var values = List[Scalar[dtype]](length=rows * (cols_a + cols_b), fill=0)
    for r in range(rows):
        for c in range(cols_a):
            values[r * (cols_a + cols_b) + c] = a_values[r * cols_a + c]
        for c in range(cols_b):
            values[r * (cols_a + cols_b) + cols_a + c] = b_values[
                r * cols_b + c
            ]
    return Static[dtype, rows, cols_a + cols_b](values^, a.context())


def _format_axis[
    dtype: DType
](
    values: List[Scalar[dtype]],
    extents: List[Int],
    strides: List[Int],
    rank: Int,
    axis: Int,
    offset: Int,
    precision: Int,
    edge_items: Int,
    truncate: Bool,
) -> String:
    """One axis of `_format_tensor` below, recursing into the next.

    `values` is row-major, so an element's position is `offset` plus the
    index along this axis times `strides[axis]`, and the innermost axis
    reads elements while every outer one reads sub-blocks.

    Separators follow NumPy: a comma, then `rank - 1 - axis` newlines, so
    rows of a matrix sit on consecutive lines and the 2-D blocks of a
    rank-3 tensor are separated by a blank one. The indent that follows
    lines each nested bracket up under the one that opened it.
    """
    if axis == rank:
        return _format_one(values[offset], precision)

    var extent = extents[axis]
    var stride = strides[axis]
    var elide = truncate and extent > 2 * edge_items

    var separator = String(",")
    for _ in range(rank - 1 - axis):
        separator += "\n"
    if rank - 1 - axis == 0:
        separator += " "
    else:
        for _ in range(axis + 1):
            separator += " "

    var out = String("[")
    var first = True
    for i in range(extent):
        if elide and i == edge_items:
            out += separator + "..."
        if elide and i >= edge_items and i < extent - edge_items:
            continue
        if not first:
            out += separator
        first = False
        out += _format_axis(
            values,
            extents,
            strides,
            rank,
            axis + 1,
            offset + i * stride,
            precision,
            edge_items,
            truncate,
        )
    out += "]"
    return out^


def _format_tensor[
    T: TensorLike
](a: T, precision: Int, threshold: Int, edge_items: Int,) raises -> String:
    comptime LayoutType = T.LayoutType
    comptime rank = LayoutType.rank
    var extents = List[Int](capacity=rank)
    for d in range(rank):
        extents.append(a.dim_at(d))

    # Row-major strides over the *shape*, not the layout: `to_host` has
    # already flattened whatever strides the tensor itself carried.
    var strides = List[Int](length=rank, fill=1)
    for d in range(rank - 2, -1, -1):
        strides[d] = strides[d + 1] * extents[d + 1]

    return _format_axis(
        a.to_host(),
        extents,
        strides,
        rank,
        0,
        0,
        precision,
        edge_items,
        a.size() > threshold,
    )


def _round_to[dtype: DType](x: Scalar[dtype], precision: Int) -> Scalar[dtype]:
    """Round `x` to `precision` decimal digits, half-away-from-zero.

    An approximation, not `Python`'s exact `%.4f` truncation -- the
    rounded value is still a `dtype` float, and its default `String`
    conversion (shortest round-trippable representation) occasionally
    shows one digit more or fewer than `precision` when the rounded value
    itself isn't exactly representable in binary. Good enough for a
    convenience printer; not a claim of exact fixed-point formatting.
    """
    var scale = Scalar[dtype](10.0) ** Scalar[dtype](precision)
    var sign = Scalar[dtype](1) if x >= 0 else Scalar[dtype](-1)
    var shifted = x * scale + sign * Scalar[dtype](0.5)
    return Scalar[dtype](Int64(shifted)) / scale


def _format_one[dtype: DType](x: Scalar[dtype], precision: Int) -> String:
    """One element, rounded for display.

    Rounding is only meaningful for a float; an integer or boolean tensor
    prints its elements as they are. Without the split, `print` on a
    `Static[DType.int32, ...]` was a *compile* error rather than a missing
    feature, because `_round_to`'s `10.0 ** precision` requires a
    floating-point SIMD.
    """
    comptime if dtype.is_floating_point():
        return String(_round_to(x, precision))
    else:
        return String(x)


# --------------------------------------------------------------------------
# The seam between the two array types
# --------------------------------------------------------------------------
#
# Lifting works at any conformer, since `FloatLike` builds a value from a
# `Float64`. Lowering has to name one, because the trait offers no way back
# out. Three ship -- `SIMD`, `Dual`, `Gradient` -- the set whose components
# are each themselves a tensor; `Interval`, `Complex`, `Compensated` and
# `Decimal` lower by taking the component wanted at `SIMD` first.


def to_array[
    T: FloatLike, X: TensorLike
](a: X) raises -> Array[T, X.LayoutType.static_product]:
    """`a`'s elements as an `Array` of `T`, row-major.

    The lift into the conformer layer: `numax.linalg`'s matrices and
    vectors, `numax.signal`'s sequences and `numax.interpolate`'s nodes are
    all `Array[T, n]`. `T` is whatever the caller wants the result computed
    at -- `SIMD` for a plain answer, `Dual` for a derivative, `Compensated`
    for precision -- and each element arrives through `T.constant`, so a
    `Dual` lifted this way carries a zero derivative until the caller seeds
    one.

    One definition covers every rank, since an `Array` is flat and only the
    element count matters: a rank-1 `n` and a square `n*n` both land where
    `numax.linalg` expects them, and a rank-3 tensor lifts too.

    The shape has to be compile-time -- an `Array`'s length is a parameter,
    so there is nothing to read a run-time extent into. A run-time-shaped
    tensor does not raise here, it fails to compile: its `static_product`
    is negative and an `Array` of negative length is rejected outright.
    Name the shape with `as_static` first.

    Parameters:
        T: The `FloatLike` conformer each element is built as.
        X: The type of `a`, with a compile-time shape.

    Args:
        a: The tensor to lift.

    Returns:
        An `Array[T, n]` of `a`'s `n` elements in row-major order, each built
        through `T.constant`.

    Raises:
        If reading `a` back to the host fails.
    """
    comptime LayoutType = X.LayoutType
    comptime n = LayoutType.static_product
    var values = a.to_host()
    var out = Array[T, n](fill=T.constant(0.0))
    for i in range(n):
        out[i] = T.constant(Float64(values[i]))
    return out^


def to_tensor[
    dtype: DType, *dims: Int
](
    a: Array[Scalar[dtype], _LayoutOf[*dims].static_product],
    ctx: DeviceContext.Optional = DeviceContext.NoneValue,
) raises -> Static[dtype, *dims]:
    """A `Tensor` of the named shape holding `a`'s elements, row-major.

    The way back down from the `Array` layer to `Tensor`. The shape is named
    rather than inferred because an `Array` is flat: an
    `Array[Float64, 4]` is as good a 2x2 as it is a rank-1 of four, and
    only the caller knows which was meant.

    Parameters:
        dtype: The element type.
        dims: The result's compile-time extents, whose product is `a`'s length.

    Args:
        a: The scalar values to lower, row-major.
        ctx: The device to allocate on; the host when absent.

    Returns:
        A new `Static` tensor of shape `dims` holding `a`'s values.

    Raises:
        If allocating or filling the buffer on the device fails.
    """
    comptime n = _LayoutOf[*dims].static_product
    var values = List[Scalar[dtype]](capacity=n)
    for i in range(n):
        values.append(a[i])
    return Static[dtype, *dims](values^, _context(ctx))


def to_tensor[
    dtype: DType, *dims: Int
](
    a: Array[Dual[Scalar[dtype]], _LayoutOf[*dims].static_product],
    ctx: DeviceContext.Optional = DeviceContext.NoneValue,
) raises -> Tuple[
    Static[dtype, *dims], Static[dtype, *dims]
] where dtype.is_floating_point():
    """`a`'s values and its derivatives, as two tensors of the named shape.

    A forward-mode pass over the `Array` tier produces both halves at once
    and there is no reason to throw one away, so the pair is the return
    value rather than two calls: factor a seeded matrix with
    `numax.linalg.cholesky` at `Dual[Scalar[dtype]]` and this lowers
    the factor and `d(factor)/dt` in the seeded direction together.

    One value rather than two `mut` destinations, the shape
    `numax.fft`'s `Spectrum` already uses: `var got = to_tensor[...](a)`
    and then `got[0]`, `got[1]`.

    Parameters:
        dtype: The floating-point element type.
        dims: The result's compile-time extents, whose product is `a`'s length.

    Args:
        a: The dual numbers to lower, row-major.
        ctx: The device to allocate on; the host when absent.

    Returns:
        The values and the derivatives, as two `Static` tensors of shape `dims`.

    Raises:
        If allocating or filling the buffer on the device fails.
    """
    comptime n = _LayoutOf[*dims].static_product
    var values = List[Scalar[dtype]](capacity=n)
    var derivs = List[Scalar[dtype]](capacity=n)
    for i in range(n):
        values.append(a[i].value)
        derivs.append(a[i].deriv)
    var context = _context(ctx)
    return (
        Static[dtype, *dims](values^, context),
        Static[dtype, *dims](derivs^, context),
    )


def to_tensor[
    dtype: DType, n_vars: Int, *dims: Int
](
    a: Array[Gradient[Scalar[dtype], n_vars], _LayoutOf[*dims].static_product],
    ctx: DeviceContext.Optional = DeviceContext.NoneValue,
) raises -> Tuple[
    Static[dtype, *dims],
    Static[dtype, n_vars * _LayoutOf[*dims].static_product],
] where dtype.is_floating_point():
    """`a`'s values at the named shape, and its partials flat.

    The partials are **rank 1**, `n_vars * product(dims)` elements in
    `(variable, element)` row-major order: partial `j` of element `i` is at
    `j * product(dims) + i`, so the whole gradient with respect to variable
    `j` is the contiguous run starting at `j * product(dims)`. A
    `Static[dtype, n_vars, *dims]` would say the same thing in the type and
    does not compile -- a parameter ahead of a variadic unpack is `invalid
    unpack in non-variadic parameter binding` at Mojo 1.0 -- so the order is
    documented here instead. `reshape` it once the rank matters.

    `n_vars` comes ahead of the shape for the same reason: it has to be
    named before the variadic, so a 2x2 of two-variable gradients lowers as
    `to_tensor[dtype, 2, 2, 2](g)`.

    The pair is read through the tuple rather than unpacked, as the `Dual`
    overload above documents.

    Parameters:
        dtype: The floating-point element type.
        n_vars: The number of variables each gradient carries.
        dims: The result's compile-time extents, whose product is `a`'s length.

    Args:
        a: The gradient numbers to lower, row-major.
        ctx: The device to allocate on; the host when absent.

    Returns:
        The values at shape `dims`, and the partials as a rank-1 tensor of
        `n_vars * product(dims)` elements in `(variable, element)` order.

    Raises:
        If allocating or filling the buffer on the device fails.
    """
    comptime n = _LayoutOf[*dims].static_product
    var values = List[Scalar[dtype]](capacity=n)
    for i in range(n):
        values.append(a[i].value)

    var partials = List[Scalar[dtype]](capacity=n_vars * n)
    for j in range(n_vars):
        for i in range(n):
            partials.append(a[i].grad[j])

    var context = _context(ctx)
    return (
        Static[dtype, *dims](values^, context),
        Static[dtype, n_vars * n](partials^, context),
    )


def to_tensor[
    dtype: DType, *dims: Int
](
    a: Array[Complex[Scalar[dtype]], _LayoutOf[*dims].static_product],
    ctx: DeviceContext.Optional = DeviceContext.NoneValue,
) raises -> Tuple[
    Static[dtype, *dims], Static[dtype, *dims]
] where dtype.is_floating_point():
    """`a`'s real and imaginary parts as a `(re, im)` pair of `Static` tensors.

    Directly feeds `ComplexTensor(re^, im^)` or any real-valued MAX kernel.

    Parameters:
        dtype: The floating-point element type.
        dims: The result's compile-time extents, whose product is `a`'s length.

    Args:
        a: Complex array elements, row-major.
        ctx: The device to allocate on; the host when absent.

    Returns:
        `(re, im)` as two `Static[dtype, *dims]` tensors.

    Raises:
        If allocating or filling the device buffers fails.
    """
    comptime n = _LayoutOf[*dims].static_product
    var re = List[Scalar[dtype]](capacity=n)
    var im = List[Scalar[dtype]](capacity=n)
    for i in range(n):
        re.append(a[i].re)
        im.append(a[i].im)
    var context = _context(ctx)
    return (
        Static[dtype, *dims](re^, context),
        Static[dtype, *dims](im^, context),
    )


def to_tensor[
    dtype: DType, *dims: Int
](
    a: Array[Interval[Scalar[dtype]], _LayoutOf[*dims].static_product],
    ctx: DeviceContext.Optional = DeviceContext.NoneValue,
) raises -> Tuple[
    Static[dtype, *dims], Static[dtype, *dims]
] where dtype.is_floating_point():
    """`a`'s interval bounds as a `(lo, hi)` pair of `Static` tensors.

    Parameters:
        dtype: The floating-point element type.
        dims: The result's compile-time extents, whose product is `a`'s length.

    Args:
        a: Interval array elements, row-major.
        ctx: The device to allocate on; the host when absent.

    Returns:
        `(lo, hi)` as two `Static[dtype, *dims]` tensors.

    Raises:
        If allocating or filling the device buffers fails.
    """
    comptime n = _LayoutOf[*dims].static_product
    var lo = List[Scalar[dtype]](capacity=n)
    var hi = List[Scalar[dtype]](capacity=n)
    for i in range(n):
        lo.append(a[i].lo)
        hi.append(a[i].hi)
    var context = _context(ctx)
    return (
        Static[dtype, *dims](lo^, context),
        Static[dtype, *dims](hi^, context),
    )


def to_tensor[
    dtype: DType, *dims: Int
](
    a: Array[Compensated[dtype, 1], _LayoutOf[*dims].static_product],
    ctx: DeviceContext.Optional = DeviceContext.NoneValue,
) raises -> Tuple[
    Static[dtype, *dims], Static[dtype, *dims]
] where dtype.is_floating_point():
    """`a`'s double-double `(value, error)` components as two `Static` tensors.

    Parameters:
        dtype: The floating-point element type.
        dims: The result's compile-time extents, whose product is `a`'s length.

    Args:
        a: Compensated (double-double) array elements, row-major.
        ctx: The device to allocate on; the host when absent.

    Returns:
        `(value, error)` as two `Static[dtype, *dims]` tensors.

    Raises:
        If allocating or filling the device buffers fails.
    """
    comptime n = _LayoutOf[*dims].static_product
    var values = List[Scalar[dtype]](capacity=n)
    var errors = List[Scalar[dtype]](capacity=n)
    for i in range(n):
        values.append(a[i].value)
        errors.append(a[i].error)
    var context = _context(ctx)
    return (
        Static[dtype, *dims](values^, context),
        Static[dtype, *dims](errors^, context),
    )


def slice[
    T: TensorLike,
](a: T, s: Slice) raises -> Dynamic[T.dtype, T.LayoutType.rank]:
    """Slice `a` along axis 0 with an arbitrary nonzero step, including
    negative steps (`Slice(None, None, -1)` reverses axis 0).

    Returns an owned `Dynamic` tensor on `a`'s device.
    """
    comptime dtype = T.dtype
    comptime rank = T.LayoutType.rank
    var n0 = a.dim_at(0)
    var resolved = s.indices(n0)
    var start = resolved[0]
    var stop = resolved[1]
    var step = resolved[2]
    var count0 = 0
    if step > 0 and stop > start:
        count0 = (stop - start + step - 1) // step
    elif step < 0 and start > stop:
        count0 = (start - stop - step - 1) // (-step)

    var extents = List[Int](capacity=rank)
    extents.append(count0)
    var inner = 1
    for d in range(1, rank):
        var e = a.dim_at(d)
        extents.append(e)
        inner *= e

    var total = count0 * inner
    var out = Dynamic[dtype, rank]._uninitialized(
        a.context(), row_major(_dyn_shape_from[rank](extents))
    )
    if total == 0:
        return out^

    var vals = a.to_host()
    var res = List[Scalar[dtype]](capacity=total)
    for k in range(count0):
        var src_row = (start + k * step) * inner
        for j in range(inner):
            res.append(vals[src_row + j])
    out.copy_from_host(res)
    return out^


def _broadcast_to_shape[
    T: TensorLike, rank: Int
](a: T, target: List[Int]) raises -> Dynamic[T.dtype, rank]:
    comptime dtype = T.dtype
    var src_extents = _extents_of(a)
    var src_strides = _stretch_strides(src_extents, _strides_of(a), rank)
    comptime if _HAS_AUTO_GPU and dtype != DType.float64:
        if not a.on_host():
            return _broadcast_gather[rank](a, target, src_strides)
    var count = 1
    for d in range(rank):
        count *= target[d]
    var values = a.to_host()
    var out = List[Scalar[dtype]](capacity=count)
    for flat in range(count):
        var rem = flat
        var src = 0
        for d in range(rank - 1, -1, -1):
            var idx = rem % target[d]
            rem //= target[d]
            src += idx * src_strides[d]
        out.append(values[src])
    return Dynamic[dtype, rank](
        row_major(_dyn_shape_from[rank](target)), out^, a.context()
    )


def broadcast_arrays[
    A: TensorLike,
    B: TensorLike,
](a: A, b: B) raises -> Tuple[
    Dynamic[A.dtype, _BroadcastRank[A.LayoutType, B.LayoutType]],
    Dynamic[B.dtype, _BroadcastRank[A.LayoutType, B.LayoutType]],
]:
    """Broadcast two tensors against each other, returning the pair as a
    move-only tuple (`var ba, bb = broadcast_arrays(a, b)`).
    `numpy.broadcast_arrays`.
    """
    comptime out_rank = _BroadcastRank[A.LayoutType, B.LayoutType]
    var agreed = broadcast_shapes(_extents_of(a), _extents_of(b))
    var ba = _broadcast_to_shape[A, out_rank](a, agreed)
    var bb = _broadcast_to_shape[B, out_rank](b, agreed)
    return (ba^, bb^)


def put_mask[
    dtype: DType,
    L: TensorLayout,
    M: TensorLike,
](mut a: Tensor[dtype, L], mask: M, value: Scalar[dtype]) raises:
    """In-place conditional assignment: set `a[i] = value` wherever `mask[i]`
    is nonzero. `numpy.putmask` (scalar value form).
    """
    var n = a.size()
    if mask.size() != n:
        raise Error(
            "put_mask: mask has ",
            mask.size(),
            " elements for tensor of ",
            n,
            " elements",
        )
    if n == 0:
        return
    var vals = a.to_host()
    var mvals = mask.to_host()
    var zero = Scalar[M.dtype](0)
    for i in range(n):
        if mvals[i] != zero:
            vals[i] = value
    a.copy_from_host(vals)


def set_at[
    dtype: DType,
    L: TensorLayout,
    I: TensorLike,
    V: TensorLike,
](mut a: Tensor[dtype, L], indices: I, values: V) raises where (
    I.dtype.is_integral() and V.dtype == dtype
):
    """In-place scatter-update: set flat element `a[indices[k]] = values[k]`
    for each `k`. Negative indices count from the end of `a`.
    """
    var k_len = indices.size()
    if values.size() != k_len:
        raise Error(
            "set_at: ",
            k_len,
            " indices for ",
            values.size(),
            " values",
        )
    var n = a.size()
    var dst = a.to_host()
    var idx = indices.to_host()
    var src = values.to_host()
    for k in range(k_len):
        var pos = Int(idx[k])
        if pos < 0:
            pos += n
        if pos < 0 or pos >= n:
            raise Error(
                "set_at: index ", pos, " is out of range for ", n, " elements"
            )
        dst[pos] = src[k].cast[dtype]()
    a.copy_from_host(dst)
