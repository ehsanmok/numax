"""One launch policy for the NumPy-named surface over `Tensor`.

The surface modules -- `numax.core.elementwise`, `numax.core.ops` and
`numax.core.logic` -- name the operations. This module owns the single
question they all have to answer: given a tensor, a per-element `op` and a
`gpu: Bool`, where does the work run and how is it driven. It is private
because no *caller* of numax should have to know the answer. **Tier 2**:
it branches on residency and size at run time, and hands tier-1 `op`s to
the device or to a host walk.

Four of its pieces are shared past `numax.core`, and deliberately:
`numax.stats.statistics` takes `_check_device`, `_notice`, `_flat` and
`_dense` so that its monoid reductions answer a host/device mismatch the
same way the elementwise surface does -- one policy, written once, rather
than a second one that drifts. What does not leave is the drivers.

The drivers are `unary`, `unary_to`, `binary`, `binary_to`,
`binary_scalar`, `broadcast_binary` and `broadcast_binary_to`. Each builds
its destination with `Tensor._uninitialized` -- sound because the launch
that follows writes every element -- flattens both operands to rank 1 over
their own buffer pointers, and hands one capturing body to `_launch`.

`_launch` is the whole policy:

- `gpu=True` runs `max.algorithm.elementwise[target="gpu"]`, one element per
  thread unless the program was built with `-D NUMAX_GPU_LANES=<n>`.
  `elementwise` computes its grid from a run-time `Coord`, so a
  run-time-shaped `Dynamic` launches exactly as a `Static` does; that is
  why there is one signature per driver and no static/runtime doubling.
- `gpu=False` below `_THREADED_FROM` elements is a serial SIMD loop. Thread
  dispatch loses on small inputs (`numax/core/functional.mojo` measures the
  crossover near a quarter of a million elements), and the NumPy-named
  surface is mostly called on small tensors.
- `gpu=False` at or above it is `elementwise[target="cpu"]`, which is
  `map_threaded`'s walk: every core, at the native SIMD width.

`elementwise` rather than `enqueue_function` for the reason
`.cursor/rules/findings.mdc` records: a kernel carrying a layout `where`
clause cannot be named inside `enqueue_function` from generic code.

**The device gate.** A driver -- or any routine that borrows
`_check_device`/`_notice` -- asked for a target the tensor's memory does
not live on runs the old host walk -- `to_host`, a scalar loop, rebuild --
and prints one line to `stderr` naming the spelling that would not have.
That is a deliberate fallback rather than a raise: `exp(a)` on a GPU tensor
keeps working and keeps returning the right answer, which is what it did
before this module existed. The fallback is proven by
`examples/advanced/unified_tensor_gpu.mojo` and deliberately has no test:
naming `gpu=True` compiles a device kernel, which stops with `Unknown GPU
architecture detected` on the GPU-less runners CI uses.

No driver calls `ctx.synchronize()`. The launches are stream-ordered and
`Tensor.to_host` maps, which orders against them.
"""

from std.math import sqrt
from std.memory import bitcast
from std.os import getenv, setenv
from std.sys.defines import get_defined_int, is_defined
from layout import Coord, TileTensor, coord_to_index_list
from layout.layout import row_major, TensorLayout
from layout.tile_tensor import DefaultEngine
from max.algorithm.functional import elementwise as _max_elementwise
from max.algorithm.functional import parallelize
from linalg.matmul import matmul as _raw_max_matmul
from linalg.utils import ElementwiseEpilogueFn
from max.gpu.host import DeviceBuffer, DeviceContext
from std.sys import has_accelerator, stderr
from std.sys.info import num_physical_cores, simd_width_of
from std.utils import IndexList

from .tensorlike import TensorLike, is_row_major
from .tensor import (
    Dynamic,
    Tensor,
    _dyn_shape_from,
    _extents_of,
    _stretch_strides,
    _strides_of,
    broadcast_shapes,
)


comptime _THREADED_FROM = 1 << 16
"""Element count at which the host path switches from a serial SIMD loop to
`elementwise[target="cpu"]`.

Provisional: thread dispatch is measured to lose below roughly a quarter of
a million elements in `numax/core/functional.mojo`, and this is the conservative
power of two below that. Retuned against `bench/bench_core_surface.mojo`.
"""


@always_inline
def _target[gpu: Bool]() -> StaticString:
    """`elementwise`'s target string for numax's `gpu: Bool` parameter."""
    return "gpu" if gpu else "cpu"


def _expect_target[target: StaticString](context: DeviceContext) raises:
    """Raise if `context` is not of the kind `target` launches on.

    MAX aborts the process when a host launch is handed a device context.
    Every numax launch passes through here first, so a routine left at
    `gpu=False` on a device tensor fails with an error a caller can catch.
    The check is one string comparison per launch.
    """
    if (context.api() == "cpu") == (target != "gpu"):
        return
    comptime if target == "gpu":
        raise Error(
            "numax: gpu=True was asked of a tensor on the host; build it on a"
            " `DeviceContext()` or move it with `.gpu(ctx)`"
        )
    else:
        raise Error(
            "numax: this routine runs on the host unless told otherwise, and"
            " its tensor is on a device; pass gpu=True (float32 only, for the"
            " routines built on `matmul`), or move the tensor with `.cpu()`"
        )


@always_inline
def elementwise[
    FuncType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int = 1](Coord) -> None,
    //,
    simd_width: Int,
    target: StaticString = "cpu",
    _trace_description: StaticString = "elementwise",
](func: FuncType, shape: Coord, context: DeviceContext) raises:
    """Target-dispatched wrapper over MAX 26.8's `max.algorithm.elementwise`.

    MAX 26.8 moved target selection from a `target: StaticString` parameter to
    `DeviceContext`'s compile-time `target` parameter. Because numax's `Tensor`
    erases `DeviceContext` to `DeviceContext.Unknown` so one tensor type covers
    both CPU and GPU, this wrapper rebinds the context to `DeviceContext[]` or
    `DeviceContext.CPU` based on `target`, after `_expect_target` has checked
    that it is one.
    """
    _expect_target[target](context)
    comptime if target == "gpu":
        _max_elementwise[simd_width, _trace_description=_trace_description](
            func, shape, rebind_var[DeviceContext[]](context)
        )
    else:
        _max_elementwise[simd_width, _trace_description=_trace_description](
            func, shape, rebind_var[DeviceContext.CPU](context)
        )


@always_inline
def _max_matmul[
    transpose_a: Bool = False,
    transpose_b: Bool = False,
    target: StaticString = "cpu",
    use_tf32: Bool = True,
](
    c: TileTensor[mut=True, address_space=.generic, ...],
    a: TileTensor[address_space=.generic, ...],
    b: TileTensor[address_space=.generic, ...],
    ctx: DeviceContext,
) raises:
    """Target-dispatched wrapper over MAX 26.8's `linalg.matmul.matmul`."""
    _expect_target[target](ctx)
    comptime if target == "gpu":
        _raw_max_matmul[
            transpose_a=transpose_a,
            transpose_b=transpose_b,
            use_tf32=use_tf32,
        ](c, a, b, rebind_var[DeviceContext[]](ctx))
    else:
        _raw_max_matmul[
            transpose_a=transpose_a,
            transpose_b=transpose_b,
            use_tf32=use_tf32,
        ](c, a, b, rebind_var[DeviceContext.CPU](ctx))


@always_inline
def _max_matmul[
    EpilogueFnType: ElementwiseEpilogueFn,
    //,
    *,
    transpose_a: Bool = False,
    transpose_b: Bool = False,
    target: StaticString = "cpu",
    use_tf32: Bool = True,
](
    c: TileTensor[mut=True, address_space=.generic, ...],
    a: TileTensor[address_space=.generic, ...],
    b: TileTensor[address_space=.generic, ...],
    epilogue_fn: EpilogueFnType,
    ctx: DeviceContext,
) raises:
    """Target-dispatched epilogue wrapper over MAX 26.8's `linalg.matmul.matmul`.
    """
    _expect_target[target](ctx)
    comptime if target == "gpu":
        _raw_max_matmul[
            transpose_a=transpose_a,
            transpose_b=transpose_b,
            use_tf32=use_tf32,
        ](c, a, b, epilogue_fn, rebind_var[DeviceContext[]](ctx))
    else:
        _raw_max_matmul[
            transpose_a=transpose_a,
            transpose_b=transpose_b,
            use_tf32=use_tf32,
        ](c, a, b, epilogue_fn, rebind_var[DeviceContext.CPU](ctx))


@always_inline
def _tf32_high[
    width: SIMDLength
](x: SIMD[DType.float32, width]) -> SIMD[DType.float32, width]:
    """`x` rounded to TF32's ten stored mantissa bits; `x - _tf32_high(x)`
    is then exact and has at most twelve."""
    var bits = bitcast[DType.uint32, width](x)
    return bitcast[DType.float32, width]((bits + 0x1000) & 0xFFFFE000)


struct _Split[transpose_b: Bool](Movable):
    """The operands of `_precise_matmul`, each split and laid side by side."""

    comptime View = TileTensor[
        DType.float32,
        type_of(row_major(Coord(0, 0))),
        MutUntrackedOrigin,
        Engine=DefaultEngine[element_width=1],
    ]

    var a: DeviceBuffer[DType.float32]
    var b: DeviceBuffer[DType.float32]
    var m: Int
    var k: Int
    var n: Int

    def __init__(
        out self,
        a: TileTensor[address_space=.generic, ...],
        b: TileTensor[address_space=.generic, ...],
        ctx: DeviceContext,
    ) raises:
        comptime f32 = DType.float32
        var m = Int(a.dim[0]())
        var k = Int(a.dim[1]())
        var n = Int(b.dim[0]()) if Self.transpose_b else Int(b.dim[1]())
        var dev = rebind_var[DeviceContext[]](ctx)
        self.a = dev.enqueue_create_buffer[f32](m * 3 * k)
        self.b = dev.enqueue_create_buffer[f32](n * 3 * k)
        self.m = m
        self.k = k
        self.n = n
        var wide_a = self.left()
        var wide_b = self.right()

        @always_inline
        def split_a[
            w: Int, alignment: Int = 1
        ](at: Coord) {var a, var wide_a, var k}:
            var j = Int(at[1].value())
            var x = rebind[Float32](a[Coord(at[0], j % k)])
            var high = _tf32_high(x)
            wide_a.store[1](at, high if j < 2 * k else x - high)

        elementwise[simd_width=1, target="gpu"](split_a, Coord(m, 3 * k), ctx)

        @always_inline
        def split_b[
            w: Int, alignment: Int = 1
        ](at: Coord) {var b, var wide_b, var k}:
            var i = Int(at[0].value())
            var j = Int(at[1].value())
            var deep = j if Self.transpose_b else i
            var x = rebind[Float32](
                b[Coord(i, j % k)] if Self.transpose_b else b[Coord(i % k, j)]
            )
            var high = _tf32_high(x)
            var low = deep >= k and deep < 2 * k
            wide_b.store[1](at, x - high if low else high)

        elementwise[simd_width=1, target="gpu"](
            split_b,
            Coord(
                n if Self.transpose_b else 3 * k,
                3 * k if Self.transpose_b else n,
            ),
            ctx,
        )

    def left(self) -> Self.View:
        return Self.View(
            ptr=self.a.unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
            layout=row_major(Coord(self.m, 3 * self.k)),
        )

    def right(self) -> Self.View:
        return Self.View(
            ptr=self.b.unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
            layout=row_major(
                Coord(self.n, 3 * self.k) if Self.transpose_b else Coord(
                    3 * self.k, self.n
                )
            ),
        )


def _precise_matmul[
    EpilogueFnType: ElementwiseEpilogueFn,
    //,
    *,
    transpose_b: Bool = False,
    target: StaticString = "cpu",
](
    c: TileTensor[mut=True, address_space=.generic, ...],
    a: TileTensor[address_space=.generic, ...],
    b: TileTensor[address_space=.generic, ...],
    epilogue_fn: EpilogueFnType,
    ctx: DeviceContext,
) raises:
    """`_max_matmul` at `float32` precision on a device
    whose `matmul` multiplies in TF32.

    MAX's default rounds every `float32` operand to ten mantissa bits on
    recent NVIDIA parts, and at 26.8 refuses `use_tf32=False` there. A
    relative error of 2.5e-4 is fine for a product and ruinous inside a
    factorization, where it lands on the matrix still to be eliminated: LU
    on a random system of order 1024 lost every digit.

    Each operand is split into `H + L`, `H` exact in TF32 and `L` at most
    `2^-11` of it, and `A B` is `H H + H L + L H` to `2^-22`. (Measured on
    a B200: 7e-7 at `n = 64` rising to 2e-5 at 2048, against 1e-7 to 8e-7
    for a true `float32` product and 2.6e-4 for TF32. The rise is in how
    the TF32 path sums, and is gone with TF32 off in the driver; keeping
    `L L` does not improve it.) Laid side by
    side along the contracted axis, `[H H L]` and `[H; L; H]`, that is one
    product three times as deep, so every device runs the same code and
    none is asked what it is. One with true `float32` products does the
    extra work for nothing.
    """
    comptime if target == "gpu" and a.dtype == DType.float32:
        var split = _Split[transpose_b](a, b, ctx)
        _max_matmul[transpose_b=transpose_b, target=target](
            c, split.left(), split.right(), epilogue_fn, ctx
        )
        # Freed in queue order, after the product has read them.
        _ = split^
    else:
        _max_matmul[transpose_b=transpose_b, target=target](
            c, a, b, epilogue_fn, ctx
        )


def _precise_matmul[
    *,
    transpose_b: Bool = False,
    target: StaticString = "cpu",
](
    c: TileTensor[mut=True, address_space=.generic, ...],
    a: TileTensor[address_space=.generic, ...],
    b: TileTensor[address_space=.generic, ...],
    ctx: DeviceContext,
) raises:
    """`_precise_matmul` without an epilogue; see that overload. A product
    of one row or one column is not split: MAX sends it to a GEMV that keeps
    `float32`'s precision already."""
    comptime if target == "gpu" and a.dtype == DType.float32:
        if not transpose_b and (c.dim[0]() == 1 or c.dim[1]() == 1):
            _max_matmul[target=target](c, a, b, ctx)
            return
        var split = _Split[transpose_b](a, b, ctx)
        _max_matmul[transpose_b=transpose_b, target=target](
            c, split.left(), split.right(), ctx
        )
        # Freed in queue order, after the product has read them.
        _ = split^
    else:
        _max_matmul[transpose_b=transpose_b, target=target](c, a, b, ctx)


comptime _GPU_LANES = get_defined_int["NUMAX_GPU_LANES", 1]()
"""Elements one device thread handles in an elementwise launch. `mojo build
-D NUMAX_GPU_LANES=8` raises it for the whole program.

`1` is the default because no one value wins everywhere and numax does not
ask which device it has: `1` is fastest or tied on Metal and on an A10G,
while `8` more than doubles a B200's throughput on large arrays.
`docs/performance.md` has the sweep.
"""


@always_inline
def _width[dtype: DType, gpu: Bool]() -> Int:
    """Native SIMD width on the host, `_GPU_LANES` elements per thread on
    the device."""
    comptime if gpu:
        return _GPU_LANES
    else:
        return simd_width_of[dtype]()


comptime _MutOf[o: ImmOrigin] = o.unsafe_mut_cast[True]()
"""`o`, writable: the borrow is unchanged, so a closure that captures a view
at it still keeps the tensor alive."""

comptime _FlatLayout = type_of(row_major(Coord(0)))
"""The rank-1 run-time layout every operand is flattened to."""

comptime _FlatIn[dtype: DType, origin: ImmOrigin] = TileTensor[
    dtype, _FlatLayout, origin, Engine=DefaultEngine[element_width=1]
]
"""A read-only flat view at the borrow it was taken from, so a closure that
captures it keeps the tensor alive."""

comptime _FlatOut[dtype: DType, origin: MutOrigin] = TileTensor[
    dtype, _FlatLayout, origin, Engine=DefaultEngine[element_width=1]
]
"""A writable flat view, for a destination the driver owns."""


def _require_contiguous[T: TensorLike](a: T) raises:
    """Raise unless `a`'s strides are the row-major ones, at run time.

    `is_row_major[T]` settles this at compile time for a static layout. For
    a run-time layout it only checks the stride *types*, which every layout
    `numax` builds satisfies, so a `TensorView` over a strided run-time tile
    would slip through and be flattened wrong; this is the check that
    stops it, O(rank) per launch.
    """
    comptime if T.LayoutType.all_dims_known:
        return
    var expected = 1
    comptime for k in range(T.rank):
        comptime d = T.rank - 1 - k
        if a.dim_at(d) > 1 and a.stride_at(d) != expected:
            raise Error(
                "numax: a strided view cannot be flattened: axis ",
                d,
                " has stride ",
                a.stride_at(d),
                ", expected ",
                expected,
            )
        expected *= a.dim_at(d)


def _flat[
    T: TensorLike, origin: ImmOrigin, //, *, dtype: DType = T.dtype
](ref[origin] a: T) raises -> _FlatIn[dtype, origin] where is_row_major[T]:
    """`a`'s elements as one rank-1 run-time view over the same storage.

    Valid for `Static` and `Dynamic` alike, which is what lets every driver
    have one signature: the flattening is a layout built over the view's
    pointer rather than `coalesce()`, which would need every extent at
    compile time. Immutable, because `a` is borrowed here.

    `dtype` is `T.dtype` unless a caller names it, which the two-operand
    drivers do: with `a: A` and `b: B` under `where A.dtype == B.dtype`,
    the checker still types `b`'s lanes as `Scalar[B.dtype]`, so the second
    view is built at `A.dtype` through a same-width pointer bitcast.
    """
    _require_contiguous(a)
    var v = a.tile()
    return _FlatIn[dtype, origin](
        ptr=v.unsafe_ptr().unsafe_bitcast[Scalar[dtype]](),
        layout=row_major(Coord(a.size())),
    )


def _flat_unchecked[
    T: TensorLike, origin: ImmOrigin, //
](ref[origin] a: T) raises -> _FlatIn[T.dtype, origin]:
    """`_flat` without the compile-time clause, for a caller generic over a
    layout it cannot prove row-major but built row-major itself -- a
    `Tensor` from a numax factory at a symbolic rank. The run-time check
    still refuses a strided view; what is lost is only the compile-time
    refusal."""
    _require_contiguous(a)
    var v = a.tile()
    return _FlatIn[T.dtype, origin](
        ptr=v.unsafe_ptr(),
        layout=row_major(Coord(a.size())),
    )


def _flat_out[
    T: TensorLike, origin: MutOrigin, //
](ref[origin] a: T) raises -> _FlatOut[T.dtype, origin]:
    """`_flat` for a destination, which the driver owns and may write.

    No `is_row_major` clause: every destination is a tensor a driver just
    allocated row-major, at a rank that is sometimes a symbolic
    `_BroadcastRank` the prover cannot tabulate. The run-time check keeps
    the guarantee.
    """
    _require_contiguous(a)
    var v = a.tile()
    return _FlatOut[T.dtype, origin](
        ptr=v.unsafe_ptr(),
        layout=row_major(Coord(a.size())),
    )


comptime _DenseIn[
    dtype: DType, LayoutType: TensorLayout, origin: ImmOrigin
] = TileTensor[dtype, LayoutType, origin, Engine=DefaultEngine[element_width=1]]
"""A read-only view at the tensor's own rank and layout."""


def _dense[
    T: TensorLike, origin: ImmOrigin, //
](ref[origin] a: T) raises -> _DenseIn[T.dtype, T.LayoutType, origin]:
    """`a`'s own layout as a read-only view, whatever the binding.

    At the tensor's rank rather than `_flat`'s rank 1, which is what the
    axis reductions want, since they need the extents. Read-only, so a
    closure may capture two views of one owner, such as the halves of a
    `Spectrum`. Strides are kept, so a strided `TensorView` reads correctly
    here.
    """
    var v = a.tile()
    return _DenseIn[T.dtype, T.LayoutType, origin](
        ptr=v.unsafe_ptr(), layout=v.layout
    )


def _launch[
    FuncType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int = 1](Coord) -> None,
    //,
    gpu: Bool,
    lanes: Int,
](body: FuncType, n: Int, ctx: DeviceContext) raises:
    """Run `body` over `n` elements on the target `gpu` names.

    The three-way policy the module docstring describes. `body` captures its
    operands **by value** (`{var xs, var ys}`): an `imm` capture list
    compiles and silently writes nothing on the device, recorded in
    `findings.mdc`.
    """
    comptime if gpu:
        elementwise[simd_width=lanes, target=_target[gpu]()](
            body, Coord(n), ctx
        )
    else:
        if n >= _THREADED_FROM:
            elementwise[simd_width=lanes, target=_target[gpu]()](
                body, Coord(n), ctx
            )
        else:
            var vec_n = (n // lanes) * lanes
            var i = 0
            while i < vec_n:
                body[lanes](Coord(i))
                i += lanes
            for j in range(vec_n, n):
                body[1](Coord(j))


comptime _SERIAL_WORK = 65536
"""Multiply-adds below which waking even two workers costs more than it saves:
about 25 us, against 30 us of scalar work."""

comptime _TASK_WORK = 2400
"""Multiply-adds one core does in the time one more worker adds to a launch,
about 1.2 us."""


def _tasks(n: Int, work: Int) -> Int:
    """How many CPU tasks `work` multiply-adds over `n` items are worth.

    `k` workers take `work / k` of arithmetic and `_TASK_WORK * k` of
    starting, which is least at the square root of the ratio.
    """
    if work < _SERIAL_WORK:
        return 1
    var best = Int(sqrt(Float64(work // _TASK_WORK)))
    return max(1, min(num_physical_cores(), n, best))


def _parallel[
    Body: ImplicitlyCopyable & def(Int) -> None, //
](body: Body, n: Int, work: Int):
    """`body(i)` for every `i` in `[0, n)`, across cores when `work`, the
    total multiply-adds, is worth it and in order when it is not.

    `parallelize(body, n)` wakes a worker per hardware thread whatever `n`
    is, which measured 770 us a call on a 96-core Xeon in a container capped
    at 100 CPUs, against 25 us for four workers. This names the number of
    workers instead, and gives each one a contiguous range.

    This is for a body whose work per item is large or uneven. `elementwise`
    decides from the element count alone, so it keeps such a loop serial.
    """
    var tasks = _tasks(n, work)
    if tasks == 1:
        for i in range(n):
            body(i)
        return

    def run(task: Int) {imm body, var n, var tasks}:
        for i in range(n * task // tasks, n * (task + 1) // tasks):
            body(i)

    parallelize(run, tasks, tasks)


def _check_device[T: TensorLike, gpu: Bool](a: T) -> Bool:
    """Whether `a`'s storage is where a `gpu`-targeted launch needs it.

    `host_addressable` is true exactly on a CPU context, so the launch and
    the residency agree when the two disagree as booleans.
    """
    return gpu != a.on_host()


comptime _FALLBACK_VARIABLE = "NUMAX_FALLBACK"
"""The environment variable `set_fallback` writes and `_notice` reads:
Mojo has no mutable module-level state, and the process environment is
the one place a policy set in one call is visible to every later one."""


def set_fallback(policy: StaticString) raises:
    """What a residency mismatch does: `"warn"` (the default), `"raise"`
    or `"silent"`.

    A mismatch is a routine asked for `gpu=True` on a host tensor, or left
    at `gpu=False` on a device one, or a device-following operator at
    `float64`. The routine still answers, on the host; the policy decides
    what else happens. `"warn"` prints the one-line `stderr` notice naming
    the fast spelling, which is the library's standing rule that a slow
    path is never silent. `"raise"` turns the notice into an `Error` with
    the same text, so a test or an agent can assert that nothing fell back.
    `"silent"` drops the notice, for a caller who knows the path is slow
    and has decided it does not matter.

    The policy is process-wide and lives in the `NUMAX_FALLBACK`
    environment variable, so it can also be set before the program starts.
    Any other value raises here.

    Args:
        policy: One of `"warn"`, `"raise"` or `"silent"`, written to
            `NUMAX_FALLBACK` for the rest of the process.

    Raises:
        Raises if `policy` is not one of the three names, or if the environment
        variable cannot be set.
    """
    if not (policy == "warn" or policy == "raise" or policy == "silent"):
        raise Error(
            "set_fallback: policy must be 'warn', 'raise' or 'silent', not '",
            policy,
            "'",
        )
    if not setenv(_FALLBACK_VARIABLE, policy, overwrite=True):
        raise Error("set_fallback: could not set ", _FALLBACK_VARIABLE)


def fallback_policy() -> String:
    """The residency-mismatch policy in force: `"warn"`, `"raise"` or
    `"silent"`. `"warn"` when `NUMAX_FALLBACK` is unset or holds anything
    else, so a typo in the environment degrades to the safe default.

    Returns:
        `"warn"`, `"raise"` or `"silent"`, read from `NUMAX_FALLBACK` with
        `"warn"` as the fallback.
    """
    var policy = getenv(_FALLBACK_VARIABLE, "warn")
    if policy == "raise" or policy == "silent":
        return policy
    return "warn"


def _notice[gpu: Bool](name: StaticString) raises:
    """Report that the call fell back to the host walk, under the policy
    `set_fallback` sets: one `stderr` line by default, an `Error` carrying
    the same text under `"raise"`, nothing under `"silent"`.

    Not a raise by default: the answer is still correct, only slow, and a
    NumPy-named routine that stops working because its tensor moved to a
    device would be worse than one that says so.
    """
    var policy = fallback_policy()
    if policy == "silent":
        return
    var message: String
    comptime if gpu:
        message = String(
            "numax: ",
            name,
            (
                " ran on the host because gpu=True was asked of a tensor on a"
                " CPU context; build the tensor on a GPU context"
            ),
        )
    else:
        message = String(
            "numax: ",
            name,
            " ran on the host because the tensor lives on a GPU context; call ",
            name,
            "[gpu=True]",
        )
    if policy == "raise":
        raise Error(message)
    print(message, file=stderr)


# The retained host walks. These are what every routine in the surface
# modules did before the drivers existed, kept verbatim so the fallback is
# the old behavior rather than a second implementation of it.


def _host_walk_unary[
    T: TensorLike,
    op: def[w: Int](SIMD[T.dtype, w]) thin -> SIMD[T.dtype, w],
](a: T) raises -> Tensor[T.dtype, T.LayoutType]:
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    var n = a.size()
    var values = a.to_host()
    var out = List[Scalar[dtype]](length=n, fill=0)
    for i in range(n):
        out[i] = op[1](values[i])
    return Tensor[dtype, LayoutType](a.tile().layout, out^, a.context())


def _host_walk_unary_to[
    T: TensorLike,
    out_dtype: DType,
    op: def[w: Int](SIMD[T.dtype, w]) thin -> SIMD[out_dtype, w],
](a: T) raises -> Tensor[out_dtype, T.LayoutType]:
    comptime LayoutType = T.LayoutType
    var n = a.size()
    var values = a.to_host()
    var out = List[Scalar[out_dtype]](length=n, fill=0)
    for i in range(n):
        out[i] = op[1](values[i])
    return Tensor[out_dtype, LayoutType](a.tile().layout, out^, a.context())


def _host_walk_binary[
    T: TensorLike,
    op: def[w: Int](SIMD[T.dtype, w], SIMD[T.dtype, w]) thin -> SIMD[
        T.dtype, w
    ],
](a: T, b: T) raises -> Tensor[T.dtype, T.LayoutType]:
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    var n = a.size()
    var a_values = a.to_host()
    var b_values = b.to_host()
    var out = List[Scalar[dtype]](length=n, fill=0)
    for i in range(n):
        out[i] = op[1](a_values[i], b_values[i])
    return Tensor[dtype, LayoutType](a.tile().layout, out^, a.context())


def _host_walk_binary_to[
    T: TensorLike,
    out_dtype: DType,
    op: def[w: Int](SIMD[T.dtype, w], SIMD[T.dtype, w]) thin -> SIMD[
        out_dtype, w
    ],
](a: T, b: T) raises -> Tensor[out_dtype, T.LayoutType]:
    comptime LayoutType = T.LayoutType
    var n = a.size()
    var a_values = a.to_host()
    var b_values = b.to_host()
    var out = List[Scalar[out_dtype]](length=n, fill=0)
    for i in range(n):
        out[i] = op[1](a_values[i], b_values[i])
    return Tensor[out_dtype, LayoutType](a.tile().layout, out^, a.context())


def _host_walk_binary_scalar[
    T: TensorLike,
    op: def[w: Int](SIMD[T.dtype, w], SIMD[T.dtype, w]) thin -> SIMD[
        T.dtype, w
    ],
](a: T, s: Scalar[T.dtype]) raises -> Tensor[T.dtype, T.LayoutType]:
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    var n = a.size()
    var values = a.to_host()
    var out = List[Scalar[dtype]](length=n, fill=0)
    for i in range(n):
        out[i] = op[1](values[i], s)
    return Tensor[dtype, LayoutType](a.tile().layout, out^, a.context())


def _host_walk_binary_scalar_to[
    T: TensorLike,
    out_dtype: DType,
    op: def[w: Int](SIMD[T.dtype, w], SIMD[T.dtype, w]) thin -> SIMD[
        out_dtype, w
    ],
](a: T, s: Scalar[T.dtype]) raises -> Tensor[out_dtype, T.LayoutType]:
    comptime LayoutType = T.LayoutType
    var n = a.size()
    var values = a.to_host()
    var out = List[Scalar[out_dtype]](length=n, fill=0)
    for i in range(n):
        out[i] = op[1](values[i], s)
    return Tensor[out_dtype, LayoutType](a.tile().layout, out^, a.context())


comptime _BroadcastRank[
    ALayout: TensorLayout, BLayout: TensorLayout
] = ALayout.rank if ALayout.rank > BLayout.rank else BLayout.rank
"""NumPy's broadcast rank: the wider of the two operands'."""


def _broadcasts_statically[A: TensorLayout, B: TensorLayout]() -> Bool:
    """Whether two layouts broadcast under NumPy's rule, as far as the
    types can tell: `False` only when both shapes are compile-time and
    some trailing pair of extents differs with neither of them `1`. A
    run-time extent leaves the question to the run-time check."""
    comptime if not (A.all_dims_known and B.all_dims_known):
        return True
    else:
        comptime shared = A.rank if A.rank < B.rank else B.rank
        comptime for k in range(shared):
            comptime ea = A.static_shape[A.rank - 1 - k]
            comptime eb = B.static_shape[B.rank - 1 - k]
            comptime if ea != eb and ea != 1 and eb != 1:
                return False
        return True


comptime _dtype_mismatch[op: StaticString] = (
    "a "
    + op
    + " b: the operands' dtypes differ; convert one first with"
    " numax.core.ops.astype"
)
"""The message a mixed-operand operator's dtype `comptime assert` carries.
The assert itself sits in each operator's body rather than in a helper,
because the prover takes it as the evidence the forwarding call's `B.dtype
== A.dtype` clause needs only there."""


@always_inline
def _shapes_broadcast[op: StaticString, A: TensorLayout, B: TensorLayout]():
    """Stop two compile-time shapes that cannot broadcast on a sentence
    naming the fix, rather than compiling a call that can only raise. `op`
    is the operator's spelling, for the message."""
    comptime assert _broadcasts_statically[A, B](), (
        "a "
        + op
        + " b: the shapes do not broadcast (NumPy's rule: trailing extents"
        " equal, or one of them 1); reshape, expand_dims or broadcast_to an"
        " operand first"
    )


def _broadcast_plan[
    A: TensorLike, B: TensorLike
](a: A, b: B) raises -> Tuple[
    IndexList[_BroadcastRank[A.LayoutType, B.LayoutType]],
    IndexList[_BroadcastRank[A.LayoutType, B.LayoutType]],
    IndexList[_BroadcastRank[A.LayoutType, B.LayoutType]],
] where (A.dtype == B.dtype):
    """The result extents and each operand's strides against them.

    A stretched axis gets stride 0, so reading through these visits the same
    element for every position along it rather than materializing a copy.
    `IndexList` rather than `List` because a kernel body captures this.
    """
    comptime ALayout = A.LayoutType
    comptime BLayout = B.LayoutType
    comptime rank = _BroadcastRank[ALayout, BLayout]
    var a_extents = _extents_of(a)
    var b_extents = _extents_of(b)
    var extents = broadcast_shapes(a_extents, b_extents)
    var a_strides = _stretch_strides(a_extents, _strides_of(a), rank)
    var b_strides = _stretch_strides(b_extents, _strides_of(b), rank)

    var ext = IndexList[rank]()
    var a_str = IndexList[rank]()
    var b_str = IndexList[rank]()
    for d in range(rank):
        ext[d] = extents[d]
        a_str[d] = a_strides[d]
        b_str[d] = b_strides[d]
    return (ext, a_str, b_str)


def _broadcast_layout[
    rank: Int
](ext: IndexList[rank]) raises -> type_of(
    row_major(_dyn_shape_from[rank](List[Int]()))
):
    """The run-time row-major layout of a broadcast result."""
    var extents = List[Int](capacity=rank)
    for d in range(rank):
        extents.append(ext[d])
    return row_major(_dyn_shape_from[rank](extents))


def _host_walk_broadcast[
    A: TensorLike,
    B: TensorLike,
    op: def[w: Int](SIMD[A.dtype, w], SIMD[A.dtype, w]) thin -> SIMD[
        A.dtype, w
    ],
](a: A, b: B) raises -> Dynamic[
    A.dtype, _BroadcastRank[A.LayoutType, B.LayoutType]
] where (A.dtype == B.dtype):
    comptime dtype = A.dtype
    comptime ALayout = A.LayoutType
    comptime BLayout = B.LayoutType
    comptime rank = _BroadcastRank[ALayout, BLayout]
    var ext: IndexList[rank]
    var a_str: IndexList[rank]
    var b_str: IndexList[rank]
    ext, a_str, b_str = _broadcast_plan(a, b)

    var count = 1
    for d in range(rank):
        count *= ext[d]

    var a_values = a.to_host()
    var b_values = b.to_host()
    var out = List[Scalar[dtype]](length=count, fill=0)
    for flat in range(count):
        var rem = flat
        var ai = 0
        var bi = 0
        for k in range(rank):
            var d = rank - 1 - k
            var c = rem % ext[d]
            rem //= ext[d]
            ai += c * a_str[d]
            bi += c * b_str[d]
        out[flat] = op[1](
            a_values[ai],
            rebind[Scalar[type_of(a_values[ai]).dtype]](b_values[bi]),
        )

    var result = Dynamic[dtype, rank]._uninitialized(
        a.context(), _broadcast_layout(ext)
    )
    result.copy_from_host(out)
    return result^


def _host_walk_broadcast_to[
    A: TensorLike,
    B: TensorLike,
    out_dtype: DType,
    op: def[w: Int](SIMD[A.dtype, w], SIMD[A.dtype, w]) thin -> SIMD[
        out_dtype, w
    ],
](a: A, b: B) raises -> Dynamic[
    out_dtype, _BroadcastRank[A.LayoutType, B.LayoutType]
] where (A.dtype == B.dtype):
    comptime ALayout = A.LayoutType
    comptime BLayout = B.LayoutType
    comptime rank = _BroadcastRank[ALayout, BLayout]
    var ext: IndexList[rank]
    var a_str: IndexList[rank]
    var b_str: IndexList[rank]
    ext, a_str, b_str = _broadcast_plan(a, b)

    var count = 1
    for d in range(rank):
        count *= ext[d]

    var a_values = a.to_host()
    var b_values = b.to_host()
    var out = List[Scalar[out_dtype]](length=count, fill=0)
    for flat in range(count):
        var rem = flat
        var ai = 0
        var bi = 0
        for k in range(rank):
            var d = rank - 1 - k
            var c = rem % ext[d]
            rem //= ext[d]
            ai += c * a_str[d]
            bi += c * b_str[d]
        out[flat] = op[1](
            a_values[ai],
            rebind[Scalar[type_of(a_values[ai]).dtype]](b_values[bi]),
        )

    # `_uninitialized` rather than the zero-filling constructor: the copy
    # below writes every element, and at `DType.bool` the zero fill is the
    # compiler crash `findings.mdc` records.
    var result = Dynamic[out_dtype, rank]._uninitialized(
        a.context(), _broadcast_layout(ext)
    )
    result.copy_from_host(out)
    return result^


# The drivers.


@always_inline
def _can_auto_gpu[dtype: DType]() -> Bool:
    """Whether auto-device dispatch may compile and launch a GPU kernel for
    `dtype`: requires an accelerator in the build target, respects
    `-D NUMAX_CPU_ONLY`, and excludes `float64` so Metal builds remain portable
    with zero per-architecture branches."""
    return (
        has_accelerator()
        and not is_defined["NUMAX_CPU_ONLY"]()
        and dtype != DType.float64
    )


def _unary_impl[
    T: TensorLike,
    op: def[w: Int](SIMD[T.dtype, w]) thin -> SIMD[T.dtype, w],
    gpu: Bool,
    name: StaticString,
](a: T) raises -> Tensor[T.dtype, T.LayoutType] where is_row_major[T]:
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    if not _check_device[gpu=gpu](a):
        _notice[gpu](name)
        return _host_walk_unary[T, op](a)

    var ctx = a.context()
    var out = Tensor[dtype, LayoutType]._uninitialized(ctx, a.tile().layout)
    var xs = _flat(a)
    var ys = _flat_out(out)

    @always_inline
    def body[width: Int, alignment: Int = 1](coord: Coord) {var xs, var ys}:
        ys.store[width](coord, op[width](xs.load[width](coord)))

    _launch[gpu=gpu, lanes=_width[dtype, gpu]()](body, a.size(), ctx)
    return out^


def unary[
    T: TensorLike,
    op: def[w: Int](SIMD[T.dtype, w]) thin -> SIMD[T.dtype, w],
    gpu: Optional[Bool],
    name: StaticString,
](a: T) raises -> Tensor[T.dtype, T.LayoutType] where is_row_major[T]:
    """`op` over every element of `a`, into a tensor of the same shape."""
    comptime if gpu:
        return _unary_impl[T, op, gpu.value(), name](a)
    else:
        comptime if _can_auto_gpu[T.dtype]():
            if not a.on_host():
                return _unary_impl[T, op, True, name](a)
        return _unary_impl[T, op, False, name](a)


def _unary_to_impl[
    T: TensorLike,
    out_dtype: DType,
    op: def[w: Int](SIMD[T.dtype, w]) thin -> SIMD[out_dtype, w],
    gpu: Bool,
    name: StaticString,
](a: T) raises -> Tensor[out_dtype, T.LayoutType] where is_row_major[T]:
    comptime LayoutType = T.LayoutType
    comptime in_dtype = T.dtype
    if not _check_device[gpu=gpu](a):
        _notice[gpu](name)
        return _host_walk_unary_to[T, out_dtype, op](a)

    var ctx = a.context()
    var out = Tensor[out_dtype, LayoutType]._uninitialized(ctx, a.tile().layout)
    var xs = _flat(a)
    var ys = _flat_out(out)

    @always_inline
    def body[width: Int, alignment: Int = 1](coord: Coord) {var xs, var ys}:
        ys.store[width](coord, op[width](xs.load[width](coord)))

    _launch[gpu=gpu, lanes=_width[in_dtype, gpu]()](body, a.size(), ctx)
    return out^


def unary_to[
    T: TensorLike,
    out_dtype: DType,
    op: def[w: Int](SIMD[T.dtype, w]) thin -> SIMD[out_dtype, w],
    gpu: Optional[Bool],
    name: StaticString,
](a: T) raises -> Tensor[out_dtype, T.LayoutType] where is_row_major[T]:
    """`unary` where `op` changes dtype -- `astype`, and the predicates."""
    comptime if gpu:
        return _unary_to_impl[T, out_dtype, op, gpu.value(), name](a)
    else:
        comptime if _can_auto_gpu[T.dtype]() and _can_auto_gpu[out_dtype]():
            if not a.on_host():
                return _unary_to_impl[T, out_dtype, op, True, name](a)
        return _unary_to_impl[T, out_dtype, op, False, name](a)


def _binary_impl[
    T: TensorLike,
    op: def[w: Int](SIMD[T.dtype, w], SIMD[T.dtype, w]) thin -> SIMD[
        T.dtype, w
    ],
    gpu: Bool,
    name: StaticString,
](a: T, b: T) raises -> Tensor[T.dtype, T.LayoutType] where is_row_major[T]:
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    if not _check_device[gpu=gpu](a) or not _check_device[gpu=gpu](b):
        _notice[gpu](name)
        return _host_walk_binary[T, op](a, b)

    var ctx = a.context()
    var out = Tensor[dtype, LayoutType]._uninitialized(ctx, a.tile().layout)
    var xs = _flat(a)
    var zs = _flat(b)
    var ys = _flat_out(out)

    @always_inline
    def body[
        width: Int, alignment: Int = 1
    ](coord: Coord) {var xs, var zs, var ys}:
        ys.store[width](
            coord, op[width](xs.load[width](coord), zs.load[width](coord))
        )

    _launch[gpu=gpu, lanes=_width[dtype, gpu]()](body, a.size(), ctx)
    return out^


def binary[
    T: TensorLike,
    op: def[w: Int](SIMD[T.dtype, w], SIMD[T.dtype, w]) thin -> SIMD[
        T.dtype, w
    ],
    gpu: Optional[Bool],
    name: StaticString,
](a: T, b: T) raises -> Tensor[T.dtype, T.LayoutType] where is_row_major[T]:
    """`op` over `a` and `b` at one shape."""
    comptime if gpu:
        return _binary_impl[T, op, gpu.value(), name](a, b)
    else:
        comptime if _can_auto_gpu[T.dtype]():
            if not a.on_host() and not b.on_host():
                return _binary_impl[T, op, True, name](a, b)
        return _binary_impl[T, op, False, name](a, b)


def _binary_to_impl[
    T: TensorLike,
    out_dtype: DType,
    op: def[w: Int](SIMD[T.dtype, w], SIMD[T.dtype, w]) thin -> SIMD[
        out_dtype, w
    ],
    gpu: Bool,
    name: StaticString,
](a: T, b: T) raises -> Tensor[out_dtype, T.LayoutType] where is_row_major[T]:
    comptime LayoutType = T.LayoutType
    comptime in_dtype = T.dtype
    if not _check_device[gpu=gpu](a) or not _check_device[gpu=gpu](b):
        _notice[gpu](name)
        return _host_walk_binary_to[T, out_dtype, op](a, b)

    var ctx = a.context()
    var out = Tensor[out_dtype, LayoutType]._uninitialized(ctx, a.tile().layout)
    var xs = _flat(a)
    var zs = _flat(b)
    var ys = _flat_out(out)

    @always_inline
    def body[
        width: Int, alignment: Int = 1
    ](coord: Coord) {var xs, var zs, var ys}:
        ys.store[width](
            coord, op[width](xs.load[width](coord), zs.load[width](coord))
        )

    _launch[gpu=gpu, lanes=_width[in_dtype, gpu]()](body, a.size(), ctx)
    return out^


def binary_to[
    T: TensorLike,
    out_dtype: DType,
    op: def[w: Int](SIMD[T.dtype, w], SIMD[T.dtype, w]) thin -> SIMD[
        out_dtype, w
    ],
    gpu: Optional[Bool],
    name: StaticString,
](a: T, b: T) raises -> Tensor[out_dtype, T.LayoutType] where is_row_major[T]:
    """`binary` where `op` changes dtype -- the comparisons."""
    comptime if gpu:
        return _binary_to_impl[T, out_dtype, op, gpu.value(), name](a, b)
    else:
        comptime if _can_auto_gpu[T.dtype]() and _can_auto_gpu[out_dtype]():
            if not a.on_host() and not b.on_host():
                return _binary_to_impl[T, out_dtype, op, True, name](a, b)
        return _binary_to_impl[T, out_dtype, op, False, name](a, b)


def _binary_scalar_impl[
    T: TensorLike,
    op: def[w: Int](SIMD[T.dtype, w], SIMD[T.dtype, w]) thin -> SIMD[
        T.dtype, w
    ],
    gpu: Bool,
    name: StaticString,
](a: T, s: Scalar[T.dtype]) raises -> Tensor[
    T.dtype, T.LayoutType
] where is_row_major[T]:
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    if not _check_device[gpu=gpu](a):
        _notice[gpu](name)
        return _host_walk_binary_scalar[T, op](a, s)

    var ctx = a.context()
    var out = Tensor[dtype, LayoutType]._uninitialized(ctx, a.tile().layout)
    var xs = _flat(a)
    var ys = _flat_out(out)

    @always_inline
    def body[
        width: Int, alignment: Int = 1
    ](coord: Coord) {var xs, var ys, var s}:
        ys.store[width](
            coord, op[width](xs.load[width](coord), SIMD[dtype, width](s))
        )

    _launch[gpu=gpu, lanes=_width[dtype, gpu]()](body, a.size(), ctx)
    return out^


def binary_scalar[
    T: TensorLike,
    op: def[w: Int](SIMD[T.dtype, w], SIMD[T.dtype, w]) thin -> SIMD[
        T.dtype, w
    ],
    gpu: Optional[Bool],
    name: StaticString,
](a: T, s: Scalar[T.dtype]) raises -> Tensor[
    T.dtype, T.LayoutType
] where is_row_major[T]:
    """`op` over `a` against one scalar, captured by the body."""
    comptime if gpu:
        return _binary_scalar_impl[T, op, gpu.value(), name](a, s)
    else:
        comptime if _can_auto_gpu[T.dtype]():
            if not a.on_host():
                return _binary_scalar_impl[T, op, True, name](a, s)
        return _binary_scalar_impl[T, op, False, name](a, s)


def _binary_scalar_to_impl[
    T: TensorLike,
    out_dtype: DType,
    op: def[w: Int](SIMD[T.dtype, w], SIMD[T.dtype, w]) thin -> SIMD[
        out_dtype, w
    ],
    gpu: Bool,
    name: StaticString,
](a: T, s: Scalar[T.dtype]) raises -> Tensor[
    out_dtype, T.LayoutType
] where is_row_major[T]:
    comptime dtype = T.dtype
    comptime LayoutType = T.LayoutType
    if not _check_device[gpu=gpu](a):
        _notice[gpu](name)
        return _host_walk_binary_scalar_to[T, out_dtype, op](a, s)

    var ctx = a.context()
    var out = Tensor[out_dtype, LayoutType]._uninitialized(ctx, a.tile().layout)
    var xs = _flat(a)
    var ys = _flat_out(out)

    @always_inline
    def body[
        width: Int, alignment: Int = 1
    ](coord: Coord) {var xs, var ys, var s}:
        ys.store[width](
            coord, op[width](xs.load[width](coord), SIMD[dtype, width](s))
        )

    _launch[gpu=gpu, lanes=_width[dtype, gpu]()](body, a.size(), ctx)
    return out^


def binary_scalar_to[
    T: TensorLike,
    out_dtype: DType,
    op: def[w: Int](SIMD[T.dtype, w], SIMD[T.dtype, w]) thin -> SIMD[
        out_dtype, w
    ],
    gpu: Optional[Bool],
    name: StaticString,
](a: T, s: Scalar[T.dtype]) raises -> Tensor[
    out_dtype, T.LayoutType
] where is_row_major[T]:
    """`binary_scalar` where `op` changes dtype -- a comparison against one
    scalar."""
    comptime if gpu:
        return _binary_scalar_to_impl[T, out_dtype, op, gpu.value(), name](a, s)
    else:
        comptime if _can_auto_gpu[T.dtype]() and _can_auto_gpu[out_dtype]():
            if not a.on_host():
                return _binary_scalar_to_impl[T, out_dtype, op, True, name](
                    a, s
                )
        return _binary_scalar_to_impl[T, out_dtype, op, False, name](a, s)


def _broadcast_binary_impl[
    A: TensorLike,
    B: TensorLike,
    op: def[w: Int](SIMD[A.dtype, w], SIMD[A.dtype, w]) thin -> SIMD[
        A.dtype, w
    ],
    gpu: Bool,
    name: StaticString,
](a: A, b: B) raises -> Dynamic[
    A.dtype, _BroadcastRank[A.LayoutType, B.LayoutType]
] where (A.dtype == B.dtype and is_row_major[A] and is_row_major[B]):
    comptime dtype = A.dtype
    comptime ALayout = A.LayoutType
    comptime BLayout = B.LayoutType
    comptime rank = _BroadcastRank[ALayout, BLayout]
    if not _check_device[gpu=gpu](a) or not _check_device[gpu=gpu](b):
        _notice[gpu](name)
        return _host_walk_broadcast[A, B, op](a, b)

    var ext: IndexList[rank]
    var a_str: IndexList[rank]
    var b_str: IndexList[rank]
    ext, a_str, b_str = _broadcast_plan(a, b)

    var count = 1
    for d in range(rank):
        count *= ext[d]

    var ctx = a.context()
    var out = Dynamic[dtype, rank]._uninitialized(ctx, _broadcast_layout(ext))
    var xs = _flat(a)
    var zs = _flat[dtype=dtype](b)
    var ys = _flat_out(out)

    @always_inline
    def body[
        width: Int, alignment: Int = 1
    ](coord: Coord) {var xs, var zs, var ys, var ext, var a_str, var b_str}:
        var rem = coord_to_index_list(coord)[0]
        var ai = 0
        var bi = 0
        comptime for k in range(rank):
            var d = rank - 1 - k
            var c = rem % ext[d]
            rem //= ext[d]
            ai += c * a_str[d]
            bi += c * b_str[d]
        ys.store[width](
            coord,
            op[width](
                SIMD[dtype, width](xs.load[1](Coord(ai))),
                SIMD[dtype, width](zs.load[1](Coord(bi))),
            ),
        )

    _launch[gpu=gpu, lanes=1](body, count, ctx)
    return out^


def broadcast_binary[
    A: TensorLike,
    B: TensorLike,
    op: def[w: Int](SIMD[A.dtype, w], SIMD[A.dtype, w]) thin -> SIMD[
        A.dtype, w
    ],
    gpu: Optional[Bool],
    name: StaticString,
](a: A, b: B) raises -> Dynamic[
    A.dtype, _BroadcastRank[A.LayoutType, B.LayoutType]
] where (A.dtype == B.dtype and is_row_major[A] and is_row_major[B]):
    """`op` over two shapes NumPy would broadcast."""
    comptime if gpu:
        return _broadcast_binary_impl[A, B, op, gpu.value(), name](a, b)
    else:
        comptime if _can_auto_gpu[A.dtype]():
            if not a.on_host() and not b.on_host():
                return _broadcast_binary_impl[A, B, op, True, name](a, b)
        return _broadcast_binary_impl[A, B, op, False, name](a, b)


def _broadcast_binary_to_impl[
    A: TensorLike,
    B: TensorLike,
    out_dtype: DType,
    op: def[w: Int](SIMD[A.dtype, w], SIMD[A.dtype, w]) thin -> SIMD[
        out_dtype, w
    ],
    gpu: Bool,
    name: StaticString,
](a: A, b: B) raises -> Dynamic[
    out_dtype, _BroadcastRank[A.LayoutType, B.LayoutType]
] where (A.dtype == B.dtype and is_row_major[A] and is_row_major[B]):
    comptime in_dtype = A.dtype
    comptime ALayout = A.LayoutType
    comptime BLayout = B.LayoutType
    comptime rank = _BroadcastRank[ALayout, BLayout]
    if not _check_device[gpu=gpu](a) or not _check_device[gpu=gpu](b):
        _notice[gpu](name)
        return _host_walk_broadcast_to[A, B, out_dtype, op](a, b)

    var ext: IndexList[rank]
    var a_str: IndexList[rank]
    var b_str: IndexList[rank]
    ext, a_str, b_str = _broadcast_plan(a, b)

    var count = 1
    for d in range(rank):
        count *= ext[d]

    var ctx = a.context()
    var out = Dynamic[out_dtype, rank]._uninitialized(
        ctx, _broadcast_layout(ext)
    )
    var xs = _flat(a)
    var zs = _flat[dtype=in_dtype](b)
    var ys = _flat_out(out)

    @always_inline
    def body[
        width: Int, alignment: Int = 1
    ](coord: Coord) {var xs, var zs, var ys, var ext, var a_str, var b_str}:
        var rem = coord_to_index_list(coord)[0]
        var ai = 0
        var bi = 0
        comptime for k in range(rank):
            var d = rank - 1 - k
            var c = rem % ext[d]
            rem //= ext[d]
            ai += c * a_str[d]
            bi += c * b_str[d]
        ys.store[width](
            coord,
            op[width](
                SIMD[in_dtype, width](xs.load[1](Coord(ai))),
                SIMD[in_dtype, width](zs.load[1](Coord(bi))),
            ),
        )

    _launch[gpu=gpu, lanes=1](body, count, ctx)
    return out^


def broadcast_binary_to[
    A: TensorLike,
    B: TensorLike,
    out_dtype: DType,
    op: def[w: Int](SIMD[A.dtype, w], SIMD[A.dtype, w]) thin -> SIMD[
        out_dtype, w
    ],
    gpu: Optional[Bool],
    name: StaticString,
](a: A, b: B) raises -> Dynamic[
    out_dtype, _BroadcastRank[A.LayoutType, B.LayoutType]
] where (A.dtype == B.dtype and is_row_major[A] and is_row_major[B]):
    """`broadcast_binary` where `op` changes dtype -- the comparisons."""
    comptime if gpu:
        return _broadcast_binary_to_impl[
            A, B, out_dtype, op, gpu.value(), name
        ](a, b)
    else:
        comptime if _can_auto_gpu[A.dtype]() and _can_auto_gpu[out_dtype]():
            if not a.on_host() and not b.on_host():
                return _broadcast_binary_to_impl[
                    A, B, out_dtype, op, True, name
                ](a, b)
        return _broadcast_binary_to_impl[A, B, out_dtype, op, False, name](a, b)
