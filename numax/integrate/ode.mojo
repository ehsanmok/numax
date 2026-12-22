"""Initial-value problems over a `Tensor` state: `rk4_system`, `dopri5` and
`dopri5_step` for a system whose state is a `Static[dtype, n]`.

**This module is tier 2**, host-orchestrated: the step loop runs on the
host, and every stage combination -- `y + a*k` -- is one `elementwise`
launch on the state's own device, so a large state never round-trips
between stages. `gpu=True` puts those launches on the accelerator; the
right-hand side `f` is the caller's and runs wherever the caller wrote it
to run. The adaptive `solve_ivp` over a `Tensor` state drives `dopri5_step` from
`numax.integrate.integrate`, beside the scalar one, so the name has one
owning module.

This is the method-of-lines case the `Array` tier cannot reach: a PDE
discretized to ten thousand unknowns is a `Tensor` state, and
`numax.integrate.rk4_system`'s `Array[T, n]` lives in registers. The
two tiers share the Dormand-Prince tableau and the same stage structure,
and the tests pin the `Tensor` forms against the `Array` ones component by
component on the same problem.

`f` takes `(t, y, ctx)` and returns `dy/dt` as a new tensor -- the
convention `numax.optimize.minimize` uses for its objective, with the time
first. It is a compile-time parameter, so it cannot capture run-time data;
a parameter goes into the state as a component with zero derivative, as it
does at the `Array` tier.

`ponytail:` each stage argument is built by repeated in-place `axpy`
launches, one per `k`, so a `dopri5` step is about thirty small launches
rather than seven fused ones. Fusing each stage's combination into one
body is the upgrade; nothing in the signatures changes when it lands.
"""

from numax.core._repr import write_struct
from layout import Coord
from numax.core._drive import elementwise
from max.gpu.host import DeviceContext
from std.sys.info import simd_width_of

from ..core.tensorlike import TensorLike, dim
from ..core.tensor import _same_order, Static, copy

from ._array.ode import (
    _A21,
    _A31,
    _A32,
    _A41,
    _A42,
    _A43,
    _A51,
    _A52,
    _A53,
    _A54,
    _A61,
    _A62,
    _A63,
    _A64,
    _A65,
    _B1,
    _B3,
    _B4,
    _B5,
    _B6,
    _BH1,
    _BH3,
    _BH4,
    _BH5,
    _BH6,
    _BH7,
    _C2,
    _C3,
    _C4,
    _C5,
)
from ..core.numeric import FloatLike
from ._array.ode import dopri5 as _array_dopri5
from ._array.ode import dopri5_step as _array_dopri5_step
from std.collections import Array
from ._array.ode import rk4_system as _array_rk4_system


@always_inline
def _target[gpu: Bool]() -> StaticString:
    return "gpu" if gpu else "cpu"


@always_inline
def _width[dtype: DType, gpu: Bool]() -> Int:
    comptime if gpu:
        return 1
    else:
        return simd_width_of[dtype]()


def _axpy_into[
    dtype: DType, n: Int, gpu: Bool
](
    mut out: Static[dtype, n],
    mut x: Static[dtype, n],
    a: Scalar[dtype],
    ctx: DeviceContext,
) raises where dtype.is_floating_point():
    """`out += a * x`, in place, on `out`'s device -- the one primitive
    every Runge-Kutta stage argument and combination is built from."""
    var o = out.tile().coalesce()
    var xs = x.tile().coalesce()

    @always_inline
    def body[w: Int, alignment: Int = 1](coord: Coord) {var o, var xs, var a}:
        o.store[w](coord, o.load[w](coord) + a * xs.load[w](coord))

    elementwise[simd_width=_width[dtype, gpu](), target=_target[gpu]()](
        body, Coord(n), ctx
    )
    ctx.synchronize()


def rk4_system[
    T: TensorLike,
    f: def(
        Scalar[T.dtype], Static[T.dtype, dim[T, 0]], DeviceContext.Unknown
    ) raises thin -> Static[T.dtype, dim[T, 0]],
    num_steps: Int = 100,
    gpu: Bool = False,
](t0: Float64, y0: T, t1: Float64) raises -> Static[T.dtype, dim[T, 0]] where (
    (T.dtype.is_floating_point() and num_steps >= 1)
    and T.LayoutType.rank == 1
    and T.LayoutType.all_dims_known
):
    """Integrate the `n`-component system `dy/dt = f(t, y)` from `t0` to
    `t1` in `num_steps` classical fourth-order Runge-Kutta steps, the
    state a `Tensor`. The `Tensor` form of `numax.integrate.rk4_system`.

    `t1 < t0` integrates backwards; the step is `(t1 - t0) / num_steps` and
    nothing here assumes its sign.

    Parameters:
        T: The rank-1, static-extent floating-point tensor type of `y0`.
        f: The right-hand side `f(t, y, ctx)`, returning `dy/dt` as a
            `Static` tensor of `y`'s length; it runs wherever it launches.
        num_steps: The number of equal steps from `t0` to `t1`.
        gpu: Whether the stage combinations launch as GPU kernels on the
            state's device context rather than on the CPU.

    Args:
        t0: The initial time.
        y0: The state at `t0`, of length `dim[T, 0]`.
        t1: The final time; `t1 < t0` integrates backward.

    Returns:
        The state at `t1`, as a `Static` tensor on `y0`'s device.

    Raises:
        If `f` raises, or if a tensor copy or kernel launch fails.
    """
    comptime dtype = T.dtype
    comptime n = dim[T, 0]
    var ctx = y0.context()
    var h = (t1 - t0) / Float64(num_steps)
    var y = _same_order(y0, Static[dtype, n]._static_layout())

    for step in range(num_steps):
        var t = t0 + Float64(step) * h
        var k1 = f(Scalar[dtype](t), y, ctx)

        var arg = copy(y)
        _axpy_into[gpu=gpu](arg, k1, Scalar[dtype](h / 2), ctx)
        var k2 = f(Scalar[dtype](t + h / 2), arg, ctx)

        arg = copy(y)
        _axpy_into[gpu=gpu](arg, k2, Scalar[dtype](h / 2), ctx)
        var k3 = f(Scalar[dtype](t + h / 2), arg, ctx)

        arg = copy(y)
        _axpy_into[gpu=gpu](arg, k3, Scalar[dtype](h), ctx)
        var k4 = f(Scalar[dtype](t + h), arg, ctx)

        _axpy_into[gpu=gpu](y, k1, Scalar[dtype](h / 6), ctx)
        _axpy_into[gpu=gpu](y, k2, Scalar[dtype](h / 3), ctx)
        _axpy_into[gpu=gpu](y, k3, Scalar[dtype](h / 3), ctx)
        _axpy_into[gpu=gpu](y, k4, Scalar[dtype](h / 6), ctx)

    return y^


struct Step[dtype: DType, n: Int](
    Movable, Writable where dtype.is_floating_point()
):
    """One Dormand-Prince step's result: the 5th-order state and the
    embedded 4th-order one, whose disagreement is the local error
    estimate. A struct rather than a tuple because a `Tuple` of two
    `Tensor`s cannot be destructured in Mojo 1.0.

    `ponytail:` neither field can be *moved* out either -- Mojo 1.0 rejects
    moving one field from a struct that still owns another ("destroyed out
    of the middle of a value") -- so `dopri5` and `solve_ivp` `copy` the
    accepted state out, one `n`-element device copy per step. A consuming
    accessor that moves both fields out is the upgrade once the language
    allows it.
    """

    var y: Static[Self.dtype, Self.n]
    """The 5th-order solution after the step."""

    var y_hat: Static[Self.dtype, Self.n]
    """The embedded 4th-order solution; `|y - y_hat|` is the error estimate."""

    def __init__(
        out self,
        var y: Static[Self.dtype, Self.n],
        var y_hat: Static[Self.dtype, Self.n],
    ):
        self.y = y^
        self.y_hat = y_hat^

    def write_to(self, mut writer: Some[Writer]):
        """Format this result using compile-time struct reflection."""
        write_struct(self, writer)


struct _Stages[dtype: DType, n: Int](Movable where dtype.is_floating_point()):
    """One Dormand-Prince step with its seven stages kept: what dense
    output interpolates from and events are located on. `dopri5_step`
    keeps only the two solutions."""

    var y5: Static[Self.dtype, Self.n]
    var y4: Static[Self.dtype, Self.n]
    var k1: Static[Self.dtype, Self.n]
    var k2: Static[Self.dtype, Self.n]
    var k3: Static[Self.dtype, Self.n]
    var k4: Static[Self.dtype, Self.n]
    var k5: Static[Self.dtype, Self.n]
    var k6: Static[Self.dtype, Self.n]
    var k7: Static[Self.dtype, Self.n]

    def __init__(
        out self,
        var y5: Static[Self.dtype, Self.n],
        var y4: Static[Self.dtype, Self.n],
        var k1: Static[Self.dtype, Self.n],
        var k2: Static[Self.dtype, Self.n],
        var k3: Static[Self.dtype, Self.n],
        var k4: Static[Self.dtype, Self.n],
        var k5: Static[Self.dtype, Self.n],
        var k6: Static[Self.dtype, Self.n],
        var k7: Static[Self.dtype, Self.n],
    ):
        self.y5 = y5^
        self.y4 = y4^
        self.k1 = k1^
        self.k2 = k2^
        self.k3 = k3^
        self.k4 = k4^
        self.k5 = k5^
        self.k6 = k6^
        self.k7 = k7^


def _dopri5_stages[
    T: TensorLike,
    f: def(
        Scalar[T.dtype], Static[T.dtype, dim[T, 0]], DeviceContext.Unknown
    ) raises thin -> Static[T.dtype, dim[T, 0]],
    gpu: Bool = False,
](t: Float64, y_in: T, h: Float64) raises -> _Stages[T.dtype, dim[T, 0]] where (
    T.dtype.is_floating_point()
    and T.LayoutType.rank == 1
    and T.LayoutType.all_dims_known
):
    """One Dormand-Prince 5(4) step keeping every stage; the tableau's one
    home, which `dopri5_step` calls."""
    comptime dtype = T.dtype
    comptime n = dim[T, 0]
    var ctx = y_in.context()
    var y = _same_order(y_in, Static[dtype, n]._static_layout())
    var hs = Scalar[dtype](h)

    var k1 = f(Scalar[dtype](t), y, ctx)

    var arg = copy(y)
    _axpy_into[gpu=gpu](arg, k1, hs * Scalar[dtype](_A21), ctx)
    var k2 = f(Scalar[dtype](t + _C2 * h), arg, ctx)

    arg = copy(y)
    _axpy_into[gpu=gpu](arg, k1, hs * Scalar[dtype](_A31), ctx)
    _axpy_into[gpu=gpu](arg, k2, hs * Scalar[dtype](_A32), ctx)
    var k3 = f(Scalar[dtype](t + _C3 * h), arg, ctx)

    arg = copy(y)
    _axpy_into[gpu=gpu](arg, k1, hs * Scalar[dtype](_A41), ctx)
    _axpy_into[gpu=gpu](arg, k2, hs * Scalar[dtype](_A42), ctx)
    _axpy_into[gpu=gpu](arg, k3, hs * Scalar[dtype](_A43), ctx)
    var k4 = f(Scalar[dtype](t + _C4 * h), arg, ctx)

    arg = copy(y)
    _axpy_into[gpu=gpu](arg, k1, hs * Scalar[dtype](_A51), ctx)
    _axpy_into[gpu=gpu](arg, k2, hs * Scalar[dtype](_A52), ctx)
    _axpy_into[gpu=gpu](arg, k3, hs * Scalar[dtype](_A53), ctx)
    _axpy_into[gpu=gpu](arg, k4, hs * Scalar[dtype](_A54), ctx)
    var k5 = f(Scalar[dtype](t + _C5 * h), arg, ctx)

    arg = copy(y)
    _axpy_into[gpu=gpu](arg, k1, hs * Scalar[dtype](_A61), ctx)
    _axpy_into[gpu=gpu](arg, k2, hs * Scalar[dtype](_A62), ctx)
    _axpy_into[gpu=gpu](arg, k3, hs * Scalar[dtype](_A63), ctx)
    _axpy_into[gpu=gpu](arg, k4, hs * Scalar[dtype](_A64), ctx)
    _axpy_into[gpu=gpu](arg, k5, hs * Scalar[dtype](_A65), ctx)
    var k6 = f(Scalar[dtype](t + h), arg, ctx)

    # The 5th-order solution; its weights are row 7 of the tableau.
    var y5 = copy(y)
    _axpy_into[gpu=gpu](y5, k1, hs * Scalar[dtype](_B1), ctx)
    _axpy_into[gpu=gpu](y5, k3, hs * Scalar[dtype](_B3), ctx)
    _axpy_into[gpu=gpu](y5, k4, hs * Scalar[dtype](_B4), ctx)
    _axpy_into[gpu=gpu](y5, k5, hs * Scalar[dtype](_B5), ctx)
    _axpy_into[gpu=gpu](y5, k6, hs * Scalar[dtype](_B6), ctx)

    var k7 = f(Scalar[dtype](t + h), y5, ctx)
    var y4 = copy(y)
    _axpy_into[gpu=gpu](y4, k1, hs * Scalar[dtype](_BH1), ctx)
    _axpy_into[gpu=gpu](y4, k3, hs * Scalar[dtype](_BH3), ctx)
    _axpy_into[gpu=gpu](y4, k4, hs * Scalar[dtype](_BH4), ctx)
    _axpy_into[gpu=gpu](y4, k5, hs * Scalar[dtype](_BH5), ctx)
    _axpy_into[gpu=gpu](y4, k6, hs * Scalar[dtype](_BH6), ctx)
    _axpy_into[gpu=gpu](y4, k7, hs * Scalar[dtype](_BH7), ctx)

    return _Stages[dtype, n](y5^, y4^, k1^, k2^, k3^, k4^, k5^, k6^, k7^)


def dopri5_step[
    T: TensorLike,
    f: def(
        Scalar[T.dtype], Static[T.dtype, dim[T, 0]], DeviceContext.Unknown
    ) raises thin -> Static[T.dtype, dim[T, 0]],
    gpu: Bool = False,
](t: Float64, y_in: T, h: Float64) raises -> Step[T.dtype, dim[T, 0]] where (
    T.dtype.is_floating_point()
    and T.LayoutType.rank == 1
    and T.LayoutType.all_dims_known
):
    """One Dormand-Prince 5(4) step of the system, returning both
    embedded solutions. The `Tensor` form of
    `numax.integrate.dopri5_step`, from the same tableau.

    Public but low-level: `dopri5` drives it at a fixed step and
    `solve_ivp` with adaptive control, so the tableau lives in one place
    (`_dopri5_stages`, which also keeps the stages for dense output).
    """
    comptime dtype = T.dtype
    comptime n = dim[T, 0]
    var stages = _dopri5_stages[f=f, gpu=gpu](t, y_in, h)
    return Step[dtype, n](copy(stages.y5), copy(stages.y4))


def dopri5[
    T: TensorLike,
    f: def(
        Scalar[T.dtype], Static[T.dtype, dim[T, 0]], DeviceContext.Unknown
    ) raises thin -> Static[T.dtype, dim[T, 0]],
    num_steps: Int = 100,
    gpu: Bool = False,
](t0: Float64, y0: T, t1: Float64) raises -> Static[T.dtype, dim[T, 0]] where (
    (T.dtype.is_floating_point() and num_steps >= 1)
    and T.LayoutType.rank == 1
    and T.LayoutType.all_dims_known
):
    """Integrate the system with fixed-step Dormand-Prince 5(4). The
    `Tensor` form of `numax.integrate.dopri5`: fifth order for seven
    stages per step, against `rk4_system`'s fourth for four.

    Parameters:
        T: The rank-1, static-extent floating-point tensor type of `y0`.
        f: The right-hand side `f(t, y, ctx)`, returning `dy/dt` as a
            `Static` tensor of `y`'s length; it runs wherever it launches.
        num_steps: The number of equal steps from `t0` to `t1`.
        gpu: Whether the stage combinations launch as GPU kernels on the
            state's device context rather than on the CPU.

    Args:
        t0: The initial time.
        y0: The state at `t0`, of length `dim[T, 0]`.
        t1: The final time; `t1 < t0` integrates backward.

    Returns:
        The fifth-order state at `t1`, as a `Static` tensor on `y0`'s
        device.

    Raises:
        If `f` raises, or if a tensor copy or kernel launch fails.
    """
    comptime dtype = T.dtype
    comptime n = dim[T, 0]
    var h = (t1 - t0) / Float64(num_steps)
    var ctx = y0.context()
    var y = _same_order(y0, Static[dtype, n]._static_layout())
    for step in range(num_steps):
        var t = t0 + Float64(step) * h
        var stepped = dopri5_step[Static[dtype, n], f=f, gpu=gpu](t, y, h)
        y = copy(stepped.y)
    return y^


def dopri5[
    T: FloatLike,
    f: def[U: FloatLike](U, U) thin -> U,
    num_steps: Int = 100,
](t0: T, y0: T, t1: T) -> T:
    """The `Array`-tier overload: one problem in registers, generic over
    the `FloatLike` conformer. The algorithm and its bound are documented
    at `numax.integrate._array.ode.dopri5`.

    Parameters:
        T: The `FloatLike` conformer of the time and the scalar state.
        f: The right-hand side `f(t, y)`, a `FloatLike`-generic kernel.
        num_steps: The number of equal steps from `t0` to `t1`.

    Args:
        t0: The initial time.
        y0: The state at `t0`.
        t1: The final time; `t1 < t0` integrates backward.

    Returns:
        The fifth-order state at `t1`.
    """
    return _array_dopri5[T=T, f=f, num_steps=num_steps](t0, y0, t1)


def dopri5_step[
    T: FloatLike,
    f: def[U: FloatLike](U, U) thin -> U,
](t: T, y: T, h: T) -> Tuple[T, T]:
    """The `Array`-tier overload: one problem in registers, generic over
    the `FloatLike` conformer. The algorithm and its bound are documented
    at `numax.integrate._array.ode.dopri5_step`."""
    return _array_dopri5_step[T=T, f=f](t, y, h)


def rk4_system[
    T: FloatLike,
    n: Int,
    f: def[U: FloatLike](U, Array[U, n]) thin -> Array[U, n],
    num_steps: Int = 100,
](t0: T, y0: Array[T, n], t1: T) -> Array[T, n]:
    """The `Array`-tier overload: one problem in registers, generic over
    the `FloatLike` conformer. The algorithm and its bound are documented
    at `numax.integrate._array.ode.rk4_system`.

    Parameters:
        T: The `FloatLike` conformer of the time and each state component.
        n: The number of state components.
        f: The right-hand side `f(t, y)`, returning `dy/dt` as an
            `Array[U, n]`.
        num_steps: The number of equal steps from `t0` to `t1`.

    Args:
        t0: The initial time.
        y0: The `n`-component state at `t0`.
        t1: The final time; `t1 < t0` integrates backward.

    Returns:
        The `n`-component state at `t1`.
    """
    return _array_rk4_system[T=T, n=n, f=f, num_steps=num_steps](t0, y0, t1)
