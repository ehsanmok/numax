"""Derivatives of a `FloatLike` kernel, one call each.

**This module is tier 1**: every function here may be called inside a device
kernel, except `grad_struct` and `value_and_grad_struct` on a struct that
carries something a device cannot hold.

```mojo
from numax import FloatLike, deriv

def f[T: FloatLike](x: T) -> T:
    return (-(x * x)).exp()

var df = deriv[f](0.5)            # -0.7788007830714049
```

Two mechanisms sit behind the names, and which one runs does not change
what a call returns beyond rounding:

- **One input** (`deriv`, `value_and_deriv`, `second_deriv`): the kernel runs
  at `Dual`. Tracing was measured here too and was no faster.
- **Several inputs** (`grad`, `value_and_grad`, `jacobian`, `hvp`,
  `hessian`): the compiler records the kernel once, differentiates the
  recorded expression in reverse and unrolls the result, so all the partials
  cost a small multiple of one evaluation however many there are.
  `numax.core._trace` is that engine and `docs/performance.md` has the
  numbers. A derivative of more than 512 operations, or a kernel that takes
  `sin`, `cos` or `erfc` of a literal, runs at `Gradient` instead.

`grad_struct` and `value_and_grad_struct` take a struct generic over its
number type and return the partials in the fields they belong to, found by
reflection.
"""

from std.collections import Array
from std.memory import MaybeUninit
from std.reflection import reflect

from .dual import Dual
from .gradient import Gradient
from .numeric import FloatLike
from ._trace import (
    _emit,
    _hessian_graph,
    _hvp_graph,
    _jacobian_graph,
    _value_and_grad_graph,
)


def value_and_deriv[
    f: def[T: FloatLike](T) thin -> T,
    dtype: DType = DType.float64,
](x: Scalar[dtype]) -> Tuple[
    Scalar[dtype], Scalar[dtype]
] where dtype.is_floating_point():
    """Evaluate `(f(x), f'(x))` in one forward-mode pass.

    Parameters:
        f: A `FloatLike`-generic scalar function.
        dtype: Floating-point element type (default `DType.float64`).

    Args:
        x: Point at which to evaluate `f` and `f'`.

    Returns:
        `(f(x), f'(x))`.
    """
    var d = f[Dual[Scalar[dtype]]](Dual[Scalar[dtype]].variable(x))
    return (d.value, d.deriv)


def deriv[
    f: def[T: FloatLike](T) thin -> T,
    dtype: DType = DType.float64,
](x: Scalar[dtype]) -> Scalar[dtype] where dtype.is_floating_point():
    """First derivative `f'(x)` of a `FloatLike`-generic function `f`.

    Parameters:
        f: A `FloatLike`-generic scalar function.
        dtype: Floating-point element type (default `DType.float64`).

    Args:
        x: Point at which to differentiate `f`.

    Returns:
        `f'(x)`.
    """
    return f[Dual[Scalar[dtype]]](Dual[Scalar[dtype]].variable(x)).deriv


def second_deriv[
    f: def[T: FloatLike](T) thin -> T,
    dtype: DType = DType.float64,
](x: Scalar[dtype]) -> Scalar[dtype] where dtype.is_floating_point():
    """Exact second derivative `f''(x)` via nested `Dual[Dual[Scalar[dtype]]]`.

    Parameters:
        f: A `FloatLike`-generic scalar function.
        dtype: Floating-point element type (default `DType.float64`).

    Args:
        x: Point at which to compute `f''(x)`.

    Returns:
        `f''(x)`.
    """
    comptime D1 = Dual[Scalar[dtype]]
    comptime D2 = Dual[D1]
    var seeded = D2(
        D1(x, Scalar[dtype](1.0)), D1(Scalar[dtype](1.0), Scalar[dtype](0.0))
    )
    return f[D2](seeded).deriv.deriv


def value_and_grad[
    n: Int,
    dtype: DType,
    //,
    f: def[T: FloatLike](Array[T, n]) thin -> T,
](x: Array[Scalar[dtype], n]) -> Tuple[
    Scalar[dtype], Array[Scalar[dtype], n]
] where dtype.is_floating_point():
    """`(f(x), grad f(x))`, exactly.

    Parameters:
        n: Number of input variables, inferred from `x`.
        dtype: Floating-point element type, inferred from `x`.
        f: A `FloatLike`-generic function mapping `Array[T, n] -> T`.

    Args:
        x: Input vector of length `n`.

    Returns:
        `(f(x), grad)` where `grad[i] = df/dx_i`.
    """
    comptime graph = _value_and_grad_graph[f]()
    comptime traced = len(graph.outputs) > 0
    comptime if traced:
        var all = _emit[graph, n + 1](x)
        var g = Array[Scalar[dtype], n](fill=0)
        for i in range(n):
            g[i] = all[i + 1]
        return (all[0], g^)

    comptime G = Gradient[Scalar[dtype], n]
    var seeded = Array[G, n](fill=G.constant(0.0))
    for i in range(n):
        seeded[i] = G.variable(x[i], i)
    var res = f[G](seeded)
    return (res.value, res.grad.copy())


def grad[
    n: Int,
    dtype: DType,
    //,
    f: def[T: FloatLike](Array[T, n]) thin -> T,
](x: Array[Scalar[dtype], n]) -> Array[
    Scalar[dtype], n
] where dtype.is_floating_point():
    """The gradient `grad f(x)`, exactly.

    Parameters:
        n: Number of input variables, inferred from `x`.
        dtype: Floating-point element type, inferred from `x`.
        f: A `FloatLike`-generic function mapping `Array[T, n] -> T`.

    Args:
        x: Input vector of length `n`.

    Returns:
        `Array[Scalar[dtype], n]` holding `[df/dx_0, ..., df/dx_{n-1}]`.
    """
    var vg = value_and_grad[f](x)
    return vg[1].copy()


def jacobian[
    n: Int,
    dtype: DType,
    m: Int,
    //,
    f: def[T: FloatLike](Array[T, n]) thin -> Array[T, m],
](x: Array[Scalar[dtype], n]) -> Array[
    Scalar[dtype], m * n
] where dtype.is_floating_point():
    """Exact `m x n` Jacobian matrix `J[i * n + j] = df_i / dx_j`.

    Parameters:
        n: Number of inputs, inferred from `x`.
        dtype: Floating-point element type, inferred from `x`.
        m: Number of outputs, inferred from `f`.
        f: A `FloatLike`-generic map `Array[T, n] -> Array[T, m]`.

    Args:
        x: Input point of length `n`.

    Returns:
        Row-major flat `Array[Scalar[dtype], m * n]` where entry `i * n + j`
        is `df_i / dx_j`.
    """
    comptime graph = _jacobian_graph[f]()
    comptime traced = len(graph.outputs) > 0
    comptime if traced:
        return _emit[graph, m * n](x)

    comptime G = Gradient[Scalar[dtype], n]
    var seeded = Array[G, n](fill=G.constant(0.0))
    for i in range(n):
        seeded[i] = G.variable(x[i], i)
    var ys = f[G](seeded)
    var J = Array[Scalar[dtype], m * n](fill=Scalar[dtype](0.0))
    for i in range(m):
        for j in range(n):
            J[i * n + j] = ys[i].grad[j]
    return J^


def hvp[
    n: Int,
    dtype: DType,
    //,
    f: def[T: FloatLike](Array[T, n]) thin -> T,
](x: Array[Scalar[dtype], n], v: Array[Scalar[dtype], n]) -> Array[
    Scalar[dtype], n
] where dtype.is_floating_point():
    """Exact Hessian-vector product `H(x) @ v`, without forming `H`.

    Parameters:
        n: Number of input variables, inferred from `x`.
        dtype: Floating-point element type, inferred from `x`.
        f: A `FloatLike`-generic scalar objective `Array[T, n] -> T`.

    Args:
        x: Point at which to evaluate the Hessian.
        v: Direction vector of length `n`.

    Returns:
        `H(x) @ v` as an `Array[Scalar[dtype], n]`.
    """
    comptime graph = _hvp_graph[f]()
    comptime traced = len(graph.outputs) > 0
    comptime if traced:
        var xv = Array[Scalar[dtype], 2 * n](fill=0)
        for i in range(n):
            xv[i] = x[i]
            xv[n + i] = v[i]
        return _emit[graph, n](xv)

    comptime D = Dual[Scalar[dtype]]
    comptime GD = Gradient[D, n]
    var seeded = Array[GD, n](fill=GD.constant(0.0))
    for i in range(n):
        seeded[i] = GD.variable(D(x[i], v[i]), i)
    var res = f[GD](seeded)
    var out = Array[Scalar[dtype], n](fill=Scalar[dtype](0.0))
    for i in range(n):
        out[i] = res.grad[i].deriv
    return out^


def hessian[
    n: Int,
    dtype: DType,
    //,
    f: def[T: FloatLike](Array[T, n]) thin -> T,
](x: Array[Scalar[dtype], n]) -> Array[
    Scalar[dtype], n * n
] where dtype.is_floating_point():
    """Exact `n x n` Hessian matrix `H[i * n + j] = d^2 f / (dx_i dx_j)`.

    Parameters:
        n: Number of input variables, inferred from `x`.
        dtype: Floating-point element type, inferred from `x`.
        f: A `FloatLike`-generic scalar objective `Array[T, n] -> T`.

    Args:
        x: Point at which to evaluate the Hessian.

    Returns:
        Row-major flat `Array[Scalar[dtype], n * n]` holding `H(x)`.
    """
    comptime graph = _hessian_graph[f]()
    comptime traced = len(graph.outputs) > 0
    comptime if traced:
        return _emit[graph, n * n](x)

    var H = Array[Scalar[dtype], n * n](fill=Scalar[dtype](0.0))
    for col in range(n):
        var e = Array[Scalar[dtype], n](fill=Scalar[dtype](0.0))
        e[col] = Scalar[dtype](1.0)
        var h_col = hvp[f](x, e)
        for row in range(n):
            H[row * n + col] = h_col[row]
    return H^


comptime ParamsOf = __generator_type[T: FloatLike] Copyable & Deinitable
"""A struct generic over its number type, named without an argument:
`Params` for `struct Params[T: FloatLike](Copyable)`."""


def _is_param[P: ParamsOf, dtype: DType, k: Int]() -> Bool:
    """Whether field `k` of `P[T]` is a `T`. Compared at two number types,
    so a field that is a `Float64` whatever `T` is does not count."""
    comptime S = Scalar[dtype]
    comptime at_value = reflect[P[S]].field_types()
    comptime at_dual = reflect[P[Dual[S]]].field_types()
    return at_value[k] == S and at_dual[k] == Dual[S]


def _param_count[P: ParamsOf, dtype: DType]() -> Int:
    var count = 0
    comptime for k in range(reflect[P[Scalar[dtype]]].field_count()):
        comptime if _is_param[P, dtype, k]():
            count += 1
    return count


@always_inline
def _build[
    T: FloatLike, n: Int, //, P: ParamsOf, dtype: DType
](x: Array[T, n], like: Optional[Pointer[P[Scalar[dtype]], _]]) -> P[T]:
    """A `P[T]` holding `x` in its parameter fields, in declaration order,
    and copies of `like`'s everywhere else. `like` may be `None` when there
    is nowhere else."""
    comptime Here = reflect[P[Scalar[dtype]]]
    comptime Out = reflect[P[T]]
    var out = MaybeUninit[P[T]]()
    var base = out.unsafe_ptr()
    var at = 0
    comptime for k in range(Out.field_count()):
        comptime Field = Out.field_types()[k]
        var dst = Pointer(to=Out.field_ref[k](base[]))
        comptime if _is_param[P, dtype, k]():
            dst.unsafe_bitcast[T]().unsafe_write(x[at].copy())
            at += 1
        else:
            comptime assert Here.field_types()[k] == Field, (
                "grad_struct: a field is either a `T` or independent of `T`;"
                " spell an array of parameters as separate fields"
            )
            comptime assert conforms_to(
                Field, Copyable
            ), "grad_struct: every field must be Copyable"
            var src = Pointer(to=Here.field_ref[k](like.value()[]))
            dst.unsafe_bitcast[Field]().unsafe_write(
                src.unsafe_bitcast[Field]()[].copy()
            )
    return out^.unsafe_assume_init()


def _packed[
    P: ParamsOf,
    dtype: DType,
    n: Int,
    f: def[T: FloatLike](P[T]) thin -> T,
    T: FloatLike,
](x: Array[T, n]) -> T:
    """`f` over an array of its parameter fields, for a `P` that has no
    other fields."""
    return f[T](
        _build[P, dtype](
            x, Optional[Pointer[P[Scalar[dtype]], ImmUntrackedOrigin]](None)
        )
    )


def value_and_grad_struct[
    dtype: DType,
    //,
    P: ParamsOf,
    f: def[T: FloatLike](P[T]) thin -> T,
](params: P[Scalar[dtype]]) -> Tuple[
    Scalar[dtype], P[Scalar[dtype]]
] where dtype.is_floating_point():
    """Differentiate `f` with respect to every parameter field of `params`.

    A model is one struct generic over its number type, and `f` reads its
    fields by name:

    ```mojo
    from numax import FloatLike, value_and_grad_struct

    @fieldwise_init
    struct Line[T: FloatLike](Copyable):
        var slope: Self.T
        var offset: Self.T
        var steps: Int

    def loss[T: FloatLike](p: Line[T]) -> T:
        var miss = p.slope * T.constant(2.0) + p.offset - T.constant(5.0)
        return miss * miss

    var line = Line[Float64](slope=1.0, offset=2.0, steps=100)
    var value, g = value_and_grad_struct[Line, loss](line)
    # g.slope == -4.0, g.offset == -2.0, g.steps == 100
    ```

    Reflection finds the fields of type `T`; the rest are copied through.
    `P` has to be named, because Mojo does not infer a generic struct from
    one of its instances.

    A struct whose fields are all parameters is differentiated by
    `value_and_grad`, traced at compile time where that applies. One that
    carries anything else uses `Gradient`, since those values are known
    only at run time.

    Parameters:
        dtype: Floating-point element type, inferred from `params`.
        P: The struct, named without its argument.
        f: The objective, `def[T: FloatLike](P[T]) -> T`.

    Args:
        params: The point to differentiate at.

    Returns:
        `(value, partials)`, each partial in the field it belongs to.
    """
    comptime S = Scalar[dtype]
    comptime n = _param_count[P, dtype]()
    comptime total = reflect[P[S]].field_count()
    comptime assert n > 0, "grad_struct: `P[T]` has no field of type `T`"

    var x = Array[S, n](fill=0)
    var at = 0
    comptime for k in range(total):
        comptime if _is_param[P, dtype, k]():
            x[at] = rebind[S](reflect[P[S]].field_ref[k](params))
            at += 1

    var like = Optional(Pointer(to=params))
    comptime if n == total:
        var vg = value_and_grad[_packed[P, dtype, n, f, ...]](x)
        return (vg[0], _build[P, dtype](vg[1], like))
    else:
        comptime G = Gradient[S, n]
        var seeded = Array[G, n](fill=G.constant(0.0))
        for i in range(n):
            seeded[i] = G.variable(x[i], i)
        var res = f[G](_build[P, dtype](seeded, like))
        return (res.value, _build[P, dtype](res.grad, like))


def grad_struct[
    dtype: DType,
    //,
    P: ParamsOf,
    f: def[T: FloatLike](P[T]) thin -> T,
](params: P[Scalar[dtype]]) -> P[Scalar[dtype]] where dtype.is_floating_point():
    """The partials alone; see `value_and_grad_struct`.

    Parameters:
        dtype: Floating-point element type, inferred from `params`.
        P: The struct, named without its argument.
        f: The objective, `def[T: FloatLike](P[T]) -> T`.

    Args:
        params: The point to differentiate at.

    Returns:
        A `P` whose parameter fields hold their partial derivatives and
        whose other fields are copies.
    """
    var vg = value_and_grad_struct[P, f](params)
    return vg[1].copy()
