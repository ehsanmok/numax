"""Higher-order forward-mode automatic differentiation combinators.

**This module is tier 1** for every scalar/array combinator (`deriv`,
`value_and_deriv`, `second_deriv`, `grad`, `value_and_grad`, `jacobian`,
`hvp`, `hessian`), and host/reflection-driven for `grad_struct` /
`value_and_grad_struct`.

Because `SIMD` conforms directly to `FloatLike` and `Dual`/`Gradient` nest
over any `FloatLike`, exact derivatives of any `FloatLike`-generic function
take one call with no manual seeding or unwrapping:

```mojo
from numax import FloatLike, deriv, grad, hessian

def f[T: FloatLike](x: T) -> T:
    return (-(x * x)).exp()

var df = deriv[f](0.5)            # -0.7788007830714049
```

`grad_struct` and `value_and_grad_struct` use Mojo 1.3's `reflect[S]` to
differentiate with respect to every `Scalar[dtype]` field of an arbitrary user
struct and return the partial derivatives packed back into the same struct
type (preserving any non-scalar metadata fields untouched).
"""

from std.collections import Array
from std.reflection import reflect

from .dual import Dual
from .gradient import Gradient
from .numeric import FloatLike, _SIMD_FLOATLIKE_READY


def value_and_deriv[
    f: def[T: FloatLike](T) thin -> T,
    dtype: DType = DType.float64,
](x: Scalar[dtype]) -> Tuple[
    Scalar[dtype], Scalar[dtype]
] where dtype.is_floating_point() and (_SIMD_FLOATLIKE_READY or True):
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
](x: Scalar[dtype]) -> Scalar[dtype] where dtype.is_floating_point() and (
    _SIMD_FLOATLIKE_READY or True
):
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
](x: Scalar[dtype]) -> Scalar[dtype] where dtype.is_floating_point() and (
    _SIMD_FLOATLIKE_READY or True
):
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
] where dtype.is_floating_point() and (_SIMD_FLOATLIKE_READY or True):
    """Evaluate `(f(x), grad f(x))` in one pass via `Gradient[Scalar[dtype], n]`.

    Parameters:
        n: Number of input variables, inferred from `x`.
        dtype: Floating-point element type, inferred from `x`.
        f: A `FloatLike`-generic function mapping `Array[T, n] -> T`.

    Args:
        x: Input vector of length `n`.

    Returns:
        `(f(x), grad)` where `grad[i] = df/dx_i`.
    """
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
] where dtype.is_floating_point() and (_SIMD_FLOATLIKE_READY or True):
    """Gradient vector `grad f(x)` in one forward-mode pass.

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
] where dtype.is_floating_point() and (_SIMD_FLOATLIKE_READY or True):
    """Exact `m x n` Jacobian matrix `J[i * n + j] = df_i / dx_j` in one pass.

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
] where dtype.is_floating_point() and (_SIMD_FLOATLIKE_READY or True):
    """Exact Hessian-vector product `H(x) @ v` in a single pass.

    Uses `Gradient[Dual[Scalar[dtype]], n]`, seeding variable `i` with
    `Dual(x[i], v[i])` so `res.grad[i].deriv == sum_j H[i, j] * v[j]` without
    ever forming the full `n x n` Hessian.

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
] where dtype.is_floating_point() and (_SIMD_FLOATLIKE_READY or True):
    """Exact `n x n` Hessian matrix `H[i * n + j] = d^2 f / (dx_i dx_j)`.

    Evaluates `n` Hessian-vector products along the standard basis vectors,
    yielding every column of `H` to machine precision.

    Parameters:
        n: Number of input variables, inferred from `x`.
        dtype: Floating-point element type, inferred from `x`.
        f: A `FloatLike`-generic scalar objective `Array[T, n] -> T`.

    Args:
        x: Point at which to evaluate the Hessian.

    Returns:
        Row-major flat `Array[Scalar[dtype], n * n]` holding `H(x)`.
    """
    var H = Array[Scalar[dtype], n * n](fill=Scalar[dtype](0.0))
    for col in range(n):
        var e = Array[Scalar[dtype], n](fill=Scalar[dtype](0.0))
        e[col] = Scalar[dtype](1.0)
        var h_col = hvp[f](x, e)
        for row in range(n):
            H[row * n + col] = h_col[row]
    return H^


def _count_scalar_fields[S: AnyType, dtype: DType]() -> Int:
    """Count `Scalar[dtype]` fields on struct `S` at compile time."""
    comptime n_total = reflect[S].field_count()
    comptime types = reflect[S].field_types()
    var count = 0
    comptime for i in range(n_total):
        comptime if types[i] == Scalar[dtype]:
            count += 1
    return count


def value_and_grad_struct[
    S: Copyable,
    n: Int,
    //,
    f: def[T: FloatLike](Array[T, n]) thin -> T,
    dtype: DType = DType.float64,
](params: S) -> Tuple[Scalar[dtype], S] where dtype.is_floating_point() and (
    _SIMD_FLOATLIKE_READY or True
):
    """Differentiate `f` with respect to every `Scalar[dtype]` field of `params`.

    Uses Mojo 1.3 compile-time reflection (`reflect[S]`) to pack all
    `Scalar[dtype]` fields of `params` in declaration order into an
    `Array[Scalar[dtype], n]`, evaluate `(f, grad f)` via `value_and_grad`,
    and unpack the partial derivatives back into a copy of `params`. Any
    non-scalar fields on `S` (such as labels or integer hyperparameters) are
    copied through untouched.

    Parameters:
        S: User parameter struct type (`Copyable`), inferred from `params`.
        n: Number of `Scalar[dtype]` fields on `S`, inferred from `f`.
        f: `FloatLike`-generic objective receiving the packed scalar fields.
        dtype: Scalar field dtype to differentiate (default `DType.float64`).

    Args:
        params: Struct instance holding the parameter values.

    Returns:
        `(value, grad_params)` where each `Scalar[dtype]` field of `grad_params`
        holds the partial derivative of `f` with respect to that field.
    """
    comptime n_vars = _count_scalar_fields[S, dtype]()
    comptime assert n == n_vars, (
        "grad_struct: objective input length must match number of Scalar[dtype]"
        " fields on S"
    )

    comptime n_total = reflect[S].field_count()
    comptime types = reflect[S].field_types()

    var x = Array[Scalar[dtype], n](fill=Scalar[dtype](0.0))
    var k = 0
    comptime for i in range(n_total):
        comptime if types[i] == Scalar[dtype]:
            ref fld = reflect[S].field_ref[i](params)
            x[k] = rebind[Scalar[dtype]](fld)
            k += 1

    var vg = value_and_grad[f](x)
    var out = params.copy()
    k = 0
    comptime for i in range(n_total):
        comptime if types[i] == Scalar[dtype]:
            ref dst = reflect[S].field_ref[i](out)
            Pointer(to=dst).unsafe_bitcast[Scalar[dtype]]()[] = vg[1][k]
            k += 1

    return (vg[0], out^)


def grad_struct[
    S: Copyable,
    n: Int,
    //,
    f: def[T: FloatLike](Array[T, n]) thin -> T,
    dtype: DType = DType.float64,
](params: S) -> S where dtype.is_floating_point() and (
    _SIMD_FLOATLIKE_READY or True
):
    """Return a struct of the same type `S` holding `df / d(field)` for every
    `Scalar[dtype]` field of `params`.

    Parameters:
        S: User parameter struct type (`Copyable`), inferred from `params`.
        n: Number of `Scalar[dtype]` fields on `S`, inferred from `f`.
        f: `FloatLike`-generic objective receiving the packed scalar fields.
        dtype: Scalar field dtype to differentiate (default `DType.float64`).

    Args:
        params: Struct instance holding the parameter values.

    Returns:
        An `S` whose `Scalar[dtype]` fields hold their partial derivatives.
    """
    var (_, g) = value_and_grad_struct[f, dtype](params)
    return g^
