"""One kernel, three meanings: plain SIMD, autodiff, and extra precision.

`numax.gaussian` is a single, ordinary-looking function:

    def gaussian[T: FloatLike](x: T) -> T:
        return (-(x * x)).exp()

This example calls it three times with three different `FloatLike` types and
gets three different things out, with no change to `gaussian` itself:
plain `float32` SIMD, the value plus its derivative (`Dual`), and the value
carried to roughly double precision (`Compensated`).

The 4096 points live in a `Tensor`, which owns its storage. `map_kernel` and
`map_deriv` take `gaussian` itself and walk the tensor at the CPU's native
SIMD width. The compensated pass drops to `numax.core.functional.map`, the
primitive under them, because it keeps two results per element.
`examples/advanced/gaussian_gpu.mojo` launches that primitive on a GPU.
"""

from std.math import exp
from std.sys.info import simd_width_of

from numax import Compensated, gaussian, map_deriv, map_kernel, zeros
from numax.core.functional import map

comptime dtype = DType.float32
comptime n = 4096
comptime width = simd_width_of[dtype]()


def gaussian_compensated_value_step[
    w: Int
](x: SIMD[dtype, w]) -> SIMD[dtype, w]:
    return gaussian(Compensated[dtype, w](x, 0)).value


def gaussian_compensated_error_step[
    w: Int
](x: SIMD[dtype, w]) -> SIMD[dtype, w]:
    return gaussian(Compensated[dtype, w](x, 0)).error


def main() raises:
    var xs = zeros[dtype, n]()
    for i in range(n):
        xs[i] = Scalar[dtype](i) * 0.001 - 2.0

    var precise_values = zeros[dtype, n]()
    var precise_errors = zeros[dtype, n]()

    # 1. Plain SIMD, at the CPU's native width.
    var ys = map_kernel[gaussian](xs)

    # 2. The same function, differentiated.
    var dydx = map_deriv[gaussian](xs)[1].copy()

    # 3. The same function again, at extra precision. `map` takes the lane-wise
    # step itself, which is where picking `.value` or `.error` goes.
    map[width=width, step=gaussian_compensated_value_step](xs, precise_values)
    map[width=width, step=gaussian_compensated_error_step](xs, precise_errors)

    for idx in [0, n // 4, n // 2, n - 1]:
        var x0 = Float64(xs[idx])
        var expected_y = exp(-(x0 * x0))
        var expected_d = -2.0 * x0 * expected_y
        print(
            "x=",
            x0,
            " y=",
            ys[idx],
            " (expected ",
            expected_y,
            ") dy/dx=",
            dydx[idx],
            " (expected ",
            expected_d,
            ") compensated=",
            precise_values[idx] + precise_errors[idx],
        )

    var max_err_plain = Float64(0)
    var max_err_compensated = Float64(0)
    for idx in range(n):
        var x0 = Float64(xs[idx])
        var reference = exp(-(x0 * x0))
        max_err_plain = max(max_err_plain, abs(Float64(ys[idx]) - reference))
        max_err_compensated = max(
            max_err_compensated,
            abs(
                (Float64(precise_values[idx]) + Float64(precise_errors[idx]))
                - reference
            ),
        )

    print("SIMD width used:", width)
    print("max |plain f32 - f64 reference|   =", max_err_plain)
    print("max |compensated - f64 reference| =", max_err_compensated)
