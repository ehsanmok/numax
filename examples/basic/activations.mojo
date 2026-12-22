"""The `special` kernels, differentiated for free.

`sigmoid`, `swish`, `tanh`, `relu`, `leaky_relu`, and `gelu` in `numax.special`
are each written once, against `FloatLike`, with no derivative logic anywhere
in them. Calling them on `Dual` gets the value and the derivative in the same
pass -- useful for, say, a hand-rolled backward pass that wants `sigmoid'(x)`
without a second formula to keep in sync with the first.
"""

from numax import Dual, gelu, leaky_relu, relu, sigmoid, swish, tanh


def main():
    comptime dtype = DType.float64
    comptime width = 1
    comptime alpha = 0.1

    for x_raw in [-2.0, -0.5, 0.0, 0.5, 2.0]:
        var x = SIMD[dtype, width](x_raw)
        var seed = SIMD[dtype, width](1)

        var s = sigmoid(Dual[SIMD[dtype, width]](x.copy(), seed.copy()))
        var sw = swish(Dual[SIMD[dtype, width]](x.copy(), seed.copy()))
        var t = tanh(Dual[SIMD[dtype, width]](x.copy(), seed.copy()))
        var r = relu(Dual[SIMD[dtype, width]](x.copy(), seed.copy()))
        var lr = leaky_relu(
            Dual[SIMD[dtype, width]](x.copy(), seed.copy()), alpha
        )
        var g = gelu(Dual[SIMD[dtype, width]](x^, seed^))

        print(
            "x=",
            x_raw,
            " sigmoid=",
            s.value,
            " sigmoid'=",
            s.deriv,
            " swish=",
            sw.value,
            " swish'=",
            sw.deriv,
            " tanh=",
            t.value,
            " tanh'=",
            t.deriv,
            " relu=",
            r.value,
            " relu'=",
            r.deriv,
            " leaky_relu=",
            lr.value,
            " leaky_relu'=",
            lr.deriv,
            " gelu=",
            g.value,
            " gelu'=",
            g.deriv,
        )
