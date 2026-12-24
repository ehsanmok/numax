"""`numax.core.complex.Complex[Inner]`: a `FloatLike` conformer that nests over
any other one, the same trick `Dual` uses for higher-order derivatives.

Two things this demonstrates:

1. `Complex[Scalar[...]]` gets the usual arithmetic plus the
   complex-analytic extensions of `exp`/`ln`/`sin`/`cos`/`erf` for free,
   since every one of them is written against `Inner: FloatLike` rather
   than a hardcoded real number.
2. `Complex[Dual[Scalar[...]]]` differentiates a complex-valued kernel
   *holomorphically* -- no separate "complex autodiff" implementation
   anywhere, just `Dual` and `Complex` nesting into each other the way
   they were each written to.
"""

from numax import Complex, Dual

comptime dtype = DType.float64
comptime width = 1
comptime CT = Complex[SIMD[dtype, width]]
comptime DCT = Complex[Dual[SIMD[dtype, width]]]


def c(re: Float64, im: Float64) -> CT:
    return CT(
        SIMD[dtype, width](re),
        SIMD[dtype, width](im),
    )


def main():
    print("--- Complex[Float64]: ordinary complex arithmetic ---")
    var a = c(3.0, 4.0)
    var b = c(1.0, -2.0)
    print("a =", a)
    print("b =", b)
    print("a+b =", a + b)
    print("a*b =", a * b)
    print("a/b =", a / b)
    print("|a| =", a.abs(), " (a real number, embedded as Complex)")

    print("--- exp/ln/sin/cos, the complex-analytic extensions ---")
    print("exp(a) =", a.exp())
    print("ln(a)  =", a.ln())
    print("sin(a) =", a.sin())
    print("cos(a) =", a.cos())
    print("ln(a).exp() =", a.ln().exp(), " (check: recovers a)")

    print("--- Complex[Dual[Float64]]: holomorphic derivatives for free ---")
    print("d/dz[z^2] at z = 3+4i should be 2z = 6+8i")
    var re = Dual[SIMD[dtype, width]](
        SIMD[dtype, width](3.0),
        SIMD[dtype, width](1.0),
    )
    var im = Dual[SIMD[dtype, width]](
        SIMD[dtype, width](4.0),
        SIMD[dtype, width](0.0),
    )
    var z = DCT(re^, im^)
    var w = z * z
    print(
        "z^2 =",
        w.re.value,
        "+",
        w.im.value,
        "i   d(z^2)/dz =",
        w.re.deriv,
        "+",
        w.im.deriv,
        "i",
    )
