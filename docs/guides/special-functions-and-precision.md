---
title: Special functions and precision
section: Use-Case Guides
order: 7
summary: Tier-1 special functions at arbitrary order, exact AD through every function, mpmath accuracy bounds, Interval enclosures, Decimal arithmetic, and numax.mp.
---

# Special functions and precision

Every function in `numax.special` is Tier 1 (`FloatLike`-generic, fixed iteration, branchless per lane). Every one compiles directly inside a `map[gpu=True]` kernel, accepts `Dual` for exact derivatives without extra formulas, and carries a documented error bound verified against 50-digit `mpmath` references by `pixi run accuracy`.

## Special function families (`numax.special`)

| Family | Functions |
|---|---|
| Gamma, beta, combinatorics | `gamma`, `lgamma`, `gammasgn`, `digamma`, `polygamma`, `gammainc`, `gammaincc`, `gammaincinv`, `beta`, `betaln`, `betainc`, `betaincc`, `betaincinv`, `poch`, `factorial`, `comb`, `perm` |
| Error, normal, Faddeeva | `erf`, `erfc`, `erfinv`, `erfcinv`, `ndtr`, `log_ndtr`, `ndtri`, `owens_t`, `wofz` |
| Bessel, Airy, Struve | `j0`, `j1`, `y0`, `y1`, `jv`, `yv`, `iv`, `ive`, `kv`, `kve`, `spherical_jn`, `spherical_yn`, `airy`, `struve` |
| Exponential, trig, Fresnel | `expi`, `exp1`, `expn`, `sici`, `fresnel` |
| Elliptic, hypergeometric, zeta, Lambert | `elliptic_k`, `elliptic_e`, `ellipkinc`, `ellipeinc`, `elliprf`, `elliprd`, `hyp1f1`, `hyp2f1`, `zeta`, `lambertw`, `lambertw_m1` |
| Orthogonal polynomials | `legendre_p`, `chebyshev_t`, `chebyshev_u`, `hermite_h`, `laguerre_l` |
| Information theory and activations | `entr`, `xlogy`, `xlog1py`, `rel_entr`, `kl_div`, `expit`, `log_expit`, `logit`, `gaussian`, `sigmoid`, `tanh`, `relu`, `leaky_relu`, `gelu`, `swish`, `softmax`, `logsumexp` |

`logsumexp` over `Tensor` delegates directly to MAX's `OnlineLogSumExp` monoid through the `rowwise` scaffolder on CPU and GPU. Information-theoretic functions (`xlogy`, `rel_entr`, `kl_div`, `entr`) define the $0 \log 0 = 0$ limits identically to SciPy.

## Differentiating activations and special functions

**Source:** [`examples/basic/activations.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/basic/activations.mojo)
**Run:** `pixi run example-activations`

Every activation and special function takes `FloatLike` conformers (`Plain.constant(x)` or `Dual(...)`) rather than raw `Float64`. Calling any of them at `Dual` returns the value and exact derivative in one pass:

```mojo
from numax import Dual, Plain, gelu, leaky_relu, relu, sigmoid, swish, tanh

def main():
    comptime P = Plain[DType.float64, 1]
    comptime D = Dual[P]

    for x_raw in [-2.0, -0.5, 0.0, 0.5, 2.0]:
        var x = D(P.constant(x_raw), P.constant(1.0))
        var s = sigmoid(x.copy())
        var sw = swish(x.copy())
        var g = gelu(x.copy())
        var lr = leaky_relu(x.copy(), 0.1)
        print(
            "x =", x_raw,
            " sigmoid' =", s.deriv.v,
            " swish' =", sw.deriv.v,
            " gelu' =", g.deriv.v,
            " leaky_relu' =", lr.deriv.v,
        )
```

## Special function identities and `Dual` derivatives

**Source:** [`examples/intermediate/special_functions.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/intermediate/special_functions.mojo)
**Run:** `pixi run example-special-functions`

Because `Dual` pushes derivatives through every series, reflection formula, continued fraction, and Newton polish step, classic analytic derivative identities emerge automatically without being hard-coded anywhere in `numax.special`:

- $\Gamma'(x) = \Gamma(x)\psi(x)$ (valid for negative non-integer $x$ too via Euler reflection)
- $W'(x) = W(x) / \bigl(x(1 + W(x))\bigr)$ on both real branches (`lambertw` and `lambertw_m1`)
- $J'_\nu(x) = \tfrac{1}{2}\bigl(J_{\nu - 1}(x) - J_{\nu + 1}(x)\bigr)$ at arbitrary real order $\nu$
- $\frac{d}{dy}\operatorname{erfinv}(y) = \frac{\sqrt{\pi}}{2} \exp\bigl(\operatorname{erfinv}(y)^2\bigr)$
- Airy Wronskian $\operatorname{Ai}(x)\operatorname{Bi}'(x) - \operatorname{Ai}'(x)\operatorname{Bi}(x) = 1/\pi$

```mojo
from std.math import atan, cos, sin, sqrt
from numax import (
    Dual, Plain, airy, elliptic_e, elliptic_k, erf, erfc, erfinv,
    exp1, expi, gamma, gammainc, hyp2f1, j0, j1, jv, lambertw,
    lambertw_m1, lgamma, owens_t, sici, yv, zeta,
)

comptime P = Plain[DType.float64, 1]
comptime D = Dual[P]
comptime pi = 3.141592653589793


def main():
    # 1. Gamma and lgamma (including negative arguments via reflection) at Dual
    for x_raw in [0.5, 2.0, -0.5, -4.3]:
        var g = gamma(D(P.constant(x_raw), P.one()))
        print("x =", x_raw, "gamma =", g.value, "gamma' =", g.deriv)

    # 2. Lambert W0 and W_-1 branches checked against w * exp(w) == x
    var w0 = lambertw(D(P.constant(1.0), P.one()))
    var wm1 = lambertw_m1(D(P.constant(-0.1), P.one()))
    print("W0(1.0) =", w0.value, "W0'(1.0) =", w0.deriv, "check:", (w0.value * w0.value.exp()).v)
    print("W_-1(-0.1) =", wm1.value, "check:", (wm1.value * wm1.value.exp()).v)

    # 3. Arbitrary real-order Bessel jv at Dual checked against (J_{v-1} - J_{v+1}) / 2
    var order = D(P.constant(2.5), P.constant(0.0))
    var x = D(P.constant(3.0), P.one())
    var j = jv(order, x)
    var rec = (jv(P.constant(1.5), P.constant(3.0)).v - jv(P.constant(3.5), P.constant(3.0)).v) * 0.5
    print("J_2.5'(3.0) =", j.deriv, "vs recurrence =", rec)

    # 4. Airy (Ai, Ai', Bi, Bi') checked by Wronskian == 1 / pi
    var a4 = airy(P.constant(-5.0))
    print("Airy Wronskian at -5:", a4[0].v * a4[3].v - a4[1].v * a4[2].v, "(exact 1/pi =", 1.0 / pi, ")")

    # 5. Riemann and Hurwitz zeta, erfinv at Dual, exponential/trig integrals, hyp2f1, owens_t
    print("zeta(2) =", zeta(P.constant(2.0)), "zeta(2, 2) =", zeta(P.constant(2.0), P.constant(2.0)))
    var inv = erfinv(D(P.constant(0.5), P.one()))
    print("erfinv'(0.5) =", inv.deriv, "exact =", sqrt(pi) / 2.0 * (inv.value * inv.value).exp().v)
    print("Ei(-2.0) =", expi(P.constant(-2.0)), "vs -E1(2.0) =", -exp1(P.constant(2.0)).v)
    var sc = sici(P.constant(10.0))
    print("Si(10) =", sc[0], "Ci(10) =", sc[1])
    print("2F1(1,1;2;0.5) =", hyp2f1(P.one(), P.one(), P.constant(2.0), P.constant(0.5)))
    print("owens_t(0, 1) =", owens_t(P.constant(0.0), P.one()), "exact =", atan(1.0) / (2.0 * pi))
```

Note the distinction between `j0`/`j1` and `jv`: `j0`/`j1` use fast Abramowitz & Stegun polynomial fits (~$10^{-8}$ bound), while `jv` uses Temme's recurrence to near machine precision (~$10^{-14}$).

## Accuracy guarantees and `libm`

At `float64`, Mojo's `std.math` `exp`, `log`, and `erf` deviate by up to $10^5$, $9 \times 10^6$, and $2 \times 10^8$ ulp. To prevent every higher-level special function from inheriting that floor, `Plain` calls νMAX's own fdlibm-derived implementations in `numax.core.libm`, achieving 1-ulp accuracy on `exp`, `ln`, and `erf` at `float64` and $10^{-15}$ to $10^{-13}$ relative accuracy across the `special` table. Run `pixi run accuracy` to verify every error bound against checked-in 50-digit `mpmath` references.

## Interval enclosures and exact `Decimal` arithmetic

**Source:** [`examples/intermediate/enclosures.mojo`](https://github.com/ehsanmok/numax/blob/main/examples/intermediate/enclosures.mojo)
**Run:** `pixi run example-enclosures`

No function in `numax.special` was written specifically for `Interval` or `Decimal`. Swapping the conformer shows both what interval arithmetic delivers and where it honestly stops:

- **Monotone functions enclose tightly:** `erf([0.2, 0.9])` equals $[\operatorname{erf}(0.2), \operatorname{erf}(0.9)]$ exactly.
- **Non-monotone polynomials suffer from the dependency problem:** `j0([2, 3])` produces a valid but wide enclosure; splitting `[2, 3]` into 4 subintervals and taking their union tightens the bound quadratically.
- **Alternating rational sums can wrap zero:** Lanczos `gamma([1.5, 2.5])` crosses zero inside its alternating sum and returns `[nan, nan]`.
- **`Decimal[1, 6]` gives exact base-10 arithmetic:** `0.1 + 0.2 == 0.3` with zero binary rounding drift, and fixed-iteration transcendentals round to the decimal grid.

```mojo
from numax.core.interval import Interval
from numax.prelude import *
from numax.special import erf, gamma, gaussian, j0

comptime P = Plain[f64]
comptime I = Interval[P]
comptime Dc = Decimal[1, 6]


def interval(lo: Float64, hi: Float64) -> I:
    return I(P.constant(lo), P.constant(hi))


def main() raises:
    # 1. Tight monotone enclosure
    print("erf([0.2, 0.9])      =", erf(interval(0.2, 0.9)))

    # 2. Dependency problem on j0([2, 3]) tightened by 4-piece subdivision
    print("j0([2, 3]) whole     =", j0(interval(2.0, 3.0)))
    var lo = j0(interval(2.0, 2.25)).lo.v[0]
    var hi = j0(interval(2.0, 2.25)).hi.v[0]
    for k in range(1, 4):
        var piece = j0(interval(2.0 + 0.25 * Float64(k), 2.25 + 0.25 * Float64(k)))
        lo = min(lo, piece.lo.v[0])
        hi = max(hi, piece.hi.v[0])
    print("j0([2, 3]) 4 pieces  = [", lo, ",", hi, "]")

    # 3. Honest limit: alternating Lanczos sum wraps zero -> [nan, nan]
    print("gamma([1.5, 2.5])    =", gamma(interval(1.5, 2.5)))

    # 4. Exact base-10 fixed point + transcendentals on Decimal[1, 6]
    var total = Dc.constant(0.1) + Dc.constant(0.2)
    print("0.1 + 0.2 =", total, "raw =", total.raw, "(binary:", 0.1 + 0.2, ")")
    print("erf(0.5)  =", erf(Dc.constant(0.5)), "Plain:", erf(P.constant(0.5)))
    print("gamma(4.5)=", gamma(Dc.constant(4.5)), "Plain:", gamma(P.constant(4.5)))
```

For host-only arbitrary-size exact integer arithmetic (`BigInt`) built on `numax.core._limbs`, import from `numax.mp`.
